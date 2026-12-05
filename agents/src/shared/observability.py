"""observability.py - Shared run-metrics: token accounting, cost, and attribution."""

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from logging import Logger
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import litellm

from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session, get_logger

logger = get_logger(__name__)

Exactness = Literal["exact", "lower_bound", "estimated"]


def _is_not_found(exc: Exception) -> bool:
    """True if an S3 error means the object is simply absent (vs a real failure)."""
    if exc.__class__.__name__ in ("NoSuchKey", "NoSuchBucket", "404"):
        return True
    code = ""
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = response.get("Error", {}).get("Code", "")
    return code in ("NoSuchKey", "NoSuchBucket", "404")


def _litellm_version() -> str:
    """The pinned litellm version — the price-effective marker for stamped costs."""
    try:
        return version("litellm")
    except PackageNotFoundError:
        return "unknown"


# Record properties that are counts, so records sharing a key add them together.
ADDITIVE_PROPERTIES: Tuple[str, ...] = ("submitted_questions", "judge_calls")

# Fields that must never reach a sink, even if a caller passes them as properties.
PAYLOAD_DENYLIST: Tuple[str, ...] = (
    "question",
    "generated_answer",
    "retrieved_contexts",
    "ground_truth_answer",
    "source_documents",
)


@dataclass
class Usage:
    """Token counts for one metric record.

    None means the producing seam does not expose that sub-field (unmeasured); 0
    means measured and zero. Serialization omits None sub-fields, so a record
    carries only the fields its seam exposes.
    """

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    cache_read_input_tokens: Optional[int] = None
    cache_write_input_tokens: Optional[int] = None

    def add(self, other: "Usage") -> None:
        """Accumulate another Usage in place; None + n = n, None + None = None."""
        for f in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_write_input_tokens",
        ):
            mine, theirs = getattr(self, f), getattr(other, f)
            if theirs is None:
                continue
            setattr(self, f, theirs if mine is None else mine + theirs)


@dataclass
class MetricRecord:
    """One metric, keyed by its attribution tuple.

    A token/cost record carries usage and cost; a scalar record carries metric,
    value, and unit instead (a duration or a count). The accumulation key is
    (session_id, phase, experiment_id, role, model_id, metric), with metric None on
    token records; exactness is a recorded field the rollup bins cost on, not a key.
    """

    phase: str
    role: str
    model_id: Optional[str] = None
    exactness: Optional[Exactness] = None
    experiment_id: Optional[str] = None
    usage: Usage = field(default_factory=Usage)
    cost_usd: Optional[float] = None
    properties: Dict[str, Any] = field(default_factory=dict)
    metric: Optional[str] = None
    value: Optional[float] = None
    unit: Optional[str] = None

    def key(self, session_id: str) -> Tuple[Optional[str], ...]:
        """Return the accumulation key (session, phase, experiment, role, model, metric)."""
        return (
            session_id,
            self.phase,
            self.experiment_id,
            self.role,
            self.model_id,
            self.metric,
        )


def session_key(
    session_id: str, prefix: str = "sessions", experiment_id: Optional[str] = None
) -> str:
    """Build the S3 key for a session ledger or a per-experiment shard.

    Parent (experiment_id=None): {prefix}/{session_id}/observability.json.
    Subprocess shard: {prefix}/{session_id}/experiments/{experiment_id}/observability.json.
    Both sides call this so the shard path never drifts between writer and reader.
    """
    base = f"{prefix}/{session_id}"
    if experiment_id:
        return f"{base}/experiments/{experiment_id}/observability.json"
    return f"{base}/observability.json"


class MetricSink:
    """Abstract write target. One method; adopted in shape from legacy's BaseSink."""

    def write(self, payload: Dict[str, Any]) -> None:
        """Persist one payload (one checkpoint's accumulated records). Must not raise."""
        raise NotImplementedError


class S3MetricSink(MetricSink):
    """Writes the session record set to s3://{bucket}/{prefix}/{sid}/observability.json.

    The single system of record. A materialization subprocess (ctx=None) writes its
    own shard under experiments/{eid}/observability.json, which the parent merges on
    return.
    """

    def __init__(
        self,
        bucket: str,
        session_id: str,
        prefix: str = "sessions",
        experiment_id: Optional[str] = None,
    ) -> None:
        """Store the target location and build a cached S3 client.

        experiment_id set (subprocess mode) writes a per-experiment shard under
        experiments/{eid}/; unset writes the canonical session ledger.
        """
        self._bucket = bucket
        self._key = session_key(session_id, prefix, experiment_id)
        session = get_boto3_session()
        self._s3 = session.client("s3", config=get_boto3_client_config())

    def write(self, payload: Dict[str, Any]) -> None:
        """Put the full payload at the session key."""
        self._s3.put_object(
            Bucket=self._bucket,
            Key=self._key,
            Body=json.dumps(payload, indent=2, default=str),
        )


class Observability:
    """Accumulate token/cost metrics in memory; checkpoint to every configured sink.

    One instance per process, keyed by session_id. Producers call record*; the
    module accumulates by attribution key and writes once per phase (checkpoint),
    never per event. A checkpoint failure is logged, counted, and swallowed.
    """

    logger: Logger = get_logger(f"{__name__}.Observability")

    def __init__(
        self,
        session_id: str,
        sinks: Optional[List[MetricSink]] = None,
        enabled: bool = True,
    ) -> None:
        """Initialize the accumulator for one session with its configured sinks.

        enabled is the master kill-switch (DS_METRICS_ENABLED): when False every
        record*/checkpoint is a no-op, so producers never need to guard their calls.
        """
        self._session_id = session_id
        self._sinks: List[MetricSink] = sinks or []
        self._enabled = enabled
        self._records: Dict[Tuple[Optional[str], ...], MetricRecord] = {}
        self._degradations: List[Dict[str, Any]] = []
        self._unpriced_models: Set[str] = set()
        self._swallowed_checkpoints = 0
        # The node a materialization shard writer is running, shown live on /status.
        self._current_node: Optional[str] = None
        # Concurrent producers record into this instance: the batch judge (train+val
        # threads) and the sync judge (COPRO evaluation worker threads). One lock keeps
        # the accumulator consistent.
        self._lock = threading.Lock()

    def record(self, record: MetricRecord) -> None:
        """Accumulate a record; records sharing an attribution key merge into one."""
        if not self._enabled:
            return
        with self._lock:
            self._stamp_cost(record)
            key = record.key(self._session_id)
            existing = self._records.get(key)
            if existing is None:
                record.properties = self._filter(record.properties)
                self._records[key] = record
                return
            existing.usage.add(record.usage)
            if record.cost_usd is not None:
                existing.cost_usd = (existing.cost_usd or 0.0) + record.cost_usd
            incoming = self._filter(record.properties)
            # Counts add up across the calls that share this record (for example the
            # train and validation judge jobs); everything else takes the latest value.
            for name in ADDITIVE_PROPERTIES:
                if name in incoming and name in existing.properties:
                    incoming[name] = existing.properties[name] + incoming[name]
            existing.properties.update(incoming)

    def _stamp_cost(self, record: MetricRecord) -> None:
        """Stamp cost_usd from litellm's bundled price map, once, at record time.

        Leaves cost_usd untouched if the caller already set it. A record with no
        token surface (embeddings) books no cost. An unpriced model id is counted
        and left cost-less rather than guessed. Every cost-less record carries a
        ``properties["cost_status"]`` reason (no_model_id / no_token_surface /
        unpriced_model) so the trace explains a missing cost_usd on its own; a
        priced record has cost_usd and no cost_status.

        Cost is priced on input+output tokens only. Bedrock prompt-cache tokens
        (cache_read/write_input_tokens) are intentionally excluded: prompt caching
        is not enabled in this pipeline, so they are always zero here. If caching
        is ever turned on, this becomes a known undercount to revisit (fold cache
        pricing in) — the cost is a list-price estimate, not the invoiced bill.
        """
        if record.cost_usd is not None:
            return  # caller already priced it
        if record.model_id is None:
            record.properties["cost_status"] = "no_model_id"
            return
        if record.usage.input_tokens is None and record.usage.output_tokens is None:
            record.properties["cost_status"] = "no_token_surface"  # e.g. embeddings
            return
        try:
            prompt_cost, completion_cost = litellm.cost_per_token(
                model=record.model_id,
                prompt_tokens=record.usage.input_tokens or 0,
                completion_tokens=record.usage.output_tokens or 0,
            )
            record.cost_usd = prompt_cost + completion_cost
            # Records merged from other processes may have been priced by another
            # litellm version, so each priced record carries its own.
            record.properties["litellm_version"] = _litellm_version()
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self._unpriced_models.add(record.model_id)
            record.properties["cost_status"] = "unpriced_model"
            self.logger.warning(
                "No litellm price for model %s (left cost-less): %s",
                record.model_id,
                exc,
            )

    def record_converse_usage(
        self,
        phase: str,
        role: str,
        model_id: str,
        usage: Dict[str, int],
        experiment_id: Optional[str] = None,
        exactness: Exactness = "exact",
        **properties: Any,
    ) -> None:
        """Record token usage from a Bedrock converse response's usage block."""
        self.record(
            MetricRecord(
                phase=phase,
                role=role,
                model_id=model_id,
                exactness=exactness,
                experiment_id=experiment_id,
                usage=Usage(
                    input_tokens=usage.get("inputTokens"),
                    output_tokens=usage.get("outputTokens"),
                    cache_read_input_tokens=usage.get("cacheReadInputTokens"),
                    cache_write_input_tokens=usage.get("cacheWriteInputTokens"),
                ),
                properties=dict(properties),
            )
        )

    # pylint: disable=too-many-arguments
    # The parameters are the degradation entry's own fields; a config object would
    # only add indirection.
    def record_degradation(
        self,
        phase: str,
        role: str,
        reason: str,
        count: int = 1,
        *,
        step: Optional[str] = None,
        split: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a Degradation_Counter — a partial/degraded measurement made visible.

        Args:
            phase: Pipeline phase the degradation happened in (e.g. "materialization").
            role: Role whose measurement degraded (e.g. "llm_judge_batch").
            reason: A stable category (e.g. "dropped_scores", "usage_missing") so the
                rollup summary stays countable; the raw error or sample goes in details.
            count: How many items were affected.
            step: The operation that degraded (e.g. "batch_judge_scoring").
            split: "train" / "val" / "test" when the degradation is split-scoped.
            details: Extra structured context (e.g. a per-dimension breakdown).
        """
        if not self._enabled:
            return
        with self._lock:
            entry: Dict[str, Any] = {"phase": phase}
            if step is not None:
                entry["step"] = step
            entry["role"] = role
            if split is not None:
                entry["split"] = split
            entry["reason"] = reason
            entry["count"] = count
            if details:
                entry["details"] = details
            self._degradations.append(entry)

    def record_value(
        self,
        phase: str,
        role: str,
        metric: str,
        value: float,
        unit: str,
        experiment_id: Optional[str] = None,
        **properties: Any,
    ) -> None:
        """Record one scalar (a duration or a count); a later value on its key replaces it.

        Scalars never go through record(): they are not priced and their properties
        are not summed, so a repeated write keeps only the latest value.

        Args:
            phase: Pipeline phase the value belongs to (e.g. "materialization").
            role: The producer (e.g. "materialization").
            metric: The metric name (e.g. "ExperimentDurationSeconds").
            value: The number.
            unit: "Seconds" or "Count".
            experiment_id: The experiment the value belongs to, if any.
            **properties: Extra fields stored with the value.
        """
        if not self._enabled:
            return
        rec = MetricRecord(
            phase=phase,
            role=role,
            experiment_id=experiment_id,
            properties=self._filter(properties),
            metric=metric,
            value=value,
            unit=unit,
        )
        with self._lock:
            key = rec.key(self._session_id)
            existing = self._records.get(key)
            if existing is None:
                self._records[key] = rec
                return
            existing.value, existing.unit = value, unit
            existing.properties.update(rec.properties)

    def scalar_value(
        self,
        phase: str,
        role: str,
        metric: str,
        experiment_id: Optional[str] = None,
    ) -> Optional[float]:
        """Return a recorded scalar's value, or None when there is none."""
        key = (self._session_id, phase, experiment_id, role, None, metric)
        with self._lock:
            rec = self._records.get(key)
        return rec.value if rec is not None else None

    def set_current_node(self, name: str) -> None:
        """Name the node a materialization shard writer is running, for /status."""
        self._current_node = name

    @property
    def enabled(self) -> bool:
        """Whether metrics are collected (False when DS_METRICS_ENABLED is off)."""
        return self._enabled

    def merge(self, payload: Dict[str, Any]) -> None:
        """Merge a shard or prior-session payload: records (idempotent by key) + degradations.

        Records replace by attribution key, so re-merging a payload is idempotent.
        Degradations are appended, so merging the same payload twice double-counts
        them; use reload() to refresh from a ledger this instance already holds part of.
        """
        if not self._enabled:
            return
        with self._lock:
            self._merge_unlocked(payload)

    def reload(self, payload: Dict[str, Any]) -> None:
        """Replace this ledger with a newer copy another process saved, keeping local extras.

        A long-lived process loads the session ledger once, so a later writer (the
        Fargate sweep) can leave it holding an older, smaller copy; checkpointing
        that copy would overwrite the newer one. Rebasing keeps everything in the
        payload plus what exists only in memory, which happens when an earlier
        checkpoint write failed.
        """
        if not self._enabled:
            return
        with self._lock:
            local_records, local_degradations = self._records, self._degradations
            self._records, self._degradations = {}, []
            self._merge_unlocked(payload)
            for key, rec in local_records.items():
                self._records.setdefault(key, rec)
            for entry in local_degradations:
                if entry not in self._degradations:
                    self._degradations.append(entry)

    def _merge_unlocked(self, payload: Dict[str, Any]) -> None:
        """Fold a payload's records and degradations in; the caller holds the lock."""
        self._degradations.extend(dict(e) for e in payload.get("degradations", []))
        for entry in payload.get("records", []):
            rec = MetricRecord(
                phase=entry["phase"],
                role=entry["role"],
                model_id=entry.get("model_id"),
                exactness=entry.get("exactness"),
                experiment_id=entry.get("experiment_id"),
                usage=Usage(
                    input_tokens=entry.get("input_tokens"),
                    output_tokens=entry.get("output_tokens"),
                    cache_read_input_tokens=entry.get("cache_read_input_tokens"),
                    cache_write_input_tokens=entry.get("cache_write_input_tokens"),
                ),
                cost_usd=entry.get("cost_usd"),
                properties=entry.get("properties", {}),
                metric=entry.get("metric"),
                value=entry.get("value"),
                unit=entry.get("unit"),
            )
            # Replace on the attribution key (not additive) so re-merge yields one
            # contribution.
            self._records[rec.key(self._session_id)] = rec

    def checkpoint(self) -> None:
        """Write the accumulated record set to every sink; swallow and count failures."""
        if not self._enabled:
            return
        # Snapshot under the lock; do the network write outside it so producers are
        # not blocked on S3 latency.
        with self._lock:
            payload = self.rollup()
            if self._swallowed_checkpoints:
                payload["prior_swallowed_checkpoints"] = self._swallowed_checkpoints
        for sink in self._sinks:
            try:
                sink.write(payload)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                self._swallowed_checkpoints += 1
                self.logger.warning(
                    "Checkpoint to %s failed (swallowed, count=%d): %s",
                    type(sink).__name__,
                    self._swallowed_checkpoints,
                    exc,
                )

    def rollup(self) -> Dict[str, Any]:
        """Build the session payload: records + degradations + the summary block.

        The summary is what /report and /status read: the two cost exactness classes
        kept separate (never blended), per-role/experiment/phase cost, the embeddings
        volume line, judge share, and a degradation summary.
        """
        records = [self._serialize(r) for r in self._records.values()]
        payload: Dict[str, Any] = {"session_id": self._session_id}
        if self._current_node is not None:
            payload["current_node"] = self._current_node
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload.update(
            {
                "records": records,
                "degradations": list(self._degradations),
                "rollup": self._summarize(records),
            }
        )
        return payload

    def _summarize(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate serialized records into the /report summary.

        Scalar records are listed under "scalars" and kept out of every cost and
        token total.
        """
        scalars = [r for r in records if r.get("metric") is not None]
        records = [r for r in records if r.get("metric") is None]

        def cost(rec: Dict[str, Any]) -> float:
            return rec.get("cost_usd") or 0.0

        judge_roles = ("llm_judge_sync", "llm_judge_batch")
        exact = sum(cost(r) for r in records if r["exactness"] == "exact")
        estimated = sum(cost(r) for r in records if r["exactness"] == "estimated")
        lower_bound = sum(cost(r) for r in records if r["exactness"] == "lower_bound")
        # Other roles can be lower bounds too (DSPy when its call history fills),
        # so the judge line counts only judge records.
        judge_lower_bound = sum(
            cost(r)
            for r in records
            if r["exactness"] == "lower_bound" and r["role"] in judge_roles
        )
        combined = exact + estimated + lower_bound

        by_role: Dict[str, float] = {}
        by_experiment: Dict[str, float] = {}
        by_phase: Dict[str, float] = {}
        docs_embedded = 0
        for r in records:
            c = cost(r)
            if c:
                by_role[r["role"]] = round(by_role.get(r["role"], 0.0) + c, 6)
                if r.get("experiment_id"):
                    eid = r["experiment_id"]
                    by_experiment[eid] = round(by_experiment.get(eid, 0.0) + c, 6)
                by_phase[r["phase"]] = round(by_phase.get(r["phase"], 0.0) + c, 6)
            if r["role"] == "embeddings":
                docs_embedded += (r.get("properties") or {}).get(
                    "documents_embedded", 0
                )

        judge = sum(cost(r) for r in records if r["role"] in judge_roles)
        summary: Dict[str, Any] = {
            "exact_total_usd": round(exact, 6),
            "lower_bound_total_usd": round(lower_bound, 6),
            "judge_lower_bound_usd": round(judge_lower_bound, 6),
            "combined_total_usd": round(combined, 6),
            "judge_share_of_combined": round(judge / combined, 3) if combined else 0.0,
            "by_role_usd": by_role,
            "by_experiment_usd": by_experiment,
            "by_phase_usd": by_phase,
            "degradation_summary": self._degradation_summary(),
            "litellm_version": _litellm_version(),
            # Every litellm version used to price the costs above. More than one means the
            # merged records were priced by different litellm versions; "unknown"
            # marks records written before each record carried its version.
            "litellm_versions_priced": sorted(
                {
                    (r.get("properties") or {}).get("litellm_version", "unknown")
                    for r in records
                    if r.get("cost_usd") is not None
                }
            ),
        }
        # Only appears if some role actually produces an estimated cost; none do today.
        if estimated:
            summary["estimated_total_usd"] = round(estimated, 6)
        if scalars:
            summary["scalars"] = scalars
        # Embeddings are a volume line, never a cost class.
        if docs_embedded:
            summary["embeddings_documents_embedded"] = docs_embedded
        return summary

    def _degradation_summary(self) -> Dict[str, int]:
        """Tally degradation counters plus unpriced-model and swallowed-checkpoint counts."""
        by_reason: Dict[str, int] = {}
        for entry in self._degradations:
            reason = entry["reason"]
            by_reason[reason] = by_reason.get(reason, 0) + entry.get("count", 1)
        by_reason["unpriced_models"] = len(self._unpriced_models)
        by_reason["swallowed_checkpoints"] = self._swallowed_checkpoints
        return by_reason

    def _serialize(self, record: MetricRecord) -> Dict[str, Any]:
        """Flatten one record for the payload, omitting unexposed (None) usage fields."""
        out: Dict[str, Any] = {
            "phase": record.phase,
            "role": record.role,
            "model_id": record.model_id,
            "exactness": record.exactness,
            "experiment_id": record.experiment_id,
        }
        for f in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_write_input_tokens",
        ):
            value = getattr(record.usage, f)
            if value is not None:
                out[f] = value
        if record.cost_usd is not None:
            out["cost_usd"] = record.cost_usd
        if record.metric is not None:
            out["metric"] = record.metric
            out["value"] = record.value
            out["unit"] = record.unit
        if record.properties:
            out["properties"] = self._filter(record.properties)
        if record.metric is not None:
            return out  # degradations describe token measurements, not scalars
        # Copy any degradations for this phase and role onto the entry so a degraded
        # record reads on its own. The degradations list stays authoritative.
        matched = [
            {"reason": d["reason"], "count": d["count"]}
            for d in self._degradations
            if d["phase"] == record.phase and d["role"] == record.role
        ]
        if matched:
            out["degradations"] = matched
        return out

    @staticmethod
    def _filter(properties: Dict[str, Any]) -> Dict[str, Any]:
        """Strip every PAYLOAD_DENYLIST field so no evaluation text reaches a sink."""
        return {k: v for k, v in properties.items() if k not in PAYLOAD_DENYLIST}


def build_observability(
    session_id: str,
    *,
    enabled: bool = True,
    bucket: str = "",
    prefix: str = "sessions",
    experiment_id: Optional[str] = None,
) -> Observability:
    """Construct the session Observability from resolved config flags.

    One S3MetricSink is attached when metrics are enabled and a bucket is set;
    otherwise there is no sink (an enabled-but-bucketless run accumulates in
    memory but writes nowhere). experiment_id set makes the sink a subprocess
    shard writer. The flags come from DSConfig (single source of
    truth): enabled=DS_METRICS_ENABLED, prefix=DS_METRICS_S3_PREFIX.
    """
    sinks: List[MetricSink] = []
    if enabled and bucket:
        sinks.append(
            S3MetricSink(
                bucket=bucket,
                session_id=session_id,
                prefix=prefix,
                experiment_id=experiment_id,
            )
        )
    obs = Observability(session_id, sinks=sinks, enabled=enabled)
    # Preload the existing session ledger so a fresh process (e.g. /optimize after
    # /init) accumulates onto prior-phase metrics instead of clobbering them on the
    # next checkpoint. Only the session instance preloads — a shard writer must not.
    if enabled and bucket and experiment_id is None:
        existing = read_session(bucket, session_id, prefix)
        if existing:
            obs.merge(existing)
    return obs


def read_session(
    bucket: str, session_id: str, prefix: str = "sessions"
) -> Optional[Dict[str, Any]]:
    """Read the canonical session ledger from S3, or None if absent (best-effort)."""
    key = session_key(session_id, prefix)
    try:
        s3 = get_boto3_session().client("s3", config=get_boto3_client_config())
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Absent is normal (first write); anything else (denied, throttled,
        # corrupt JSON) is logged so a silent under-count is diagnosable.
        if _is_not_found(exc):
            logger.debug("No session ledger at %s: %s", key, exc)
        else:
            logger.warning("Failed to read session ledger %s: %s", key, exc)
        return None


def read_shard(
    bucket: str, session_id: str, experiment_id: str, prefix: str = "sessions"
) -> Optional[Dict[str, Any]]:
    """Read one experiment shard's payload from S3, or None if absent/unreadable.

    Best-effort by design: a missing or unreadable
    shard degrades that experiment's contribution rather than failing the run.
    """
    key = session_key(session_id, prefix, experiment_id)
    try:
        s3 = get_boto3_session().client("s3", config=get_boto3_client_config())
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        return json.loads(body)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        # Distinguish a legitimately-absent shard from a real read failure
        # (denied / throttled / corrupt) so the latter is not silently lost.
        if _is_not_found(exc):
            logger.debug("No shard at %s: %s", key, exc)
        else:
            logger.warning("Failed to read shard %s: %s", key, exc)
        return None


def list_experiment_shards(
    bucket: str, session_id: str, prefix: str = "sessions"
) -> List[str]:
    """Return experiment_ids that have a shard under the session's experiments prefix.

    Used on resume to re-merge shards from experiments that completed before an
    interruption (the session ledger is only checkpointed post-sweep).
    """
    base = f"{prefix}/{session_id}/experiments/"
    try:
        s3 = get_boto3_session().client("s3", config=get_boto3_client_config())
        eids: List[str] = []
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=base
        ):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.endswith("/observability.json"):
                    eid = key[len(base) :].split("/")[0]
                    if eid:
                        eids.append(eid)
        return eids
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning("Failed to list experiment shards under %s: %s", base, exc)
        return []


def delete_shard(
    bucket: str, session_id: str, experiment_id: str, prefix: str = "sessions"
) -> None:
    """Delete one experiment shard from S3 (best-effort).

    Call ONLY after the merged session ledger has been checkpointed, so the shard
    stays the recovery source until its data is durable.
    """
    key = session_key(session_id, prefix, experiment_id)
    try:
        s3 = get_boto3_session().client("s3", config=get_boto3_client_config())
        s3.delete_object(Bucket=bucket, Key=key)
    except Exception:  # pylint: disable=broad-exception-caught
        pass
