"""evaluation.py - Evaluation metrics for RAG Q&A accuracy."""

# pylint: disable=too-many-lines
# Over 1000 lines. The Bedrock evaluation-job machinery (_prepare/_submit/_poll/_parse/
# compute_llm_judge_scores) belongs in its own module; that split is a separate change.

import json
import os
import re
import string
import tempfile
import threading
import time
from logging import Logger
from typing import Any, Dict, List, Optional, Set

from ds_agent.utils.aws import (
    get_boto3_client_config,
    get_boto3_session,
    get_iso_timestamp,
    get_logger,
)
from shared.circuit_breaker import ErrorClass, classify_exception
from shared.judge_prompts import JUDGE_SPECS

logger: Logger = get_logger(f"{__name__}")

# Bedrock Evaluations constants
BEDROCK_EVAL_MAX_PROMPTS_PER_DATASET: int = 200
BEDROCK_EVAL_POLL_INTERVAL_SECONDS: int = 30
BEDROCK_EVAL_TIMEOUT_MINUTES: int = 300
BEDROCK_EVAL_METRICS: List[str] = [
    "Builtin.Correctness",
    "Builtin.Completeness",
    "Builtin.Faithfulness",
    "Builtin.Helpfulness",
]

# A judge dimension covering fewer than this fraction of questions gets a warning: a
# source-fix regression (nulls returning) surfaces immediately instead of averaging into invisibility.
COVERAGE_WARN_THRESHOLD: float = 0.8


# Articles to remove during QuAC-protocol normalization
_ARTICLES: Set[str] = {"a", "an", "the"}

# Precompiled regex for collapsing whitespace
_WHITESPACE_RE: re.Pattern = re.compile(r"\s+")


def _normalize_text_quac_protocol(text: str) -> str:
    """Normalize text following the QuAC/SQuAD protocol.

    Removes punctuation, articles, excess whitespace, and
    lowercases the result. This matches the normalization used
    by fmeval's ``normalize_text_quac_protocol``.

    Args:
        text (str): Raw text to normalize

    Returns:
        str: Normalized text
    """
    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove articles
    words = text.split()
    words = [w for w in words if w not in _ARTICLES]
    text = " ".join(words)

    # Collapse excess whitespace
    text = _WHITESPACE_RE.sub(" ", text).strip()

    return text


def compute_recall_over_words(
    model_output: Optional[str],
    target_output: Optional[str],
) -> float:
    """Compute word-level recall of target words found in model output.

    Follows the QuAC-protocol normalization before computing recall.
    Recall = |intersection(target_words, model_words)| / |target_words|.

    Args:
        model_output (Optional[str]): Generated answer from the model
        target_output (Optional[str]): Ground truth answer

    Returns:
        float: Recall score between 0.0 and 1.0
    """
    if not model_output or not target_output:
        return 0.0

    model_normalized = _normalize_text_quac_protocol(model_output.strip())
    target_normalized = _normalize_text_quac_protocol(target_output.strip())

    if not target_normalized:
        return 0.0

    model_words: Set[str] = set(model_normalized.split())
    target_words: Set[str] = set(target_normalized.split())

    if not target_words:
        return 0.0

    intersection = target_words & model_words
    return len(intersection) / len(target_words)


def _fold_context_into_prompt(
    qa: Dict[str, Any], retriever_k: int, context_char_limit: int
) -> str:
    r"""Fold a question's retrieved passages into one prompt string.

    The ModelEvaluation input has no first-class retrieval slot, so the context is concatenated into
    ``prompt`` as ``f"{context}\n\nQuestion: {question}"`` — the same shape ``compute_sync_judge_scores``
    uses (``evaluation.py`` gen_prompt) — so context-grounded Faithfulness keeps its context.

    Args:
        qa: One Q&A dict with ``question`` and ``retrieved_contexts``.
        retriever_k: Max passages to include (defensive cap matching RAG execution).
        context_char_limit: Max context characters (cost/latency guard, mirrors the sync judge).

    Returns:
        The folded prompt string.
    """
    contexts = qa.get("retrieved_contexts", [])
    # Defensive cap: only the last retriever_k passages. The RAG chain's
    # source_documents_metadata can accumulate across invocations; this keeps each
    # record to the passages actually used for that question.
    if len(contexts) > retriever_k:
        contexts = contexts[-retriever_k:]
    excerpts = [
        doc.get("excerpt", "") if isinstance(doc, dict) else str(doc)
        for doc in contexts
    ]
    context_text = "\n\n".join(e for e in excerpts if e)[:context_char_limit]
    return f"{context_text}\n\nQuestion: {qa['question']}"


def _prepare_evaluation_dataset(
    qa_results: List[Dict[str, Any]],
    rag_source_id: str,
    output_path: str,
    retriever_k: int = 10,
    context_char_limit: int = 12000,
) -> str:
    """Convert DS Agent Q&A results to the Bedrock ModelEvaluation JSONL format.

    Each line is a ``{prompt, referenceResponse, category, modelResponses}`` record. ``prompt`` folds
    the retrieved context in (see ``_fold_context_into_prompt``); ``modelResponses`` carries the
    pre-computed answer (BYOI), and its ``modelIdentifier`` matches the job's
    ``precomputedInferenceSource.inferenceSourceIdentifier`` (``rag_source_id``).

    Args:
        qa_results: List of dicts with question, generated_answer, ground_truth_answer,
                    retrieved_contexts.
        rag_source_id: Precomputed-inference source identifier (matches modelResponses.modelIdentifier).
        output_path: Local file path to write the JSONL.
        retriever_k: Max passages per record (defensive cap matching RAG execution).
        context_char_limit: Max context characters folded into the prompt (mirrors the sync judge).

    Returns:
        str: Path to the written JSONL file.
    """
    with open(output_path, "w", encoding="utf-8") as f:
        for qa in qa_results:
            record = {
                "prompt": _fold_context_into_prompt(
                    qa, retriever_k, context_char_limit
                ),
                "referenceResponse": qa["ground_truth_answer"],
                "category": "QuestionAndAnswer",
                "modelResponses": [
                    {
                        "response": qa["generated_answer"],
                        "modelIdentifier": rag_source_id,
                    }
                ],
            }
            f.write(json.dumps(record) + "\n")

    return output_path


def _upload_dataset_to_s3(
    s3_client: Any,
    local_path: str,
    bucket: str,
    s3_key: str,
) -> str:
    """Upload a local JSONL file to S3.

    Args:
        s3_client: boto3 S3 client
        local_path: Path to local JSONL file
        bucket: S3 bucket name
        s3_key: S3 object key

    Returns:
        str: S3 URI of the uploaded file
    """
    with open(local_path, "rb") as f:
        s3_client.put_object(
            Bucket=bucket,
            Key=s3_key,
            Body=f.read(),
            ContentType="application/jsonlines",
        )
    s3_uri = f"s3://{bucket}/{s3_key}"
    logger.debug("Uploaded evaluation dataset to %s", s3_uri)
    return s3_uri


def _submit_evaluation_job(
    bedrock_client: Any,
    job_name: str,
    role_arn: str,
    evaluator_model: str,
    input_s3_uri: str,
    output_s3_uri: str,
    rag_source_id: str,
    dataset_name: str,
    phase_key: str,
) -> str:
    """Submit a Bedrock ModelEvaluation batch job.

    Uses the BYOI (Bring Your Own Inference) pattern with a precomputed inference source: the
    dataset's ``modelResponses[].modelIdentifier`` must match ``inferenceSourceIdentifier``. The
    ModelEvaluation built-in metrics on Haiku return a numeric score natively (0% null,
    research-brief §7), unlike the RagEvaluation path whose plain-text judge output Bedrock failed to
    parse.

    Args:
        bedrock_client: boto3 bedrock client
        job_name: Unique job name
        role_arn: IAM role ARN for the evaluation job
        evaluator_model: Judge model identifier
        input_s3_uri: S3 URI of the prompt dataset JSONL
        output_s3_uri: S3 URI prefix for output
        rag_source_id: Precomputed-inference source identifier matching dataset records
        dataset_name: Name for the dataset in the job config
        phase_key: Phase key for job description

    Returns:
        str: Job ARN

    Raises:
        Exception: If job submission fails
    """
    response = bedrock_client.create_evaluation_job(
        jobName=job_name,
        jobDescription=f"DS Agent evaluation for {phase_key}",
        roleArn=role_arn,
        applicationType="ModelEvaluation",
        inferenceConfig={
            "models": [
                {
                    "precomputedInferenceSource": {
                        "inferenceSourceIdentifier": rag_source_id
                    }
                }
            ]
        },
        outputDataConfig={"s3Uri": output_s3_uri},
        evaluationConfig={
            "automated": {
                "datasetMetricConfigs": [
                    {
                        # ModelEvaluation "model as a judge" only supports the "General" task type;
                        # "QuestionAndAnswer" (the old RagEvaluation task type) is rejected at submit.
                        "taskType": "General",
                        "dataset": {
                            "name": dataset_name,
                            "datasetLocation": {"s3Uri": input_s3_uri},
                        },
                        "metricNames": BEDROCK_EVAL_METRICS,
                    }
                ],
                "evaluatorModelConfig": {
                    "bedrockEvaluatorModels": [{"modelIdentifier": evaluator_model}]
                },
            }
        },
    )
    job_arn = response["jobArn"]
    logger.info("Submitted evaluation job %s — ARN: %s", job_name, job_arn)
    return job_arn


class JudgeCancelledError(RuntimeError):
    """Raised in a judge split when the other split failed and set the stop event."""


def _stop_unfinished_jobs(bedrock_client: Any, job_infos: List[Dict[str, Any]]) -> None:
    """Stop each submitted evaluation job that has not completed; never raise."""
    for info in job_infos:
        if info.get("completed"):
            continue
        try:
            bedrock_client.stop_evaluation_job(jobIdentifier=info["job_arn"])
            logger.warning(
                "Stopped evaluation job %s after a judge failure", info["job_arn"]
            )
        except Exception as stop_exc:  # pylint: disable=broad-exception-caught
            logger.warning(
                "Could not stop evaluation job %s: %s", info["job_arn"], stop_exc
            )


def _poll_evaluation_job(
    bedrock_client: Any,
    job_arn: str,
    timeout_minutes: int = BEDROCK_EVAL_TIMEOUT_MINUTES,
    poll_interval: int = BEDROCK_EVAL_POLL_INTERVAL_SECONDS,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Poll a Bedrock evaluation job until completion or timeout.

    Args:
        bedrock_client: boto3 bedrock client
        job_arn: ARN of the evaluation job
        timeout_minutes: Max wait time in minutes
        poll_interval: Seconds between polls
        stop_event: When set by a sibling split's failure, stop polling and raise
            JudgeCancelledError at the next poll interval.

    Returns:
        Dict: Job response from get_evaluation_job

    Raises:
        TimeoutError: If job does not complete in time
        ValueError: If job fails or is stopped
        JudgeCancelledError: If stop_event is set while waiting between polls.
    """
    max_polls = (timeout_minutes * 60) // poll_interval

    for i in range(max_polls):
        response = bedrock_client.get_evaluation_job(jobIdentifier=job_arn)
        status = response["status"]

        if status == "Completed":
            logger.info("Evaluation job completed: %s", job_arn)
            return response

        if status in ("Failed", "Stopped"):
            failure_messages = response.get("failureMessages", [])
            raise ValueError("Evaluation job %s: %s" % (status, failure_messages))

        if (i + 1) % 5 == 0:
            logger.info(
                "Evaluation job in progress (%d/%d polls) — %s",
                i + 1,
                max_polls,
                job_arn,
            )

        if stop_event is None:
            time.sleep(poll_interval)
        elif stop_event.wait(poll_interval):
            raise JudgeCancelledError(
                f"the other judge split failed; stopping {job_arn}"
            )

    raise TimeoutError(
        "Evaluation job timed out after %d minutes: %s" % (timeout_minutes, job_arn)
    )


def _parse_evaluation_results(
    s3_client: Any,
    output_s3_uri: str,
    job_name: str,
) -> List[Dict[str, Any]]:
    """Parse Bedrock Evaluations output from S3.

    Lists all _output.jsonl files recursively under the job output prefix
    and extracts per-question score records.

    Args:
        s3_client: boto3 S3 client
        output_s3_uri: S3 URI from outputDataConfig
        job_name: Evaluation job name

    Returns:
        List of per-question score dicts from the output JSONL
    """
    parts = output_s3_uri.replace("s3://", "").split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    search_prefix = f"{prefix}{job_name}/"
    per_question_records: List[Dict[str, Any]] = []
    paginator = s3_client.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=search_prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("_output.jsonl"):
                result_obj = s3_client.get_object(Bucket=bucket, Key=key)
                content = result_obj["Body"].read().decode("utf-8")
                for line in content.strip().split("\n"):
                    if line.strip():
                        per_question_records.append(json.loads(line))

    logger.debug(
        "Parsed %d records from evaluation output for job %s",
        len(per_question_records),
        job_name,
    )
    return per_question_records


def _record_scores_list(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the per-metric score entries from a Bedrock output record.

    Reads the ModelEvaluation shape ``automatedEvaluationResult.scores`` and falls back to the
    RagEvaluation shape ``conversationTurns[0].results`` so persisted RagEvaluation output stays
    parseable during the migration.

    Args:
        record: One output JSONL record.

    Returns:
        List of ``{metricName, result, errorMessages?}`` entries (empty if neither shape is present).
    """
    auto = record.get("automatedEvaluationResult")
    if isinstance(auto, dict) and auto.get("scores") is not None:
        return auto["scores"]
    turns = record.get("conversationTurns", [])
    return turns[0].get("results", []) if turns else []


def _extract_scores_from_records(
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract per-question scores, coverage, and diagnostic means from output records.

    Reads the ModelEvaluation ``automatedEvaluationResult.scores`` shape with a RagEvaluation
    fallback. Metric names carry a ``Builtin.`` prefix (e.g. ``Builtin.Correctness``); the prefix is
    stripped and the name lowercased so ``per_question_scores`` and ``coverage`` keys join
    ``SYNC_JUDGE_DIMENSIONS``. ``averages`` keeps the capitalized Bedrock name (diagnostics only).

    Args:
        records: List of output JSONL records.

    Returns:
        Dict with ``per_question_scores`` (one lowercased ``{dim: score}`` dict per question),
        ``coverage`` (``{dim: [present, total]}``, lowercased), ``averages`` (capitalized, diagnostics),
        ``total_questions``, ``dropped_scores``, and ``dropped_by_dimension``.
    """
    metric_totals: Dict[str, float] = {}
    metric_counts: Dict[str, int] = {}
    coverage_present: Dict[str, int] = {}
    per_question_scores: List[Dict[str, float]] = []
    dropped_scores = 0
    # Per-dimension null tally + a sample error, so a degradation can name which
    # dimension failed to parse and why (Bedrock leaves the score null and puts the
    # cause in errorMessages, e.g. "Unable to parse score from the LLM judge response").
    dropped_by_dimension: Dict[str, Dict[str, Any]] = {}
    total_questions = len(records)

    for record in records:
        question_scores: Dict[str, float] = {}

        for score_entry in _record_scores_list(record):
            raw_name = score_entry.get("metricName", "")
            # Strip "Builtin." prefix, keep the capitalized name for diagnostics.
            metric_name = raw_name.replace("Builtin.", "")
            lower_name = metric_name.lower()
            result_val = score_entry.get("result")
            if result_val is None:
                dropped_scores += 1
                dim = dropped_by_dimension.setdefault(
                    lower_name, {"count": 0, "sample_error": None}
                )
                dim["count"] += 1
                if dim["sample_error"] is None:
                    errs = score_entry.get("errorMessages") or []
                    if errs:
                        dim["sample_error"] = str(errs[0])[:200]
                continue
            score_value = float(result_val)
            question_scores[lower_name] = score_value
            coverage_present[lower_name] = coverage_present.get(lower_name, 0) + 1

            if metric_name not in metric_totals:
                metric_totals[metric_name] = 0.0
                metric_counts[metric_name] = 0
            metric_totals[metric_name] += score_value
            metric_counts[metric_name] += 1

        per_question_scores.append(question_scores)

    averages: Dict[str, float] = {}
    for metric in metric_totals:
        if metric_counts[metric] > 0:
            averages[metric] = metric_totals[metric] / metric_counts[metric]

    # Coverage over the four judge dimensions we score; a dimension absent from every record
    # reports 0 present, which surfaces a fully-null dimension instead of hiding it.
    coverage: Dict[str, List[int]] = {
        dim: [coverage_present.get(dim, 0), total_questions]
        for dim in SYNC_JUDGE_DIMENSIONS
    }

    return {
        "per_question_scores": per_question_scores,
        "coverage": coverage,
        "averages": averages,
        "total_questions": total_questions,
        "dropped_scores": dropped_scores,
        "dropped_by_dimension": dropped_by_dimension,
    }


SYNC_JUDGE_DIMENSIONS = tuple(JUDGE_SPECS)


class JudgeIncompleteError(ValueError):
    """Raised when a judge result has no score at all for a weighted dimension."""


def require_judge_coverage(result: Dict[str, Any], split_name: str) -> None:
    """Fail when a weighted dimension was scored for no question.

    Args:
        result: A compute_llm_judge_scores result with a coverage map.
        split_name: The split, for the message.

    Raises:
        JudgeIncompleteError: If any SYNC_JUDGE_DIMENSIONS entry has zero coverage.
    """
    coverage = result.get("coverage") or {}
    if not coverage:
        return  # an empty split, or a result with no coverage map, has nothing to check
    missing = [
        dim for dim in SYNC_JUDGE_DIMENSIONS if coverage.get(dim, [0, 0])[0] == 0
    ]
    if missing:
        raise JudgeIncompleteError(
            f"judge returned no {', '.join(missing)} scores for split {split_name}"
        )


# Composite weighting: defined once so the COPRO search target cannot silently drift from
# the adoption and test metrics. 0.5 on recall, 0.125 on each of the four judge dimensions (sums to
# 1.0 when every dimension is present).
RECALL_WEIGHT: float = 0.5
JUDGE_DIMENSION_WEIGHT: float = 0.125


def composite_score(metrics: Dict[str, float]) -> float:
    """Compute the one fixed-weight composite evaluation score.

    Formula: ``0.5 * recall_over_words + 0.125 * (correctness + completeness + faithfulness +
    helpfulness)``. The weights are fixed and never renormalized: a missing or ``None`` term
    contributes ``0.0``. Under the ModelEvaluation path all four dimensions are present, so this
    is the exact formula; a rare residual null is scored 0 here and made visible by the degradation
    list plus coverage (recorded by the evaluation path), not by reweighting the arithmetic.

    Args:
        metrics: Mapping with ``recall_over_words`` and the ``SYNC_JUDGE_DIMENSIONS`` keys.

    Returns:
        Composite score in [0.0, 1.0].
    """

    def _term(key: str) -> float:
        value = metrics.get(key)
        return float(value) if value is not None else 0.0

    judge_sum = sum(_term(dim) for dim in SYNC_JUDGE_DIMENSIONS)
    return (
        RECALL_WEIGHT * _term("recall_over_words") + JUDGE_DIMENSION_WEIGHT * judge_sum
    )


def aggregate_per_question_composite(
    per_question_scores: List[Dict[str, float]],
    per_question_recall: List[float],
) -> Dict[str, Any]:
    """Compute a per-question composite via composite_score, then average.

    Joins each question's judge dimensions to its recall by position (both lists are built in the same
    question order — recall from the local pass, judge scores from the batch output), scores the fixed
    composite per question, and returns the mean. A question missing a dimension scores that dimension
    0 in composite_score; the null is surfaced separately via coverage and a ``dropped_scores``
    degradation. This is the coherent aggregation the async path previously skipped by feeding
    subset-means into composite_score.

    Args:
        per_question_scores: One ``{dimension: score}`` dict per question (lowercased dimension keys).
        per_question_recall: One ``recall_over_words`` value per question, in the same order.

    Returns:
        Dict with ``composite`` (mean of per-question composites), ``per_question_composite`` (the
        list), and ``n_scored`` (the number of questions aggregated).

    Raises:
        ValueError: If the two lists have different lengths (the positional join would be wrong).
    """
    if len(per_question_scores) != len(per_question_recall):
        raise ValueError(
            "per_question_scores/per_question_recall length mismatch "
            f"({len(per_question_scores)} vs {len(per_question_recall)}); "
            "the per-question join requires equal, same-order lists"
        )
    per_question_composite = [
        composite_score({"recall_over_words": recall, **dims})
        for dims, recall in zip(per_question_scores, per_question_recall, strict=True)
    ]
    n_scored = len(per_question_composite)
    composite = sum(per_question_composite) / n_scored if n_scored else 0.0
    return {
        "composite": composite,
        "per_question_composite": per_question_composite,
        "n_scored": n_scored,
    }


# Judge retry policy — mirrors the QA-generation/proposer pattern (retry throttling, then propagate),
# rather than swallowing infra failures into a fake 0 score.
_JUDGE_MAX_RETRIES: int = 3
_JUDGE_BACKOFF_SECONDS: float = 2.0


def _judge_is_throttle(exc: Exception) -> bool:
    """Return True when the exception looks like Bedrock throttling/rate-limiting."""
    blob = f"{type(exc).__name__} {exc}".lower()
    return "throttl" in blob or "toomanyrequests" in blob or "rate limit" in blob


def _extract_verdict(text: str) -> Optional[str]:
    """Pull the lowercased ``answer`` category from a judge response.

    Tries a full JSON object first, then a targeted ``"answer": "..."`` scan so an
    ``answer``-first response still parses even if a long ``reasoning`` truncated the JSON.
    Returns None when no answer field is present.
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group()).get("answer")
            if value is not None:
                return str(value).strip().lower()
        except json.JSONDecodeError:
            pass
    match = re.search(r'"answer"\s*:\s*"([^"]+)"', text)
    return match.group(1).strip().lower() if match else None


def _judge_one_dimension(
    template: str,
    answer_map: Dict[str, int],
    max_raw: int,
    gen_prompt: str,
    ground_truth: str,
    prediction: str,
    judge_model_id: str,
    client: Any,
    observability: Optional[Any] = None,
    experiment_id: Optional[str] = None,
    phase: str = "optimization",
) -> float:
    """Run one published judge prompt and return its category mapped + normalized to [0, 1].

    Retries Bedrock throttling with exponential backoff. Non-throttling errors (auth, validation)
    and exhausted throttling PROPAGATE, so a broken judge fails the stage via DSPy's error budget
    rather than silently scoring 0 (which would bias the ranking metric). A 0 is returned only for
    a genuine but unparseable/unrecognized verdict — the one case that is a real "no score".
    """
    prompt = (
        template.replace("{{prompt}}", gen_prompt)
        .replace("{{ground_truth}}", ground_truth)
        .replace("{{prediction}}", prediction)
    )
    for attempt in range(_JUDGE_MAX_RETRIES):
        try:
            response = client.converse(
                modelId=judge_model_id,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0.0, "maxTokens": 1024},
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            if _judge_is_throttle(exc) and attempt < _JUDGE_MAX_RETRIES - 1:
                time.sleep(_JUDGE_BACKOFF_SECONDS * (2**attempt))
                continue
            raise  # non-throttle, or exhausted throttling — propagate to the stage's error budget
        # Record the sync-judge Converse usage — exact, the dominant judge cost.
        if observability is not None:
            observability.record_converse_usage(
                phase=phase,
                role="llm_judge_sync",
                model_id=judge_model_id,
                usage=response.get("usage", {}),
                experiment_id=experiment_id,
                exactness="exact",
            )
        text = response["output"]["message"]["content"][0]["text"]
        verdict = _extract_verdict(text)
        if verdict is None:
            logger.warning("Sync judge unparseable response (scoring 0): %.200s", text)
            return 0.0
        raw = answer_map.get(verdict)
        if raw is None:
            logger.warning("Sync judge unrecognized category %r (scoring 0)", verdict)
            return 0.0
        return raw / max_raw
    return 0.0  # unreachable: the loop returns or raises


def compute_sync_judge_scores(
    question: Optional[str],
    context: Optional[str],
    reference: Optional[str],
    answer: Optional[str],
    judge_model_id: str,
    client: Any,
    context_char_limit: int = 12000,
    observability: Optional[Any] = None,
    experiment_id: Optional[str] = None,
    phase: str = "optimization",
) -> Dict[str, float]:
    """Score an answer 0-1 per dimension using the published Claude Haiku 4.5 judge prompts.

    A synchronous LLM-as-judge for inline use as a DSPy/COPRO metric (unlike the async batch
    ``compute_llm_judge_scores``, which drives Bedrock Evaluations with the same published prompts).
    Runs one Converse call per dimension (four total), maps each published Likert category to its
    score and normalizes to [0, 1]. Throttling is retried with backoff; a non-throttling error or
    exhausted throttling PROPAGATES, so DSPy scores that example as a metric failure against its
    error budget rather than silently crediting a 0. ``client`` is a shared bedrock-runtime client
    (created once by the caller) to avoid per-call client construction.

    Args:
        question: The user question.
        context: Retrieved context the answer should be grounded in (truncated to bound tokens).
        reference: Ground-truth answer.
        answer: The model answer under evaluation.
        judge_model_id: Bedrock model id for the judge (Claude Haiku 4.5).
        client: A bedrock-runtime client.
        context_char_limit: Max context characters sent to the judge (cost/latency guard).
        observability: Optional Observability; when set, each Converse usage is recorded as
            the exact ``llm_judge_sync`` role.
        experiment_id: Attribution id stamped on the recorded usage (None outside the loop).
        phase: Phase the judge cost is recorded under (the DSPy run's phase).

    Returns:
        Dict mapping each of SYNC_JUDGE_DIMENSIONS to a float in [0, 1].
    """
    zero = {d: 0.0 for d in SYNC_JUDGE_DIMENSIONS}
    if not answer or not reference:
        return zero
    # The published {{prompt}} is the full prompt the generator saw: context + question.
    gen_prompt = f"{(context or '')[:context_char_limit]}\n\nQuestion: {question or ''}"
    return {
        dim: _judge_one_dimension(
            template=template,
            answer_map=answer_map,
            max_raw=max_raw,
            gen_prompt=gen_prompt,
            ground_truth=reference,
            prediction=answer,
            judge_model_id=judge_model_id,
            client=client,
            observability=observability,
            experiment_id=experiment_id,
            phase=phase,
        )
        for dim, (template, answer_map, max_raw) in JUDGE_SPECS.items()
    }


# pylint: disable=too-many-arguments,too-many-positional-arguments
# Internal helper; the parameters just pass through the caller's context.
def _count_batch_judge_tokens(
    qa_results: List[Dict[str, Any]],
    evaluator_model: str,
    observability: Any,
    phase: str,
    experiment_id: Optional[str],
    client: Any = None,
    split_name: Optional[str] = None,
    retriever_k: int = 10,
    context_char_limit: int = 12000,
) -> None:
    """Count the batch judge's input tokens and record them as a lower bound.

    Bedrock Evaluations returns no token counts. Each question's record is counted
    as submitted (the prompt with its folded context, the reference and the
    response) and multiplied by the number of judge calls Bedrock makes for it, one
    per metric. Bedrock's own judge template and the judge's output are not visible,
    so the figure is a lower bound. Counted per question to stay under the model's
    200000-token CountTokens limit. Inference-profile prefixes (us./eu./apac.) are
    stripped, as CountTokens rejects them. If CountTokens is denied or fails, a
    degradation is recorded, so a missing grant never fails the run.
    """
    if observability is None:
        return
    base_model = re.sub(r"^(us|eu|apac)\.", "", evaluator_model)

    try:
        if client is None:
            client = get_boto3_session().client(
                "bedrock-runtime", config=get_boto3_client_config()
            )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.warning(
            "Batch-judge client init failed (%s); recording degradation", exc
        )
        observability.record_degradation(
            phase,
            "llm_judge_batch",
            "count_tokens_failed",
            step="count_tokens",
            split=split_name,
            details={"error": str(exc)},
        )
        return

    # Per-question resilience: one CountTokens failure (e.g. a throttle) must not
    # discard the counts already summed. Accumulate what succeeds, count failures,
    # and still emit the partial lower bound.
    total = 0
    failed = 0
    error_counts: Dict[str, int] = {}  # per exception-class distribution of failures
    # Bedrock sends each record to the judge once per metric.
    calls_per_question = len(BEDROCK_EVAL_METRICS)
    for qa in qa_results:
        try:
            # The same three fields the evaluation dataset submits for this question,
            # built with the same limits.
            payload = "\n".join(
                (
                    _fold_context_into_prompt(qa, retriever_k, context_char_limit),
                    str(qa.get("ground_truth_answer", "")),
                    str(qa.get("generated_answer", "")),
                )
            )
            resp = client.count_tokens(
                modelId=base_model,
                input={
                    "converse": {
                        "messages": [{"role": "user", "content": [{"text": payload}]}]
                    }
                },
            )
            total += int(resp.get("inputTokens", 0)) * calls_per_question
        except Exception as exc:  # pylint: disable=broad-exception-caught
            failed += 1
            key = str(exc)
            error_counts[key] = error_counts.get(key, 0) + 1

    if failed:
        logger.warning(
            "Batch-judge CountTokens failed for %d/%d questions",
            failed,
            len(qa_results),
        )
        # Stable reason for a countable summary; the per-error-class distribution
        # (so heterogeneous failures are not collapsed to the last one) rides in details.
        observability.record_degradation(
            phase,
            "llm_judge_batch",
            "count_tokens_failed",
            count=failed,
            step="count_tokens",
            split=split_name,
            details={"errors": error_counts},
        )
    if total > 0:
        observability.record_converse_usage(
            phase=phase,
            role="llm_judge_batch",
            model_id=evaluator_model,
            usage={"inputTokens": total},
            experiment_id=experiment_id,
            exactness="lower_bound",
            submitted_questions=len(qa_results) - failed,
            judge_calls=(len(qa_results) - failed) * calls_per_question,
            note=(
                "lower bound: each submitted record counted once per judge call; "
                "Bedrock's judge template and the judge's output are not counted"
            ),
        )


def _warn_low_coverage(
    coverage: Dict[str, List[int]],
    phase_key: str,
    split_name: str,
    threshold: float = COVERAGE_WARN_THRESHOLD,
) -> None:
    """Log a warning for any judge dimension whose coverage is below the threshold.

    Args:
        coverage: ``{dimension: [present, total]}`` from ``_extract_scores_from_records``.
        phase_key: The step name (e.g. ``exp-001``), for the warning context.
        split_name: Split identifier (e.g. ``val``), for the warning context.
        threshold: Minimum acceptable present/total fraction (default ``COVERAGE_WARN_THRESHOLD``).
    """
    for dim, (present, total) in coverage.items():
        if total and present / total < threshold:
            logger.warning(
                "Judge dimension %s coverage %d/%d (%.0f%%) below %.0f%% for %s/%s — "
                "a null-heavy dimension depresses the composite; check the batch judge",
                dim,
                present,
                total,
                100 * present / total,
                100 * threshold,
                phase_key,
                split_name,
            )


def compute_llm_judge_scores(
    qa_results: List[Dict[str, Any]],
    s3_bucket: str,
    session_id: str,
    phase_key: str,
    split_name: str,
    evaluator_model: str,
    role_arn: str,
    generator_model_id: str,
    retriever_k: int = 10,
    observability: Optional[Any] = None,
    experiment_id: Optional[str] = None,
    cost_phase: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Compute LLM-judge scores via Bedrock Evaluations batch API.

    Prepares a BYOI prompt dataset, uploads to S3, submits one or more
    evaluation jobs (chunked at 1000 prompts per dataset), polls for
    completion, and parses per-question scores.

    Args:
        qa_results: List of dicts with question, generated_answer,
                    ground_truth_answer, retrieved_contexts
        s3_bucket: S3 bucket for datasets and output
        session_id: Session identifier
        phase_key: The step name used for the judge folder and job name (e.g. "exp-001").
        split_name: Split identifier (e.g., "train", "val")
        evaluator_model: Bedrock judge model ID
        role_arn: IAM role ARN for the evaluation job
        generator_model_id: Bedrock model_id of the generator
        retriever_k: Max passages per record (defensive cap)
        observability: Optional Observability; when set, the submitted judge input is counted
            via CountTokens and recorded as the ``llm_judge_batch`` lower bound.
        experiment_id: Attribution id stamped on the recorded usage (None outside the loop).
        cost_phase: Ledger phase for the recorded judge cost and degradations. Defaults to
            ``phase_key`` when unset, so the folder name and the cost phase coincide unless the
            caller splits them (an experiment step records cost under ``materialization``).
        stop_event: When set by a sibling split's failure, stop polling and, on a
            failure here, stop this split's still-running jobs before re-raising.

    Returns:
        Dict with per_question_scores, averages, and total_questions

    Raises:
        ValueError: If role_arn is empty or job fails
        TimeoutError: If job does not complete in time
    """
    if not role_arn:
        raise ValueError("BEDROCK_EVAL_ROLE_ARN is required for LLM-judge scoring")

    if not qa_results:
        logger.warning(
            "No QA results provided for %s/%s — returning empty scores",
            phase_key,
            split_name,
        )
        return {
            "per_question_scores": [],
            "coverage": {},
            "averages": {},
            "total_questions": 0,
        }

    # Setup AWS clients
    session = get_boto3_session()
    client_config = get_boto3_client_config()
    s3_client = session.client("s3", config=client_config)
    bedrock_client = session.client("bedrock", config=client_config)

    rag_source_id = f"ds-agent-{session_id}"

    # Count the submitted judge input for a lower_bound token line.
    # Best-effort and degradation-guarded, so it never blocks or fails scoring.
    _count_batch_judge_tokens(
        qa_results,
        evaluator_model,
        observability,
        cost_phase or phase_key,
        experiment_id,
        split_name=split_name,
        retriever_k=retriever_k,
    )

    # Chunk QA results into batches of 1000
    chunks = [
        qa_results[i : i + BEDROCK_EVAL_MAX_PROMPTS_PER_DATASET]
        for i in range(0, len(qa_results), BEDROCK_EVAL_MAX_PROMPTS_PER_DATASET)
    ]

    logger.info(
        "Submitting %d evaluation batch(es) for %s/%s (%d total questions)",
        len(chunks),
        phase_key,
        split_name,
        len(qa_results),
    )

    # Submit one job per chunk, then poll. Both share one try: a failure in either —
    # including a sibling split setting stop_event — stops this split's still-running
    # jobs before re-raising, so no judge job is left running after the run gives up.
    job_infos: List[Dict[str, Any]] = []
    timestamp = get_iso_timestamp().replace(":", "-").replace("+", "")
    all_records: List[Dict[str, Any]] = []
    try:
        for batch_idx, chunk in enumerate(chunks):
            batch_suffix = f"-batch-{batch_idx}" if len(chunks) > 1 else ""
            job_name = f"ds-eval-{phase_key}-{split_name}{batch_suffix}-{timestamp}"
            # Bedrock job names: lowercase alphanumeric + hyphens only, max 63 chars
            job_name = re.sub(r"[^a-z0-9\-]", "-", job_name.lower())[:63].rstrip("-")

            dataset_s3_key = (
                f"sessions/{session_id}/evaluations/{phase_key}/"
                f"{split_name}_prompt_dataset{batch_suffix}.jsonl"
            )
            output_s3_prefix = (
                f"sessions/{session_id}/evaluations/{phase_key}/"
                f"{split_name}_output{batch_suffix}/"
            )

            # Prepare and upload dataset
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".jsonl", delete=False
            ) as tmp:
                tmp_path = tmp.name

            _prepare_evaluation_dataset(
                qa_results=chunk,
                rag_source_id=rag_source_id,
                output_path=tmp_path,
                retriever_k=retriever_k,
            )

            input_s3_uri = _upload_dataset_to_s3(
                s3_client=s3_client,
                local_path=tmp_path,
                bucket=s3_bucket,
                s3_key=dataset_s3_key,
            )

            # Clean up temp file
            os.unlink(tmp_path)

            output_s3_uri = f"s3://{s3_bucket}/{output_s3_prefix}"
            dataset_name = f"ds-agent-{phase_key}-{split_name}{batch_suffix}"

            # Submit job with retry for throttling
            job_arn = _submit_with_retry(
                bedrock_client=bedrock_client,
                job_name=job_name,
                role_arn=role_arn,
                evaluator_model=evaluator_model,
                input_s3_uri=input_s3_uri,
                output_s3_uri=output_s3_uri,
                rag_source_id=rag_source_id,
                dataset_name=dataset_name,
                phase_key=phase_key,
            )

            job_infos.append(
                {
                    "job_arn": job_arn,
                    "job_name": job_name,
                    "output_s3_uri": output_s3_uri,
                    "completed": False,
                }
            )

        # Poll all jobs to completion
        for job_info in job_infos:
            _poll_evaluation_job(
                bedrock_client=bedrock_client,
                job_arn=job_info["job_arn"],
                stop_event=stop_event,
            )
            job_info["completed"] = True

            records = _parse_evaluation_results(
                s3_client=s3_client,
                output_s3_uri=job_info["output_s3_uri"],
                job_name=job_info["job_name"],
            )
            all_records.extend(records)
    except Exception:
        _stop_unfinished_jobs(bedrock_client, job_infos)
        raise

    # Aggregate scores across all batches
    result = _extract_scores_from_records(records=all_records)

    dropped = result.get("dropped_scores", 0)
    if observability is not None and dropped:
        # One stable reason keeps the rollup summary countable; the actual parse errors
        # go in details.by_dimension so each dimension keeps its own count and sample.
        observability.record_degradation(
            phase_key,
            "llm_judge_batch",
            "dropped_scores",
            count=dropped,
            step="batch_judge_scoring",
            split=split_name,
            details={
                "total_questions": result.get("total_questions", 0),
                "by_dimension": result.get("dropped_by_dimension", {}),
            },
        )

    _warn_low_coverage(result.get("coverage", {}), phase_key, split_name)

    logger.info(
        "LLM-judge scoring complete for %s/%s (generator %s) — %d questions, averages: %s",
        phase_key,
        split_name,
        generator_model_id,
        result["total_questions"],
        json.dumps(result["averages"], indent=2),
    )

    return result


def _submit_with_retry(
    bedrock_client: Any,
    job_name: str,
    role_arn: str,
    evaluator_model: str,
    input_s3_uri: str,
    output_s3_uri: str,
    rag_source_id: str,
    dataset_name: str,
    phase_key: str,
    max_retries: int = 3,
    base_backoff: float = 2.0,
) -> str:
    """Submit evaluation job with exponential backoff retry for throttling.

    Args:
        bedrock_client: boto3 bedrock client
        job_name: Unique job name
        role_arn: IAM role ARN
        evaluator_model: Judge model identifier
        input_s3_uri: S3 URI of prompt dataset
        output_s3_uri: S3 URI prefix for output
        rag_source_id: RAG source identifier
        dataset_name: Dataset name for the job
        phase_key: Phase key for description
        max_retries: Maximum retry attempts
        base_backoff: Base backoff in seconds

    Returns:
        str: Job ARN

    Raises:
        Exception: If all retries exhausted
    """
    for attempt in range(max_retries + 1):
        try:
            return _submit_evaluation_job(
                bedrock_client=bedrock_client,
                job_name=job_name,
                role_arn=role_arn,
                evaluator_model=evaluator_model,
                input_s3_uri=input_s3_uri,
                output_s3_uri=output_s3_uri,
                rag_source_id=rag_source_id,
                dataset_name=dataset_name,
                phase_key=phase_key,
            )
        except Exception as exc:
            if (
                attempt < max_retries
                and classify_exception(exc) is ErrorClass.THROTTLING
            ):
                delay = base_backoff * (2**attempt)
                logger.warning(
                    "Throttled submitting eval job (attempt %d), "
                    "retrying in %.1fs: %s",
                    attempt + 1,
                    delay,
                    exc,
                )
                time.sleep(delay)
                continue
            raise
    # Unreachable but satisfies type checker
    raise RuntimeError("Exhausted retries for evaluation job submission")
