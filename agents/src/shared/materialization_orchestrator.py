"""materialization_orchestrator.py - Phase 2 orchestrator for the DS Agent system.

Sequential workflow orchestrating Steps 4A-5:
Ingest KB → Execute Experiment → DSPy Optimization → Compute Evaluation.
Graph scaffolding removed — plain sequential Python calling preserved node logic.
Q&A runs against one shared KnowledgeBaseRag, which takes its knowledge base and retrieval
settings as constructor arguments rather than from the environment.
"""

import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from logging import Logger
from typing import Any, Dict, List, Optional, Tuple

import dspy

import ds_agent.utils.aws as _session_helper
from ds_agent.utils.aws import get_boto3_client_config, get_logger
from shared.circuit_breaker import StageOutcome, classify_exception
from shared.config import DSConfig
from shared.dspy_optimizers import NEmulationLM
from shared.evaluation import (
    aggregate_per_question_composite,
    composite_score,
    compute_llm_judge_scores,
    compute_recall_over_words,
    compute_sync_judge_scores,
    require_judge_coverage,
)
from shared.experiment_naming import MATERIALIZATION_PHASE, experiment_folder
from shared.ingestion_workflow import (
    BedrockKBIngestionWorkflow,
    IngestionError,
    ValidationError,
)
from shared.kb_rag import DEFAULT_SYSTEM_PROMPT, KnowledgeBaseRag, SizeLimitError
from shared.models import ExperimentConfig, ModelConfig

# Retry constants for Bedrock API throttling
MAX_RETRIES: int = 3

# A prompt_template shorter than this is not a real instruction (for example a stray token like
# "DSPY"); the COPRO seed falls back to the same DEFAULT_SYSTEM_PROMPT the QA chain uses.
MIN_SEED_CHARS: int = 20
BASE_BACKOFF_SECONDS: float = 2.0

# QA Q&A parallelism — one source for both the recorded "qa" stage concurrency and the
# executor pool size, so the circuit-breaker outcome cannot report a worker count that
# differs from the one actually used.
DEFAULT_QA_PARALLEL_WORKERS: int = 20


def _qa_parallel_workers() -> int:
    """Return the QA Q&A thread-pool size (env DS_QA_PARALLEL_WORKERS, default 20)."""
    return int(os.environ.get("DS_QA_PARALLEL_WORKERS", str(DEFAULT_QA_PARALLEL_WORKERS)))

# Adaptive fallback: on a per-question 1 MB overflow, shrink numberOfResults by
# FALLBACK_STEP toward FALLBACK_FLOOR until the response fits. A fixed step preserves more breadth
# on a marginal overflow than halving; overflow is a rare tail event, so the extra retries are cheap.
FALLBACK_FLOOR: int = 5
FALLBACK_STEP: int = 10

# Persisted per-experiment answer layout — the single source of truth shared by the writer
# (__persist_answers_to_s3) and the reader (OptimizationOrchestrator._load_persisted_answers),
# so a path change can never silently desync the two and self-disable the load.
TRAINING_ANSWERS_FILE: str = "training_answers.json"
VALIDATION_ANSWERS_FILE: str = "validation_answers.json"

# Per-question recall/judge scores live in a sibling artifact rather than pipeline_state: the
# judge_scores have no reader and the recall_scores are needed only by
# OptimizationOrchestrator._build_scored_qa_list, which loads this file for exp-001 (iteration 0).
# Keeping them out of pipeline_state removes ~1100 array entries of clutter from the state blob.
PER_QUESTION_SCORES_FILE: str = "per_question_scores.json"


# DSPy knobs (breadth, depth, init_temperature, eval threads/max_errors, log_level) are resolved
# at runtime inside __run_dspy_optimization from config.json (env override), not as module
# constants.


def _resolve_copro_seed(prompt_template: str, persona: str) -> str:
    """Build the prompt COPRO starts from: the current prompt with ``{persona}`` filled in.

    The answering prompt is set by the EDA agent (first build) and by COPRO, never by the
    optimizing agent. If it is empty or too short to be a real instruction (for example a stray
    "DSPY" token), fall back to ``DEFAULT_SYSTEM_PROMPT`` so COPRO improves the real production
    prompt instead of noise.

    Args:
        prompt_template: The current prompt body (may be empty or a placeholder).
        persona: The value substituted into the ``{persona}`` token.

    Returns:
        The persona-filled prompt COPRO starts from.
    """
    raw = prompt_template or ""
    if len(raw.strip()) < MIN_SEED_CHARS:
        raw = DEFAULT_SYSTEM_PROMPT
    return raw.replace("{persona}", persona)


def _extract_copro_scores(module: Any, seed: str) -> tuple:
    """Pull incumbent/promoted scores, per-depth stats, and every candidate from a COPRO module.

    The incumbent is the candidate whose instruction matches the seed (using COPRO's stored
    normalization, ``.strip('"').strip()``); the promoted is the first (highest-scoring) entry.
    ``candidates`` is the full ``{instruction, score, depth}`` list of every intermediary COPRO
    generated (``track_stats=True``), for persistence to S3.

    Returns ``(incumbent_score, promoted_score, stats_by_depth, candidates)`` with Nones/[] when
    absent.
    """
    candidates = getattr(module, "candidate_programs", None) or []
    promoted = candidates[0].get("score") if candidates else None
    seed_norm = seed.strip('"').strip()
    incumbent = next(
        (
            c.get("score")
            for c in candidates
            if (c.get("instruction") or "").strip('"').strip() == seed_norm
        ),
        None,
    )
    candidate_records = [
        {
            "instruction": c.get("instruction"),
            "score": c.get("score"),
            "depth": c.get("depth"),
        }
        for c in candidates
    ]
    stats: List[Dict[str, Any]] = []
    for depth_stats in (getattr(module, "results_best", {}) or {}).values():
        maxes = depth_stats.get("max", [])
        avgs = depth_stats.get("average", [])
        mins = depth_stats.get("min", [])
        stds = depth_stats.get("std", [])
        for i, mx in enumerate(maxes):
            stats.append(
                {
                    "depth": i + 1,
                    "max": mx,
                    "avg": avgs[i] if i < len(avgs) else None,
                    "min": mins[i] if i < len(mins) else None,
                    "std": stds[i] if i < len(stds) else None,
                }
            )
        break  # single predictor (ChainOfThought(RAGAnswer))
    return incumbent, promoted, stats, candidate_records


def _is_throttling(exc: Exception) -> bool:
    """Return True when the exception looks like Bedrock rate-limiting/throttling.

    Detected by exception class name or message (litellm.RateLimitError, Bedrock
    ThrottlingException / "Too many", or a DSPy "Execution cancelled" whose message
    hints at rate limits) so no litellm import is required. Best-effort: a generic
    cancellation with no rate hint is treated as a non-throttling failure.
    """
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "ratelimit" in name or "throttl" in name:
        return True
    if "throttl" in msg or "too many" in msg or "rate limit" in msg:
        return True
    if "execution cancelled" in msg and ("rate" in msg or "throttl" in msg):
        return True
    return False


# Transient transport / 5xx error codes and markers that SHOULD be retried with backoff (like
# throttling), as distinct from deterministic errors (the 1 MB SizeLimitError, a ValidationException)
# that must reach the caller at once.
_TRANSIENT_CLIENT_CODES = frozenset(
    {
        "ServiceUnavailableException",
        "ServiceUnavailable",
        "InternalServerException",
        "InternalServerError",
        "InternalFailure",
        "RequestTimeout",
        "RequestTimeoutException",
        "ModelTimeoutException",
    }
)
_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "endpointconnection",
    "connectionerror",
    "service unavailable",
    "serviceunavailable",
    "internal server error",
    "incompleteread",
)


def _is_transient(exc: Exception) -> bool:
    """Return True for a retryable transient error: throttling or a transport/5xx blip.

    Deterministic errors — the 1 MB ``SizeLimitError`` and other ``ValidationException``s — are NOT
    transient and must propagate to the caller at once rather than burning backoff.

    Args:
        exc: The exception raised by the RAG chain invocation.

    Returns:
        True when the error is throttling or a transient transport/5xx failure worth retrying.
    """
    if _is_throttling(exc):
        return True
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        if response.get("Error", {}).get("Code", "") in _TRANSIENT_CLIENT_CODES:
            return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(marker in name or marker in msg for marker in _TRANSIENT_MARKERS)


def _summarize_retrieval_resilience(
    fallback_events: List[Any], skipped_questions: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Build the per-call ``retrieval_resilience`` summary.

    Collapses the per-step ``fallback_events`` into one reduction entry per question
    (``original_number_of_results`` = the highest breadth it started at, ``reduced_to`` = the
    lowest it fell to) and lists the floor-overflow skips. The connection-warmup probe (index
    -1) is excluded — it is not a scored question. ``q_index`` is a bare integer here; callers
    namespace it by split when merging.

    Args:
        fallback_events: ``(index, prev_n, reduced_n)`` tuples appended on each shrink step.
        skipped_questions: ``{"index", "reason"}`` dicts for questions skipped at the floor.

    Returns:
        ``{"reductions": [...], "skips": [...], "reduction_count": int, "skip_count": int}``.
    """
    by_index: Dict[int, Dict[str, Any]] = {}
    for index, prev_n, reduced_n in fallback_events:
        if index < 0:  # warmup probe, not a scored question
            continue
        entry = by_index.get(index)
        if entry is None:
            by_index[index] = {
                "q_index": index,
                "original_number_of_results": prev_n,
                "reduced_to": reduced_n,
                "reason": "1 MB overflow",
            }
        else:
            entry["original_number_of_results"] = max(
                entry["original_number_of_results"], prev_n
            )
            entry["reduced_to"] = min(entry["reduced_to"], reduced_n)

    reductions = sorted(by_index.values(), key=lambda r: r["q_index"])
    skips = [{"q_index": s["index"], "reason": s["reason"]} for s in skipped_questions]
    return {
        "reductions": reductions,
        "skips": skips,
        "reduction_count": len(reductions),
        "skip_count": len(skips),
    }


def merge_retrieval_resilience(
    labeled_parts: List[Tuple[Optional[str], Dict[str, Any]]],
) -> Dict[str, Any]:
    """Merge per-call ``retrieval_resilience`` summaries into one.

    Concatenates the ``reductions``/``skips`` lists and re-sums the counts. When a part carries a
    non-empty split ``label`` (e.g. ``"train"``/``"val"``/``"test"``), each ``q_index`` is
    namespaced (``"train:73"``) so indices from different QA calls do not collide. A ``None``/empty
    label leaves already-namespaced indices untouched (used when combining node-level summaries).

    Args:
        labeled_parts: ``(label, summary)`` pairs to merge.

    Returns:
        The merged ``retrieval_resilience`` dict.
    """
    reductions: List[Dict[str, Any]] = []
    skips: List[Dict[str, Any]] = []
    for label, summary in labeled_parts:
        for reduction in summary.get("reductions", []):
            q_index = (
                f"{label}:{reduction['q_index']}" if label else reduction["q_index"]
            )
            reductions.append({**reduction, "q_index": q_index})
        for skip in summary.get("skips", []):
            q_index = f"{label}:{skip['q_index']}" if label else skip["q_index"]
            skips.append({**skip, "q_index": q_index})
    return {
        "reductions": reductions,
        "skips": skips,
        "reduction_count": len(reductions),
        "skip_count": len(skips),
    }


def _make_rag_metric(
    metric_name: str,
    judge_model_id: str,
    judge_client: Optional[Any],
    observability: Optional[Any] = None,
    experiment_id: Optional[str] = None,
    phase: str = "optimization",
    judge_failures: Optional[List[str]] = None,
) -> Any:
    """Build the COPRO metric closure: composite (recall + sync judge) or recall_over_words.

    Extracted to module level so the metric-selection wiring is unit-testable with a fake judge
    client (the closure otherwise lives inside __run_dspy_optimization). ``judge_client`` is unused
    for the recall path and may be None. ``observability`` (when set) captures the sync judge's
    Converse usage as the exact ``llm_judge_sync`` role. When ``judge_failures`` is given, each
    sync-judge exception appends its error class to the list and re-raises, so the caller can
    record one degradation per class after ``compile()``; DSPy still counts the error toward
    its max_errors.
    """

    def rag_metric(
        example: Any, prediction: Any, trace: Any = None
    ) -> float:  # pylint: disable=unused-argument
        recall = compute_recall_over_words(
            model_output=prediction.answer, target_output=example.answer
        )
        if metric_name != "composite":
            return recall
        try:
            dims = compute_sync_judge_scores(
                question=getattr(example, "question", None),
                context=getattr(example, "context", None),
                reference=example.answer,
                answer=prediction.answer,
                judge_model_id=judge_model_id,
                client=judge_client,
                observability=observability,
                experiment_id=experiment_id,
                phase=phase,
            )
        except Exception as exc:
            # list.append is thread-safe, so the COPRO eval threads can share the list.
            if judge_failures is not None:
                judge_failures.append(classify_exception(exc).value)
            raise  # DSPy still counts it toward max_errors
        return composite_score({"recall_over_words": recall, **dims})

    return rag_metric


class MaterializationOrchestrator:
    """
    Phase 2 orchestrator: build RAG chatbot, optimize prompt, compute evaluation scores.

    Sequential workflow calling four node methods in order:
    _ingest_kb_node → _execute_experiment_node → _dspy_optimization_node
    → _compute_evaluation_node

    Reusable — called once for initial build and again for each Bayesian
    optimization iteration. Uses Context for audit logging.
    """

    logger: Logger = get_logger(f"{__name__}.MaterializationOrchestrator")

    def __init__(
        self,
        config: DSConfig,
        session_id: str,
        factory: Optional[Any] = None,
        ctx: Optional[Any] = None,
        observability: Optional[Any] = None,
        experiment_id: Optional[str] = None,
    ) -> None:
        """
        Initialize the Phase 2 orchestrator.

        Args:
            config: DSConfig instance for configuration management
            session_id: Session identifier for this optimization run
            factory: DSAgentFactory instance (unused directly but kept for
                     consistency with the factory pattern)
            ctx: Context instance for audit logging. When None (subprocess mode),
                 tracing is skipped and the parent process handles trace entries.
            observability: Observability instance for token/cost capture.
                 When None, a disabled no-op is used so producers can always call it.
            experiment_id: Attribution id (exp-NNN) stamped on this experiment's
                 records; None outside the experiment loop.
        """
        from shared.observability import Observability

        self.config = config
        self.session_id = session_id
        self.factory = factory
        self.ctx = ctx
        self.observability = observability or Observability(session_id, enabled=False)
        self.experiment_id = experiment_id
        # One outcome per stage attempt this run; read by run_single_experiment's stdout.
        self.stage_outcomes: List[Dict[str, Any]] = []

        self.logger.info(
            "MaterializationOrchestrator initialized — session: %s",
            session_id,
        )

    def _cost_phase(self, phase_key: str) -> str:
        """Return the ledger phase for a step's cost records.

        An experiment run (``self.experiment_id`` set) records its cost under the constant
        ``materialization`` so ``by_phase_usd`` stays a per-phase view; the DSPy and test steps
        (``experiment_id`` is None) keep their own ``phase_key`` (``dspy_trigger_N`` /
        ``test_evaluation``).
        """
        return MATERIALIZATION_PHASE if self.experiment_id is not None else phase_key

    @contextmanager
    def _stage(
        self,
        stage: str,
        attempted: bool = True,
        concurrency: Optional[Dict[str, int]] = None,
    ) -> Iterator[None]:
        """Record one outcome for a stage attempt; re-raise its exception unchanged.

        Args:
            stage: The stage name (ingest, qa, judge).
            attempted: False when the node makes no attempt (a reused KB, prebuilt answers);
                then nothing is recorded.
            concurrency: The stage's concurrency settings, stored on the outcome.
        """
        start = time.time()
        try:
            yield
        except Exception as exc:
            if attempted:
                self.stage_outcomes.append(
                    StageOutcome(
                        stage=stage,
                        status="failed",
                        error_class=classify_exception(exc).value,
                        error_message=str(exc),
                        duration_seconds=time.time() - start,
                        concurrency=concurrency or {},
                    ).to_dict()
                )
            raise
        if attempted:
            self.stage_outcomes.append(
                StageOutcome(
                    stage=stage,
                    status="applied",
                    duration_seconds=time.time() - start,
                    concurrency=concurrency or {},
                ).to_dict()
            )

    def _dspy_eval_limits(self) -> Dict[str, int]:
        """Resolve the DSPy eval thread and error limits (config first, env override)."""
        eval_cfg = self.config.get_dspy_config().get("eval", {})

        def _knob(env: str, key: str, default: int) -> int:
            raw = os.environ.get(env)
            return int(raw) if raw is not None else int(eval_cfg.get(key, default))

        return {
            "dspy_threads": _knob("DS_DSPY_EVAL_NUM_THREADS", "num_threads", 8),
            "dspy_max_errors": _knob("DS_DSPY_EVAL_MAX_ERRORS", "max_errors", 10),
        }

    def run(
        self,
        experiment_config: ExperimentConfig,
        split_results: Dict[str, Any],
        phase_key: str,
        run_dspy: bool = False,
        skip_ingestion: bool = False,
        kb_id: Optional[str] = None,
        prebuilt_answers: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """
        Execute the full Phase 2 materialization workflow.

        Calls four node methods sequentially. Takes the parsed model rather than a dict so
        validation happens once, at the caller, instead of separately inside each node.

        Args:
            experiment_config: RAG hyperparameters for this experiment
            split_results: Dict with train_qa_path, val_qa_path, test_qa_path S3 URIs
            phase_key: The step name for trace organization (e.g. "exp-001" for an
                experiment, "dspy_trigger_1" / "test_evaluation" for the post-sweep steps)
            run_dspy: Whether to run DSPy prompt optimization in this iteration
            skip_ingestion: When True, skip KB creation and reuse existing kb_id
            kb_id: Pre-existing KB ID to reuse (required when skip_ingestion=True)
            prebuilt_answers: Optional ``{"training_answers", "validation_answers"}`` to inject in
                place of running the Node-2 pre-COPRO QA. When set, the retrigger builds
                its trainset from these loaded answers instead of re-retrieving. The post-COPRO
                re-evaluation (Node 3) still retrieves live and is unaffected.

        Returns:
            Dict with evaluation_scores, kb_id, optimized_prompt, experiment_config.

        Raises:
            Exception: If any node fails
        """
        self.logger.info(
            "Starting Phase 2: Materialization — phase_key: %s, run_dspy: %s",
            phase_key,
            run_dspy,
        )
        run_start = time.time()
        node_durations: Dict[str, float] = {}
        node_start = self._start_node("kb_creation")

        # Node 1: Ingest KB. A reused knowledge base makes no attempt, so it records nothing.
        with self._stage("ingest", attempted=not (skip_ingestion and kb_id)):
            kb_result = self._ingest_kb_node(
                experiment_config=experiment_config,
                split_results=split_results,
                phase_key=phase_key,
                skip_ingestion=skip_ingestion,
                kb_id=kb_id,
            )
        if not skip_ingestion:  # a reused knowledge base is not a node that ran
            node_durations["kb_creation"] = round(time.time() - node_start, 1)

        # Node 2: Execute Experiment — or inject prebuilt answers to skip the pre-COPRO QA.
        node2_resilience: Dict[str, Any] = {}
        if prebuilt_answers is not None:
            training_answers = prebuilt_answers.get("training_answers", [])
            validation_answers = prebuilt_answers.get("validation_answers", [])
            self.logger.info(
                "Reusing %d saved training / %d validation answers — skipping the pre-COPRO Q&A re-run",
                len(training_answers),
                len(validation_answers),
            )
        else:
            node_start = self._start_node("qa_execution")
            with self._stage("qa", concurrency={"qa_threads": _qa_parallel_workers()}):
                experiment_result = self._execute_experiment_node(
                    experiment_config=experiment_config,
                    split_results=split_results,
                    phase_key=phase_key,
                    kb_result=kb_result,
                )
            training_answers = experiment_result["training_answers"]
            validation_answers = experiment_result["validation_answers"]
            node2_resilience = experiment_result.get("retrieval_resilience", {})
            node_durations["qa_execution"] = round(time.time() - node_start, 1)

        # Node 3: DSPy Optimization (conditional)
        dspy_result = {}
        if run_dspy:
            node_start = self._start_node("dspy")
            dspy_result = self._dspy_optimization_node(
                experiment_config=experiment_config,
                phase_key=phase_key,
                run_dspy=run_dspy,
                kb_result=kb_result,
                training_answers=training_answers,
                validation_answers=validation_answers,
            )
            # If DSPy produced updated answers, use them for evaluation
            if dspy_result.get("training_answers"):
                training_answers = dspy_result["training_answers"]
            if dspy_result.get("validation_answers"):
                validation_answers = dspy_result["validation_answers"]
            if dspy_result.get("experiment_config"):
                experiment_config = dspy_result["experiment_config"]
            node_durations["dspy"] = round(time.time() - node_start, 1)

        # Node 4: Compute Evaluation. A failed DSPy stage leaves a prompt _retrigger_dspy
        # discards, so the batch judge is skipped and the evaluation node does not run.
        dspy_status = (dspy_result.get("stage_outcome") or {}).get("status")
        if run_dspy and dspy_status == "failed":
            evaluation_result: Dict[str, Any] = {"evaluation_scores": None}
        else:
            node_start = self._start_node("evaluation")
            with self._stage("judge"):
                evaluation_result = self._compute_evaluation_node(
                    experiment_config=experiment_config,
                    phase_key=phase_key,
                    training_answers=training_answers,
                    validation_answers=validation_answers,
                )
            node_durations["evaluation"] = round(time.time() - node_start, 1)

        # Only the nodes that ran are listed: a skipped node is absent, never 0.
        self.observability.record_value(
            self._cost_phase(phase_key),
            "materialization",
            "ExperimentDurationSeconds",
            round(time.time() - run_start, 1),
            "Seconds",
            experiment_id=self.experiment_id,
            node_durations=node_durations,
        )

        self.logger.info("Phase 2 completed — phase_key: %s", phase_key)

        # Thread the retrieval-resilience summary out through run()'s return dict
        # (what run_single_experiment.py prints, and what _retrigger_dspy reads). Node-2 and
        # Node-3 entries are already split-namespaced, so combine without re-prefixing.
        retrieval_resilience = merge_retrieval_resilience(
            [
                (None, node2_resilience),
                (None, dspy_result.get("retrieval_resilience", {})),
            ]
        )

        return {
            "evaluation_scores": evaluation_result.get("evaluation_scores"),
            "kb_id": (kb_result or {}).get("kb_id"),
            "kb_reused": (kb_result or {}).get("reused", False),
            "optimized_prompt": dspy_result.get("optimized_prompt"),
            "retrieval_resilience": retrieval_resilience,
            # Dumped back out: callers persist this into pipeline_state.json and the
            # experiment history, both of which are JSON.
            "experiment_config": experiment_config.model_dump(),
            # The DSPy attempt's outcome (if any) and every stage's outcome, for the breaker.
            "stage_outcome": dspy_result.get("stage_outcome"),
            "stage_outcomes": self.stage_outcomes,
        }

    def _start_node(self, name: str) -> float:
        """Mark a node as started and return its start time.

        A subprocess shard writer (it has an experiment_id) also names the node on its
        shard and saves it, so /status can show live progress during the hours the
        inline materialization runs with nothing else to show.
        """
        if self.experiment_id is not None:
            self.observability.set_current_node(name)
            self.observability.checkpoint()
        return time.time()

    # ── Node Handlers ───────────────────────────────────────────────

    def _ingest_kb_node(
        self,
        experiment_config: ExperimentConfig,
        split_results: Dict[str, Any],
        phase_key: str,
        skip_ingestion: bool = False,
        kb_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Node: Ingest KB — create or reuse a Bedrock Knowledge Base.

        Creates a BedrockKBIngestionWorkflow instance and calls
        run_full_ingestion() with ingestion params extracted from
        ExperimentConfig. Fails fast if ingestion fails or retrieval
        validation returns 0 results.

        Args:
            experiment_config: RAG hyperparameters for this experiment
            split_results: Split results dict
            phase_key: Phase key for trace organization
            skip_ingestion: When True, skip KB creation and reuse existing kb_id
            kb_id: Pre-existing KB ID to reuse

        Returns:
            kb_result dict

        Raises:
            IngestionError: If KB ingestion fails
            ValidationError: If retrieval validation returns 0 results
        """
        self.logger.info(
            "Ingest KB node started — phase_key: %s, skip_ingestion: %s, kb_id: %s",
            phase_key,
            skip_ingestion,
            kb_id,
        )

        # Short-circuit: reuse existing KB when skip_ingestion is set
        if skip_ingestion and kb_id:
            self.logger.info("Skipping ingestion — reusing KB: %s", kb_id)
            kb_result = {
                "kb_id": kb_id,
                "reused": True,
                "success": True,
                "retrieval_validated": True,
            }
            if self.ctx:
                self.ctx.append_log(
                    phase_key,
                    "ingest_kb",
                    json.dumps({"status": "skipped", "kb_id": kb_id, "reused": True}),
                )
            return kb_result

        ingestion_config = experiment_config.to_ingestion_config()

        self.logger.debug("Ingestion config: %s", json.dumps(ingestion_config))

        # Create workflow instance and run full ingestion
        workflow = BedrockKBIngestionWorkflow(
            config=self.config,
            session_id=self.session_id,
        )

        kb_result = workflow.run_full_ingestion(config=ingestion_config)

        # Fail fast if ingestion failed
        if not kb_result.get("success"):
            raise IngestionError(
                "KB ingestion failed for phase %s: %s" % (phase_key, kb_result)
            )

        # Fail fast if retrieval validation returned 0 results
        if not kb_result.get("retrieval_validated", False):
            raise ValidationError(
                "Retrieval validation returned 0 results for KB %s"
                % kb_result.get("kb_id")
            )

        self.logger.info(
            "Ingest KB node completed — kb_id: %s, reused: %s",
            kb_result.get("kb_id"),
            kb_result.get("reused"),
        )

        # Record embedding volume (exact document count, NO token/cost) for a fresh
        # ingestion. A reuse re-embeds nothing, so it books nothing;
        # counts sum across the distinct KB configs the sweep embeds.
        if not kb_result.get("reused"):
            from shared.observability import MetricRecord

            self.observability.record(
                MetricRecord(
                    phase=self._cost_phase(phase_key),
                    role="embeddings",
                    model_id=self.config.get_bedrock_kb_config().get(
                        "default_embedding_model"
                    ),
                    exactness="exact",
                    experiment_id=self.experiment_id,
                    properties={
                        "documents_embedded": kb_result.get("documents_indexed", 0),
                        "reused": False,
                    },
                )
            )

        # Append audit log entry
        if self.ctx:
            self.ctx.append_log(
                phase_key,
                "ingest_kb",
                json.dumps(
                    {
                        "status": "success",
                        "kb_id": kb_result.get("kb_id"),
                        "data_source_id": kb_result.get("data_source_id"),
                        "reused": kb_result.get("reused", False),
                        "documents_processed": kb_result.get("documents_processed", 0),
                        "ingestion_duration_seconds": kb_result.get(
                            "ingestion_duration_seconds", 0
                        ),
                        "retrieval_validated": kb_result.get(
                            "retrieval_validated", False
                        ),
                    },
                    default=str,
                ),
            )

        return kb_result

    def _run_qa_against_kb(
        self,
        questions: List[Dict[str, Any]],
        kb_id: str,
        experiment_config: ExperimentConfig,
        *,
        phase: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run a list of Q&A pairs through the RAG chain and return answers.

        Uses ThreadPoolExecutor for parallel execution. All workers share one
        KnowledgeBaseRag: invoke accumulates no state, so there is nothing to
        contaminate and no lock to hold. The per-worker chain list this replaces
        existed only to contain an accumulator that no longer exists.

        Args:
            questions: List of dicts with 'question' and 'ground_truth_answer' keys
            kb_id: Bedrock Knowledge Base ID from Step 4A
            experiment_config: Parsed ExperimentConfig with RAG hyperparameters
            phase: Phase the answer-generation cost is recorded under, matching the
                judge records for the same answers (e.g. "exp-001").

        Returns:
            A ``(answers, retrieval_resilience)`` tuple. ``answers`` is a list of dicts with
            question, generated_answer, retrieved_contexts, ground_truth_answer per Q&A pair
            (order preserved). ``retrieval_resilience`` is the per-call fallback/skip summary
            ``{"reductions", "skips", "reduction_count", "skip_count"}``, empty when
            nothing fired.

        Raises:
            Exception: If RAG chain invocation fails after retries
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        max_workers = _qa_parallel_workers()

        # 1. Build the one chain every worker shares. KB, retrieval settings, and prompt are
        # constructor arguments, so no env var is written and no lock is needed. One resolve call
        # supplies the model id and every inference parameter; ModelConfig owns the defaults, so
        # neither this caller nor the chain restates them.
        model = ModelConfig.from_llm_entry(
            self.config.get_llm_entry_for_model(experiment_config.generator_model)
        )

        # An empty persona on the experiment falls back to config.json's rag block.
        persona = experiment_config.persona or self.config.get_rag_config()["persona"]

        rag_chain = KnowledgeBaseRag(
            kb_id=kb_id,
            model=model,
            retriever_k=experiment_config.retriever_k,
            search_type=experiment_config.search_type,
            system_prompt=experiment_config.prompt_template,
            persona=persona,
        )

        # Adaptive-fallback trace: each reduced-breadth question, appended under the GIL
        # (list.append is atomic), so the count is visible without a lock.
        fallback_events: List[Any] = []
        # Questions skipped because they still overflowed 1 MB at the floor: recorded
        # (index + reason) rather than failing the experiment; same GIL-atomic append.
        skipped_questions: List[Dict[str, Any]] = []

        def _invoke_with_fallback(idx: int, question: str) -> Dict[str, Any]:
            """Invoke one question, shrinking numberOfResults on a 1 MB overflow.

            Retries the same question at a lower ``number_of_results`` (fixed step toward the
            floor) until the response fits, then answers with the largest set that fits. Only the
            overflowing question is reduced. When it still overflows at ``FALLBACK_FLOOR``
            this raises ``SizeLimitError``; the caller (``_process_single_question``) catches it,
            records the skip, and continues — one unanswerable question never fails the run.

            Args:
                idx: Question index for logging.
                question: The question text.

            Returns:
                The RAG chain result dict for the largest breadth that fit.

            Raises:
                SizeLimitError: When retrieval still overflows at ``FALLBACK_FLOOR`` (caught by the
                    caller as a per-question skip).
            """
            n = experiment_config.retriever_k
            while True:
                try:
                    return self.__invoke_with_retry(
                        rag_chain=rag_chain,
                        question=question,
                        index=idx,
                        number_of_results=n,
                    )
                except SizeLimitError:
                    if n <= FALLBACK_FLOOR:
                        raise
                    prev, n = n, max(FALLBACK_FLOOR, n - FALLBACK_STEP)
                    fallback_events.append((idx, prev, n))
                    self.logger.warning(
                        "Q%d retrieval exceeded 1 MB at numberOfResults=%d; retrying at %d",
                        idx,
                        prev,
                        n,
                    )

        # 2. Define per-question worker function
        def _process_single_question(
            idx: int, qa_pair: Dict[str, Any]
        ) -> Dict[str, Any]:
            """Process one question using the shared RAG chain.

            A question that still overflows the 1 MB cap at the fallback floor is skipped and
            recorded: it returns a skip sentinel instead of raising, so one unanswerable
            question never fails the experiment or zeroes its composite.
            """
            question = qa_pair["question"]
            ground_truth = qa_pair.get("ground_truth_answer") or qa_pair.get(
                "answer", ""
            )

            # invoke is the slow network call; the fallback shrinks breadth on a 1 MB overflow
            try:
                result = _invoke_with_fallback(idx, question)
            except SizeLimitError as exc:
                skipped_questions.append({"index": idx, "reason": str(exc)})
                self.logger.warning(
                    "Q%d skipped — 1 MB overflow at floor %d: %s",
                    idx,
                    FALLBACK_FLOOR,
                    exc,
                )
                return {"_idx": idx, "_skipped": True}

            # source_documents is this question's own retrieval, returned whole. The old slice
            # here took the tail of a per-chain accumulator and spliced in other questions' passages.
            return {
                "_idx": idx,
                "question": question,
                "generated_answer": result["result"],
                "retrieved_contexts": result["source_documents"],
                "ground_truth_answer": ground_truth,
                "usage": result.get("usage", {}),
            }

        # 3. Warm up connection pool with a single query before parallel execution.
        # Prevents SSL handshake deadlock when 20 threads simultaneously open connections.
        warmup_usage: Dict[str, Any] = {}
        if questions:
            try:
                warmup_result = _invoke_with_fallback(-1, questions[0]["question"])
                warmup_usage = warmup_result.get("usage", {}) or {}  # counted too
                self.logger.debug("Connection warmup complete")
            except SizeLimitError:
                self.logger.warning(
                    "Warmup question overflowed 1 MB at the floor; continuing"
                )

        # 4. Execute in parallel with progress logging
        self.logger.info(
            "Running %d questions through RAG chain — workers: %d",
            len(questions),
            max_workers,
        )

        results: List[Dict[str, Any]] = [None] * len(questions)  # type: ignore[list-item]
        completed = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(_process_single_question, idx, qa_pair): idx
                for idx, qa_pair in enumerate(questions)
            }
            try:
                for future in as_completed(futures):
                    answer = future.result()
                    results[answer["_idx"]] = answer
                    completed += 1
                    if completed % 50 == 0 or completed == len(questions):
                        self.logger.info(
                            "Q&A progress: %d/%d (%.0f%%)",
                            completed,
                            len(questions),
                            100 * completed / len(questions),
                        )
            except Exception:
                # This experiment fails and discards every answer, so start no more
                # questions. Per-question SizeLimitError is handled inside the worker
                # and never reaches here.
                executor.shutdown(wait=False, cancel_futures=True)
                raise

        if fallback_events:
            self.logger.info(
                "Adaptive_Fallback fired on %d question(s) (1 MB overflow, reduced breadth)",
                len(fallback_events),
            )

        # Drop skipped questions (1 MB overflow at the floor); the composite scores the rest.
        answered = [r for r in results if r is not None and not r.get("_skipped")]
        if skipped_questions:
            self.logger.warning(
                "Skipped %d question(s) that overflowed 1 MB at the floor: indices %s",
                len(skipped_questions),
                [s["index"] for s in skipped_questions],
            )
            if self.ctx:
                self.ctx.append_log(
                    "materialization",
                    "questions_skipped",
                    json.dumps(
                        {"count": len(skipped_questions), "skipped": skipped_questions}
                    ),
                )

        # If EVERY question overflowed at the floor there is nothing to score. A composite of 0.0
        # would read as a real score, so fail the phase distinctly. (Skipping handles ONE
        # unanswerable question; this guards the all-skipped case.) The guarded tail catches it.
        if questions and not answered:
            raise RuntimeError(
                f"All {len(questions)} questions overflowed 1 MB at the retrieval floor "
                f"({FALLBACK_FLOOR}); no answers to score."
            )

        # Record RAG generation token usage for this experiment.
        # Converse usage is per-call and additive, so a plain sum over the answered
        # questions is exact; recorded once under the rag_generation role. Popping
        # "usage" also keeps it out of the answer dicts consumed downstream.
        rag_usage: Dict[str, int] = {}
        for k, v in warmup_usage.items():  # the warmup call spent tokens too
            if isinstance(v, int):
                rag_usage[k] = rag_usage.get(k, 0) + v
        unmeasured = 0
        for r in answered:
            usage = r.pop("usage", None) or {}
            if not usage:
                unmeasured += 1
            for k, v in usage.items():
                if isinstance(v, int):
                    rag_usage[k] = rag_usage.get(k, 0) + v
        if rag_usage:
            self.observability.record_converse_usage(
                phase=phase,
                role="rag_generation",
                model_id=rag_chain.model_id,
                usage=rag_usage,
                experiment_id=self.experiment_id,
            )
        if unmeasured:
            # Some answers came back without token counts. Note it as a gap instead
            # of adding an empty cost record, and so the total above is known to be
            # short by these answers.
            self.observability.record_degradation(
                phase,
                "rag_generation",
                "usage_missing",
                count=unmeasured,
                step="rag_generation",
                details={"answered": len(answered)},
            )

        # 5. Strip internal _idx key before returning
        for r in answered:
            r.pop("_idx", None)

        retrieval_resilience = _summarize_retrieval_resilience(
            fallback_events, skipped_questions
        )
        return answered, retrieval_resilience

    def __invoke_with_retry(
        self,
        rag_chain: KnowledgeBaseRag,
        question: str,
        index: int,
        number_of_results: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Invoke the RAG chain, retrying only transient throttling errors.

        Deterministic errors — including the 1 MB ``SizeLimitError`` — raise on the first
        occurrence so the caller's Adaptive_Fallback fires without wasted backoff. Transient
        errors (throttling and transport/5xx blips, ``_is_transient``) are retried with
        exponential backoff so a single network hiccup does not abort the parallel QA pass.

        Args:
            rag_chain: Configured RAG chain instance.
            question: Plain string question to invoke.
            index: Question index for logging.
            number_of_results: Per-call retrieval breadth override, forwarded to the chain;
                defaults to the chain's ``retriever_k``.

        Returns:
            RAG chain result dict with 'result' and 'source_documents'.

        Raises:
            Exception: The original error — at once when it is not transient, or after the
                retries are exhausted — so a 5xx keeps its code for the classifier.
        """
        for attempt in range(MAX_RETRIES + 1):
            try:
                return rag_chain.invoke(question, number_of_results=number_of_results)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                if not _is_transient(exc):
                    raise
                if attempt < MAX_RETRIES:
                    delay = BASE_BACKOFF_SECONDS * (2**attempt)
                    self.logger.warning(
                        "RAG invoke transient error for Q%d (attempt %d/%d), retrying in %.1fs: %s",
                        index,
                        attempt + 1,
                        MAX_RETRIES + 1,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                self.logger.warning(
                    "RAG invoke failed for Q%d after %d attempts: %s",
                    index,
                    MAX_RETRIES + 1,
                    exc,
                )
                raise  # the original exception, so a 5xx keeps its code
        # Unreachable but satisfies type checker
        raise RuntimeError("Unexpected exit from retry loop")  # pragma: no cover

    def _execute_experiment_node(
        self,
        experiment_config: ExperimentConfig,
        split_results: Dict[str, Any],
        phase_key: str,
        kb_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Node: Execute experiment — run RAG chain against training and validation sets.

        Loads training and validation Q&A from S3, runs each set through
        a KnowledgeBaseRag built for this experiment, persists answers to S3
        for crash recovery, and returns results.

        Args:
            experiment_config: RAG hyperparameters for this experiment
            split_results: Split results dict with S3 URIs
            phase_key: Phase key for trace organization
            kb_result: KB result dict from ingest node

        Returns:
            Dict with training_answers and validation_answers

        Raises:
            ValueError: If Q&A files cannot be loaded or RAG chain fails
        """
        kb_id = kb_result["kb_id"]

        self.logger.info(
            "Execute experiment node started — phase_key: %s, generator: %s, kb_id: %s",
            phase_key,
            experiment_config.generator_model,
            kb_id,
        )

        # Load Q&A questions from S3
        training_questions = self.__load_qa_from_s3(
            s3_uri=split_results["train_qa_path"]
        )
        validation_questions = self.__load_qa_from_s3(
            s3_uri=split_results["val_qa_path"]
        )

        self.logger.info(
            "Loaded Q&A — training: %d, validation: %d",
            len(training_questions),
            len(validation_questions),
        )

        # Run training and validation sets sequentially.
        # Parallel execution caused IMDS credential failures on AgentCore
        # (40 concurrent threads overwhelm credential refresh). Sequential
        # keeps load at 20 concurrent threads max.
        start_time = time.time()

        training_answers, training_resilience = self._run_qa_against_kb(
            questions=training_questions,
            kb_id=kb_id,
            experiment_config=experiment_config,
            phase=self._cost_phase(phase_key),
        )
        validation_answers, validation_resilience = self._run_qa_against_kb(
            questions=validation_questions,
            kb_id=kb_id,
            experiment_config=experiment_config,
            phase=self._cost_phase(phase_key),
        )
        retrieval_resilience = merge_retrieval_resilience(
            [("train", training_resilience), ("val", validation_resilience)]
        )

        total_duration = time.time() - start_time

        self.logger.info(
            "Experiment execution completed — training: %d answers, validation: %d answers, total: %.1fs",
            len(training_answers),
            len(validation_answers),
            total_duration,
        )

        # Persist answers to S3 for crash recovery, under the step's Experiment_Folder.
        self.__persist_answers_to_s3(
            session_id=self.session_id,
            name=phase_key,
            training_answers=training_answers,
            validation_answers=validation_answers,
        )

        # Append audit log entry
        if self.ctx:
            self.ctx.append_log(
                phase_key,
                "execute_experiment",
                json.dumps(
                    {
                        "status": "success",
                        "generator_model": experiment_config.generator_model,
                        "kb_id": kb_id,
                        "training_questions": len(training_questions),
                        "validation_questions": len(validation_questions),
                        "total_duration_seconds": round(total_duration, 1),
                        "parallel": True,
                    },
                    default=str,
                ),
            )

        return {
            "training_answers": training_answers,
            "validation_answers": validation_answers,
            "retrieval_resilience": retrieval_resilience,
        }

    def __load_qa_from_s3(self, s3_uri: str) -> List[Dict[str, Any]]:
        """Load Q&A pairs from a JSONL file on S3.

        Args:
            s3_uri: S3 URI (s3://amzn-s3-demo-bucket/key) pointing to a JSONL file

        Returns:
            List of Q&A dicts with 'question' and 'ground_truth_answer'

        Raises:
            ValueError: If S3 URI is invalid or file cannot be loaded
        """
        # Parse S3 URI
        if not s3_uri.startswith("s3://"):
            raise ValueError("Invalid S3 URI: %s" % s3_uri)

        parts = s3_uri.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""

        session = _session_helper.get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        response = s3_client.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")

        questions: List[Dict[str, Any]] = []
        for line in content.strip().split("\n"):
            if line.strip():
                questions.append(json.loads(line))

        return questions

    def __persist_answers_to_s3(
        self,
        session_id: str,
        name: str,
        training_answers: List[Dict[str, Any]],
        validation_answers: List[Dict[str, Any]],
    ) -> None:
        """Persist training and validation answers to S3 for crash recovery.

        Writes to sessions/{session_id}/experiments/{name}/.

        Args:
            session_id: Session identifier
            name: The step's Experiment_Id (exp-NNN) or step key (e.g. dspy_trigger_1)
            training_answers: Training set Q&A results
            validation_answers: Validation set Q&A results
        """
        s3_bucket = os.environ.get("DS_S3_BUCKET", "")
        if not s3_bucket:
            self.logger.warning("DS_S3_BUCKET not set — skipping answer persistence")
            return

        session = _session_helper.get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        base_prefix = experiment_folder(session_id, name)

        for filename, answers in [
            (TRAINING_ANSWERS_FILE, training_answers),
            (VALIDATION_ANSWERS_FILE, validation_answers),
        ]:
            s3_key = f"{base_prefix}/{filename}"
            s3_client.put_object(
                Bucket=s3_bucket,
                Key=s3_key,
                Body=json.dumps(answers, indent=2, default=str),
                ContentType="application/json",
            )
            self.logger.debug(
                "Persisted %s to s3://%s/%s",
                filename,
                s3_bucket,
                s3_key,
            )

    def __persist_per_question_scores_to_s3(
        self,
        session_id: str,
        name: str,
        training_per_question: Dict[str, Any],
        validation_per_question: Dict[str, Any],
    ) -> None:
        """Persist per-question recall/judge scores to the experiment's sibling artifact.

        Writes ``{training,validation}_per_question`` to
        ``sessions/{session_id}/experiments/{name}/per_question_scores.json``, preserving
        list order so the recall_scores align to the QA question order that
        ``_build_scored_qa_list`` zips against. Mirrors ``__persist_answers_to_s3``.

        Args:
            session_id: Session identifier.
            name: The step's Experiment_Id (exp-NNN) or step key (e.g. dspy_trigger_1).
            training_per_question: The ``{recall_scores, judge_scores}`` block for the train split.
            validation_per_question: The ``{recall_scores, judge_scores}`` block for the val split.
        """
        s3_bucket = os.environ.get("DS_S3_BUCKET", "")
        if not s3_bucket:
            self.logger.warning("DS_S3_BUCKET not set — skipping per-question score persistence")
            return

        session = _session_helper.get_boto3_session()
        client_config = get_boto3_client_config()
        s3_client = session.client("s3", config=client_config)

        base_prefix = experiment_folder(session_id, name)
        s3_key = f"{base_prefix}/{PER_QUESTION_SCORES_FILE}"
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=json.dumps(
                {
                    "training_per_question": training_per_question,
                    "validation_per_question": validation_per_question,
                },
                indent=2,
                default=str,
            ),
            ContentType="application/json",
        )
        self.logger.debug(
            "Persisted %s to s3://%s/%s", PER_QUESTION_SCORES_FILE, s3_bucket, s3_key
        )

    def __persist_dspy_candidates_to_s3(
        self, phase_key: str, candidates: List[Dict[str, Any]]
    ) -> Optional[str]:
        """Persist every COPRO candidate instruction + score to S3 for inspection.

        Writes the full candidate list to
        ``sessions/{session_id}/experiments/{phase_key}_dspy_candidates.json`` so the intermediary
        prompts are recoverable, while the pipeline_state log keeps only a score-only summary.

        Args:
            phase_key: The DSPy phase key (e.g. ``dspy_trigger_1``), used in the S3 key.
            candidates: The ``{instruction, score, depth}`` records from ``_extract_copro_scores``.

        Returns:
            The S3 key written, or None when the bucket is unset or there are no candidates.
        """
        s3_bucket = os.environ.get("DS_S3_BUCKET", "")
        if not s3_bucket or not candidates:
            return None

        session = _session_helper.get_boto3_session()
        s3_client = session.client("s3", config=get_boto3_client_config())
        s3_key = (
            f"sessions/{self.session_id}/experiments/{phase_key}_dspy_candidates.json"
        )
        s3_client.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=json.dumps(candidates, indent=2, default=str),
            ContentType="application/json",
        )
        self.logger.info(
            "Persisted %d COPRO candidates to s3://%s/%s",
            len(candidates),
            s3_bucket,
            s3_key,
        )
        return s3_key

    def _dspy_optimization_node(
        self,
        experiment_config: ExperimentConfig,
        phase_key: str,
        run_dspy: bool,
        kb_result: Dict[str, Any],
        training_answers: List[Dict[str, Any]],
        validation_answers: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Node: DSPy prompt optimization on training set.

        When run_dspy is False, passes through unchanged. When True,
        configures DSPy with Bedrock, builds a trainset from training
        answers, runs COPRO to find an optimized prompt instruction, then
        re-runs both training and validation experiments with it when the
        prompt changed.

        DSPy uses pre-retrieved contexts from Step 4B as fixed inputs —
        it optimizes only the generation prompt, not retrieval.

        Args:
            experiment_config: RAG hyperparameters for this experiment
            phase_key: Phase key for trace organization
            run_dspy: Whether to run DSPy optimization
            kb_result: KB result dict from ingest node
            training_answers: Training answers from execute_experiment
            validation_answers: Validation answers from execute_experiment

        Returns:
            Dict with optimized_prompt, updated training/validation answers,
            and an updated ExperimentConfig (or empty dict if no improvement)
        """
        # Pass-through when DSPy is disabled for this iteration
        if not run_dspy:
            self.logger.info(
                "DSPy optimization skipped — run_dspy=False, phase_key: %s",
                phase_key,
            )
            if self.ctx:
                self.ctx.append_log(
                    phase_key,
                    "dspy_optimization",
                    json.dumps({"status": "skipped", "reason": "run_dspy=False"}),
                )
            return {}

        kb_id = kb_result["kb_id"]

        self.logger.info(
            "DSPy optimization node started — phase_key: %s, training_answers: %d",
            phase_key,
            len(training_answers),
        )

        # Throttling is a distinct, retryable outcome: retry rate-limit failures with
        # exponential backoff; a non-throttling failure keeps the original prompt under a
        # distinct status. Both leave the in-force prompt unchanged (return {}).
        concurrency = self._dspy_eval_limits()
        dspy_start = time.time()
        dspy_res = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                dspy_res = self.__run_dspy_optimization(
                    experiment_config=experiment_config,
                    training_answers=training_answers,
                    phase_key=phase_key,
                )
                break
            except Exception as exc:  # pylint: disable=broad-exception-caught
                if _is_throttling(exc) and attempt < MAX_RETRIES:
                    delay = BASE_BACKOFF_SECONDS * (2**attempt)
                    self.logger.warning(
                        "DSPy throttled (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        MAX_RETRIES + 1,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                # Retries exhausted or a non-throttle error: the stage failed.
                outcome = StageOutcome(
                    stage="dspy",
                    status="failed",
                    error_class=classify_exception(exc).value,
                    error_message=str(exc),
                    attempts=attempt + 1,
                    duration_seconds=time.time() - dspy_start,
                    concurrency=concurrency,
                )
                self.logger.warning(
                    "DSPy optimization failed — keeping original prompt: %s", exc
                )
                if self.ctx:
                    self.ctx.append_log(
                        phase_key, "dspy_optimization", json.dumps(outcome.to_dict())
                    )
                return {"stage_outcome": outcome.to_dict()}

        optimized_prompt = dspy_res.get("optimized_prompt")

        # Save every candidate prompt + score to S3; log only a score summary + the S3 path.
        # Runs on both the adopted and no-improvement paths so every run is inspectable.
        candidates = dspy_res.get("candidates") or []
        candidates_s3_key = self.__persist_dspy_candidates_to_s3(phase_key, candidates)
        candidates_summary = [
            {"depth": c.get("depth"), "score": c.get("score")} for c in candidates
        ]

        # No swap unless COPRO actually changed the prompt. Compare against the
        # persona-substituted seed COPRO optimized (dspy_res["seed"]), NOT the raw
        # prompt_template, which still holds the {persona} token and would miss a no-op.
        if not optimized_prompt or optimized_prompt == dspy_res["seed"]:
            self.logger.warning(
                "DSPy produced no improvement — keeping original prompt"
            )
            if self.ctx:
                self.ctx.append_log(
                    phase_key,
                    "dspy_optimization",
                    json.dumps(
                        {
                            "status": "no_improvement",
                            "candidates_summary": candidates_summary,
                            "dspy_candidates_s3": candidates_s3_key,
                        }
                    ),
                )
            return {
                "stage_outcome": StageOutcome(
                    stage="dspy",
                    status="no_change",
                    duration_seconds=time.time() - dspy_start,
                    concurrency=concurrency,
                ).to_dict()
            }

        self.logger.info(
            "DSPy optimization produced new prompt — re-running experiments with optimized prompt"
        )

        # Update experiment config with optimized prompt
        updated_config = experiment_config.model_copy(
            update={"prompt_template": optimized_prompt}
        )

        # Re-run training set with optimized prompt
        start_time = time.time()
        updated_training, updated_training_resilience = self._run_qa_against_kb(
            questions=self.__extract_questions(training_answers),
            kb_id=kb_id,
            experiment_config=updated_config,
            phase=phase_key,
        )
        training_duration = time.time() - start_time

        # Re-run validation set with optimized prompt
        start_time = time.time()
        updated_validation, updated_validation_resilience = self._run_qa_against_kb(
            questions=self.__extract_questions(validation_answers),
            kb_id=kb_id,
            experiment_config=updated_config,
            phase=phase_key,
        )
        validation_duration = time.time() - start_time

        # The post-COPRO re-eval retrieves live; merge its reductions/skips so the retrigger's
        # fallback events are recorded too (returned to the caller, not dropped).
        retrieval_resilience = merge_retrieval_resilience(
            [
                ("train", updated_training_resilience),
                ("val", updated_validation_resilience),
            ]
        )

        self.logger.info(
            "DSPy re-run completed — training: %d in %.1fs, validation: %d in %.1fs",
            len(updated_training),
            training_duration,
            len(updated_validation),
            validation_duration,
        )

        # Append audit log entry: COPRO optimizer, scores, stats, and rerun durations.
        if self.ctx:
            self.ctx.append_log(
                phase_key,
                "dspy_optimization",
                json.dumps(
                    {
                        "status": "success",
                        "optimizer": "copro",
                        "metric": dspy_res.get("metric"),
                        "prompt_changed": True,
                        "incumbent_score": dspy_res.get("incumbent_score"),
                        "promoted_score": dspy_res.get("promoted_score"),
                        # Full seed + optimized prompt so every COPRO run is inspectable in
                        # pipeline_state.json even when the prompt is not adopted downstream.
                        "seed": dspy_res.get("seed"),
                        "optimized_prompt": optimized_prompt,
                        "persona_seeded": dspy_res.get("persona_seeded"),
                        "eval_temperature": dspy_res.get("eval_temperature"),
                        "candidate_evaluations": dspy_res.get("candidate_evaluations"),
                        "generation_calls_est": dspy_res.get("generation_calls_est"),
                        "stats_by_depth": dspy_res.get("stats_by_depth"),
                        # Score-only summary here; full candidate prompts persisted to S3.
                        "candidates_summary": candidates_summary,
                        "dspy_candidates_s3": candidates_s3_key,
                        "training_rerun_duration_seconds": round(training_duration, 1),
                        "validation_rerun_duration_seconds": round(
                            validation_duration, 1
                        ),
                    },
                    default=str,
                ),
            )

        return {
            "optimized_prompt": optimized_prompt,
            "training_answers": updated_training,
            "validation_answers": updated_validation,
            "retrieval_resilience": retrieval_resilience,
            # The model, not a dump: run() hands this straight to the evaluation node and
            # dumps it once at the end.
            "experiment_config": updated_config,
            "stage_outcome": StageOutcome(
                stage="dspy",
                status="applied",
                duration_seconds=time.time() - dspy_start,
                concurrency=concurrency,
            ).to_dict(),
        }

    def _drain_dspy_usage(self, model_id: str, phase: str) -> None:
        """Sum DSPy LM token usage from GLOBAL_HISTORY, record it, and clear it.

        GLOBAL_HISTORY is the only surface written by every LM call on every COPRO
        eval thread, so it is the complete usage record; lm.history is per-worker and
        partial. It is drained-then-cleared after each compile so a later compile in
        the same run cannot re-count these calls. At MAX_HISTORY_SIZE the history has
        dropped entries, so the count is flagged a lower bound rather than exact.
        """
        try:
            from dspy.clients.base_lm import GLOBAL_HISTORY, MAX_HISTORY_SIZE
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Private dspy internal: if a version bump moves it, optimizer token
            # accounting silently drops to zero — log so the gap is diagnosable.
            self.logger.warning(
                "dspy GLOBAL_HISTORY unavailable — optimizer token accounting "
                "disabled: %s",
                exc,
            )
            return
        if not GLOBAL_HISTORY:
            return

        from shared.observability import MetricRecord, Usage

        def _field(usage: Any, key: str) -> int:
            """Read a usage field whether it is a dict or a litellm Usage object."""
            value = (
                usage.get(key) if isinstance(usage, dict) else getattr(usage, key, 0)
            )
            return int(value or 0)

        # Recording token usage is a side-effect that must never fail the optimization
        # run: this method is called inside the compile path whose exceptions are caught
        # upstream and mark the run failed. Swallow-and-log any error so a bad usage
        # entry or a recording glitch degrades to "no drain recorded", not a failed run.
        try:
            input_tokens = 0
            output_tokens = 0
            for entry in GLOBAL_HISTORY:
                usage = entry.get("usage") or {}
                input_tokens += _field(usage, "prompt_tokens")
                output_tokens += _field(usage, "completion_tokens")
            at_cap = len(GLOBAL_HISTORY) >= MAX_HISTORY_SIZE
            GLOBAL_HISTORY.clear()

            self.observability.record(
                MetricRecord(
                    phase=phase,
                    role="dspy_optimizer",
                    model_id=model_id,
                    exactness="lower_bound" if at_cap else "exact",
                    experiment_id=self.experiment_id,
                    usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
                    properties={"history_cap_hit": at_cap},
                )
            )
            # At the cap, older calls were dropped, so the count is a lower bound.
            # This is a condition, not a failure — there is no exception to capture.
            if at_cap:
                self.observability.record_degradation(
                    phase,
                    "dspy_optimizer",
                    "history_cap_hit",
                    step="optimizer_token_accounting",
                    details={
                        "note": "Optimizer token count is a lower bound: DSPy's "
                        "call-history buffer filled up, so some early calls were "
                        "not counted."
                    },
                )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            self.logger.warning("Draining dspy token usage failed (swallowed): %s", exc)

    def __run_dspy_optimization(
        self,
        experiment_config: ExperimentConfig,
        training_answers: List[Dict[str, Any]],
        phase_key: str,
    ) -> Dict[str, Any]:
        """Run COPRO prompt optimization and return the result with audit fields.

        Configures the Bedrock LMs (eval LM at the experiment's temperature, proposer via
        NEmulationLM), seeds the RAGAnswer signature with the persona-substituted prompt,
        runs COPRO, and extracts the optimized instruction plus its scores and stats.

        Args:
            experiment_config: Winning experiment configuration (supplies the seed prompt,
                persona, and answering temperature).
            training_answers: Training-set Q&A results used to build the DSPy trainset.

        Returns:
            Dict with optimized_prompt, seed (the persona-substituted incumbent, for the
            change-gate), incumbent_score, promoted_score, stats_by_depth,
            candidate_evaluations, generation_calls_est, eval_temperature, persona_seeded.

        Raises:
            ValueError: If a resolved knob is out of range (breadth*depth > 19, or
                init_temperature outside (0, 1.0]).
        """
        # 1. Configure DSPy LM. DS_DSPY_MODEL_ID names a model id with no entry, so parameters fall
        # back to ModelConfig's defaults; otherwise the entry supplies them. DS_DSPY_MAX_TOKENS
        # overrides max_tokens either way.
        dspy_model_id_override = os.environ.get("DS_DSPY_MODEL_ID", "")
        if dspy_model_id_override:
            dspy_model = ModelConfig(model_id=dspy_model_id_override)
        else:
            dspy_model_name = os.environ.get("DS_DSPY_MODEL", "claude-sonnet-v4.6")
            dspy_model = ModelConfig.from_llm_entry(
                self.config.get_llm_entry_for_model(dspy_model_name)
            )

        max_tokens_override = os.environ.get("DS_DSPY_MAX_TOKENS", "")
        dspy_max_tokens = (
            int(max_tokens_override) if max_tokens_override else dspy_model.max_tokens
        )
        model_id = dspy_model.model_id
        # Eval (answering) LM uses the winning experiment's temperature so candidates are scored
        # under the sampling conditions production uses, not Claude's default. This is the
        # answering temperature, distinct from COPRO's proposer init_temperature.
        lm = dspy.LM(
            f"bedrock/{model_id}",
            num_retries=5,
            cache=False,
            max_tokens=dspy_max_tokens,
            temperature=experiment_config.temperature,
        )

        self.logger.info(
            "DSPy configured with bedrock/%s (num_retries=5, eval temperature=%s)",
            model_id,
            experiment_config.temperature,
        )

        # 2. Define RAGAnswer signature
        class RAGAnswer(dspy.Signature):  # pylint: disable=too-few-public-methods
            """Answer the question accurately using only the provided context."""

            context: str = dspy.InputField(desc="Pre-retrieved document chunks")
            question: str = dspy.InputField(desc="User question")
            answer: str = dspy.OutputField(desc="Factual answer from context")

        # 3. Create ChainOfThought module
        rag_module = dspy.ChainOfThought(RAGAnswer)

        # 4. Define the DSPy metric COPRO optimizes: composite (default) or recall_over_words, via
        # dspy.metric (env DS_DSPY_METRIC). The composite mirrors the pipeline's adoption score
        # (__compute_composite), so COPRO searches on the same target the orchestrator adopts on.
        # The batch judge is async and unusable inline, so the composite path uses
        # compute_sync_judge_scores (four published-prompt Converse calls each).
        dspy_metric_name = (
            os.environ.get("DS_DSPY_METRIC")
            or self.config.get_dspy_config().get("metric")
            or "composite"
        )
        if dspy_metric_name not in ("recall_over_words", "composite"):
            raise ValueError(
                f"dspy.metric={dspy_metric_name!r} must be 'recall_over_words' or 'composite'"
            )
        judge_client = (
            _session_helper.get_boto3_session().client(
                "bedrock-runtime", config=get_boto3_client_config()
            )
            if dspy_metric_name == "composite"
            else None
        )
        judge_model_id = self.config.bedrock_eval_judge_model
        judge_failures: List[str] = []
        rag_metric = _make_rag_metric(
            dspy_metric_name,
            judge_model_id,
            judge_client,
            observability=self.observability,
            experiment_id=self.experiment_id,
            phase=phase_key,
            judge_failures=judge_failures,
        )

        # 5. Build trainset from training_answers
        trainset = self.__build_dspy_trainset(training_answers=training_answers)

        self.logger.info("DSPy trainset built — %d examples", len(trainset))

        # 6. Resolve DSPy knobs (config first, env override) and validate at stage entry.
        dspy_cfg = self.config.get_dspy_config()
        copro_cfg = dspy_cfg.get("copro", {})

        def _knob(
            env: str, cfg: Dict[str, Any], key: str, default: Any, cast: Any = int
        ) -> Any:
            raw = os.environ.get(env)
            return cast(raw) if raw is not None else cast(cfg.get(key, default))

        # Per-session override (set via /config) wins over config.json/env; None falls back.
        ctx_breadth = getattr(self.ctx, "dspy_copro_breadth", None)
        ctx_depth = getattr(self.ctx, "dspy_copro_depth", None)
        breadth = ctx_breadth if ctx_breadth else _knob("DS_DSPY_COPRO_BREADTH", copro_cfg, "breadth", 6)
        depth = ctx_depth if ctx_depth else _knob("DS_DSPY_COPRO_DEPTH", copro_cfg, "depth", 3)
        _eval_limits = self._dspy_eval_limits()
        eval_threads = _eval_limits["dspy_threads"]
        eval_max_errors = _eval_limits["dspy_max_errors"]
        init_temperature = _knob(
            "DS_DSPY_COPRO_INIT_TEMPERATURE",
            copro_cfg,
            "init_temperature",
            1.0,
            cast=float,
        )
        log_level = os.environ.get("DS_DSPY_LOG_LEVEL") or dspy_cfg.get(
            "log_level", "INFO"
        )

        # Bound: breadth * depth <= 19, the replaced Bootstrap optimizer's evaluation count (1,900
        # generation calls over the 100-example trainset). The composite metric adds 4 judge
        # Converse calls per generation (~7,600 total), still bounded and once-per-run. A runtime
        # raise, not a module-level assert (python -O strips asserts and it would crash importers).
        if breadth * depth > 19:
            raise ValueError(
                f"dspy breadth*depth={breadth * depth} exceeds the 1,900-call bound (<= 19)"
            )
        # Bedrock caps temperature at 1.0; 0 collapses proposer diversity.
        if not 0 < init_temperature <= 1.0:
            raise ValueError(
                f"dspy.copro.init_temperature={init_temperature!r} must be in (0, 1.0] on Bedrock"
            )

        # Route DSPy's own logger into the pipeline handlers so the search progression is visible.
        dspy.enable_logging()
        logging.getLogger("dspy").setLevel(getattr(logging, log_level, logging.INFO))

        # 7. Seed the signature with the in-force answering prompt, persona substituted in before
        # optimization, so COPRO optimizes and owns a persona-bearing prompt. See
        # _resolve_copro_seed for the empty/too-short fallback to DEFAULT_SYSTEM_PROMPT.
        persona = experiment_config.persona or self.config.get_rag_config()["persona"]
        seed = _resolve_copro_seed(experiment_config.prompt_template, persona)
        rag_module.predict.signature = rag_module.predict.signature.with_instructions(
            seed
        )

        # 8. Construct COPRO (the only optimizer) with the Bedrock n-emulation proposer, and
        # compile inside dspy.context so the eval error budget reaches settings.max_errors.
        prompt_model = NEmulationLM(
            f"bedrock/{model_id}",
            num_retries=5,
            cache=False,
            max_tokens=dspy_max_tokens,
        )
        optimizer = dspy.COPRO(
            prompt_model=prompt_model,
            metric=rag_metric,
            breadth=breadth,
            depth=depth,
            init_temperature=init_temperature,
            track_stats=True,
        )
        try:
            with dspy.context(lm=lm, max_errors=eval_max_errors):
                optimized_module = optimizer.compile(
                    rag_module,
                    trainset=trainset,
                    eval_kwargs={
                        "num_threads": eval_threads,
                        "display_progress": True,
                    },
                )
        finally:
            # Record one degradation per judge-failure class, whether compile() returned
            # or raised. DSPy scores a failed-metric example as 0.0 and counts it toward
            # max_errors, so the drop would otherwise be invisible in the report.
            if judge_failures and self.observability is not None:
                for error_class in set(judge_failures):
                    self.observability.record_degradation(
                        phase=phase_key,
                        role="llm_judge_sync",
                        reason=error_class,
                        count=judge_failures.count(error_class),
                        step="copro_metric",
                    )

        # Drain DSPy token usage from GLOBAL_HISTORY and clear it, so a later compile
        # in this run cannot re-count these calls.
        self._drain_dspy_usage(model_id, phase=phase_key)

        # 9. Extract the optimized prompt plus COPRO's own stats/scores (track_stats=True).
        optimized_prompt = optimized_module.predict.signature.instructions
        incumbent_score, promoted_score, stats_by_depth, candidates = (
            _extract_copro_scores(optimized_module, seed)
        )
        candidate_evaluations = getattr(
            optimized_module, "total_calls", breadth * depth
        )

        self.logger.info(
            "DSPy (COPRO) completed — prompt %d chars, %d candidate evals",
            len(optimized_prompt) if optimized_prompt else 0,
            candidate_evaluations,
        )

        return {
            "optimized_prompt": str(optimized_prompt) if optimized_prompt else "",
            "seed": seed,
            "incumbent_score": incumbent_score,
            "promoted_score": promoted_score,
            "stats_by_depth": stats_by_depth,
            "candidates": candidates,
            "candidate_evaluations": candidate_evaluations,
            "generation_calls_est": candidate_evaluations * len(trainset),
            "eval_temperature": experiment_config.temperature,
            "persona_seeded": bool(persona),
            "metric": dspy_metric_name,
        }

    def __build_dspy_trainset(
        self, training_answers: List[Dict[str, Any]]
    ) -> List[dspy.Example]:
        """Build DSPy trainset from training_answers.

        Converts retrieved_contexts (List[Dict] from RAG chain's
        source_documents) to a single string by joining each doc's
        'excerpt' field with double newlines.

        Args:
            training_answers: Training set Q&A results from Step 4B

        Returns:
            List of dspy.Example objects with context, question, answer
        """
        trainset: List[dspy.Example] = []
        for item in training_answers:
            # Convert retrieved_contexts list to single context string
            contexts = item.get("retrieved_contexts", [])
            context_str = "\n\n".join(
                doc.get("excerpt", "") if isinstance(doc, dict) else str(doc)
                for doc in contexts
            )

            example = dspy.Example(
                context=context_str,
                question=item["question"],
                answer=item["ground_truth_answer"],
            ).with_inputs("context", "question")
            trainset.append(example)

        return trainset

    @staticmethod
    def __extract_questions(
        answers: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Extract question + ground_truth_answer pairs from answer dicts.

        Used to re-run experiments with an updated prompt — the questions
        and ground truth stay the same, only the prompt changes.

        Args:
            answers: List of answer dicts from a previous experiment run

        Returns:
            List of dicts with 'question' and 'ground_truth_answer' keys
        """
        return [
            {
                "question": a["question"],
                "ground_truth_answer": a["ground_truth_answer"],
            }
            for a in answers
        ]

    def _compute_evaluation_node(
        self,
        experiment_config: ExperimentConfig,
        phase_key: str,
        training_answers: List[Dict[str, Any]],
        validation_answers: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Node: Compute evaluation scores for training and validation sets.

        Computes recall_over_words (string match) and LLM-judge scores
        (Bedrock Evaluations batch API) for both training and validation
        sets, then combines into a composite score.

        Composite = 0.5 * recall_over_words
                  + 0.125 * (correctness + completeness
                             + faithfulness + helpfulness)

        Args:
            experiment_config: RAG hyperparameters for this experiment
            phase_key: Phase key for trace organization
            training_answers: Training answers
            validation_answers: Validation answers

        Returns:
            Dict with evaluation_scores

        Raises:
            ValueError: If evaluation job fails or role ARN is missing
        """
        self.logger.info(
            "Compute evaluation node started — phase_key: %s, training: %d, validation: %d",
            phase_key,
            len(training_answers),
            len(validation_answers),
        )

        # Compute recall_over_words for both sets
        training_row = self.__compute_recall_scores(answers=training_answers)
        validation_row = self.__compute_recall_scores(answers=validation_answers)

        self.logger.info(
            "recall_over_words — training avg: %.4f, validation avg: %.4f",
            training_row["average"],
            validation_row["average"],
        )

        # Compute LLM-judge scores via Bedrock Evaluations
        s3_bucket = os.environ.get("DS_S3_BUCKET", "")
        llm_entry = self.config.get_llm_entry_for_model(
            experiment_config.generator_model
        )
        generator_model_id = llm_entry["model_id"]

        # Run train and val LLM judge evaluations in parallel.
        # Each call submits Bedrock Evaluation API jobs and blocks polling them
        # to completion. Running sequentially serializes two independent waits
        # (~60 min each). compute_llm_judge_scores builds its own boto3 clients
        # and temp files — no shared state to synchronize.
        import threading
        from concurrent.futures import ThreadPoolExecutor, as_completed

        judge_kwargs = {
            "s3_bucket": s3_bucket,
            "session_id": self.session_id,
            "phase_key": phase_key,
            "cost_phase": self._cost_phase(phase_key),
            "evaluator_model": self.config.bedrock_eval_judge_model,
            "role_arn": self.config.bedrock_eval_role_arn,
            "generator_model_id": generator_model_id,
            "retriever_k": experiment_config.retriever_k,
            # Capture the batch-judge lower bound for both splits.
            "observability": self.observability,
            "experiment_id": self.experiment_id,
        }

        # One stop event shared by both splits: when one fails, it signals the other
        # to stop polling (and stop its jobs) rather than waiting out a ~60 min poll.
        stop_event = threading.Event()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(
                    compute_llm_judge_scores,
                    qa_results=answers,
                    split_name=split,
                    stop_event=stop_event,
                    **judge_kwargs,
                ): split
                for split, answers in (
                    ("train", training_answers),
                    ("val", validation_answers),
                )
            }
            judged: Dict[str, Dict[str, Any]] = {}
            try:
                for future in as_completed(futures):
                    judged[futures[future]] = future.result()
            except Exception:
                stop_event.set()  # the other split stops at its next poll
                raise
        training_judge, validation_judge = judged["train"], judged["val"]

        # A weighted dimension scored for no question fails the stage, rather than
        # feeding a composite silently reweighted by the missing scores.
        require_judge_coverage(training_judge, "train")
        require_judge_coverage(validation_judge, "val")

        # Per-dimension aggregate means — diagnostics only; they must NOT feed the composite.
        training_metrics = self.__build_metrics_dict(
            recall_avg=training_row["average"],
            judge_averages=training_judge.get("averages", {}),
        )
        validation_metrics = self.__build_metrics_dict(
            recall_avg=validation_row["average"],
            judge_averages=validation_judge.get("averages", {}),
        )

        # Composite: per-question composite, then mean — joins each question's judge dimensions to its
        # recall, so the composite is never a formula over subset-means with mismatched denominators.
        # A dimension null on a question scores 0; coverage + the degradation list (recorded in
        # compute_llm_judge_scores) keep that visible.
        training_composite = aggregate_per_question_composite(
            training_judge.get("per_question_scores", []),
            training_row["per_question"],
        )["composite"]
        validation_composite = aggregate_per_question_composite(
            validation_judge.get("per_question_scores", []),
            validation_row["per_question"],
        )["composite"]

        self.logger.info(
            "Composite scores — training: %.4f, validation: %.4f",
            training_composite,
            validation_composite,
        )

        # Per-question blocks go to a sibling artifact, not pipeline_state: judge_scores have no
        # reader and the recall_scores are consumed only by _build_scored_qa_list (exp-001), which
        # loads them from S3. Keeping them here bloated ctx.initial_evaluation_scores by ~1100 entries.
        training_per_question = {
            "recall_scores": training_row["per_question"],
            "judge_scores": training_judge.get("per_question_scores", []),
        }
        validation_per_question = {
            "recall_scores": validation_row["per_question"],
            "judge_scores": validation_judge.get("per_question_scores", []),
        }
        self.__persist_per_question_scores_to_s3(
            session_id=self.session_id,
            name=phase_key,
            training_per_question=training_per_question,
            validation_per_question=validation_per_question,
        )

        evaluation_scores: Dict[str, Any] = {
            "training_composite": training_composite,
            "validation_composite": validation_composite,
            "training_metrics": training_metrics,
            "validation_metrics": validation_metrics,
        }

        # Append audit log entry
        if self.ctx:
            self.ctx.append_log(
                phase_key,
                "compute_evaluation",
                json.dumps(
                    {
                        "status": "success",
                        "training_composite": round(training_composite, 4),
                        "validation_composite": round(validation_composite, 4),
                        "training_metrics": {
                            k: round(v, 4) for k, v in training_metrics.items()
                        },
                        "validation_metrics": {
                            k: round(v, 4) for k, v in validation_metrics.items()
                        },
                    },
                    default=str,
                ),
            )

        return {"evaluation_scores": evaluation_scores}

    @staticmethod
    def __compute_recall_scores(
        answers: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compute recall_over_words for each Q&A pair in a set.

        Args:
            answers: List of answer dicts with generated_answer
                     and ground_truth_answer

        Returns:
            Dict with 'per_question' (list of floats) and 'average' (float)
        """
        per_question: List[float] = []
        for answer in answers:
            score = compute_recall_over_words(
                model_output=answer.get("generated_answer", ""),
                target_output=answer.get("ground_truth_answer", ""),
            )
            per_question.append(score)

        average = sum(per_question) / len(per_question) if per_question else 0.0
        return {"per_question": per_question, "average": average}

    @staticmethod
    def __build_metrics_dict(
        recall_avg: float,
        judge_averages: Dict[str, float],
    ) -> Dict[str, float]:
        """Build a metrics dict combining recall and LLM-judge averages.

        Bedrock Evaluations output uses short metric names
        (e.g., "Correctness"), so we normalize to lowercase keys.

        Args:
            recall_avg: Average recall_over_words score
            judge_averages: Dict of metric_name → average from
                           Bedrock Evaluations output

        Returns:
            Dict with recall_over_words, correctness, completeness,
            faithfulness, helpfulness
        """
        return {
            "recall_over_words": recall_avg,
            "correctness": judge_averages.get("Correctness", 0.0),
            "completeness": judge_averages.get("Completeness", 0.0),
            "faithfulness": judge_averages.get("Faithfulness", 0.0),
            "helpfulness": judge_averages.get("Helpfulness", 0.0),
        }
