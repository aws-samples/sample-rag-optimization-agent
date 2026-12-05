"""EDA tools — @tool closures for Phase 1 (Initialization).

Builder function returns a list of @tool-decorated closures that capture
ctx, boto3_session, and config via closure scope.

Tools:
- sampling_tool: Sample documents from source data
- bda_document_analyzer_tool: Analyze documents via Bedrock Data Automation
- qa_analyzer_tool: Analyze Q&A dataset for patterns
- hyperparameter_recommender_tool: Recommend initial hyperparameters
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import tempfile
import time
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional

from strands import tool

from ds_agent.config.ds_config import get_agent_priors
from ds_agent.utils.aws import get_boto3_client_config, get_iso_timestamp, get_logger
from shared.circuit_breaker import ErrorClass, classify_exception, error_code_of

logger = get_logger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS: set = {
    ".pdf", ".docx",
    ".xlsx", ".xls",
    ".csv",
    ".txt", ".md",
}

BDA_EXTENSIONS: set = {".pdf", ".docx"}
EXCEL_EXTENSIONS: set = {".xlsx", ".xls"}
CSV_EXTENSIONS: set = {".csv"}
TEXT_EXTENSIONS: set = {".txt", ".md"}

DEFAULT_SAMPLE_SIZE: int = 1000


# ── Module-level helpers ─────────────────────────────────────────────────────

def _parse_s3_uri(s3_uri: str):
    """Parse s3://amzn-s3-demo-bucket/key into (bucket, key)."""
    stripped = s3_uri.replace("s3://", "")
    parts = stripped.split("/", 1)
    bucket = parts[0]
    key = parts[1] if len(parts) > 1 else ""
    return bucket, key


def _get_extension(s3_uri: str) -> str:
    """Extract lowercase file extension from an S3 URI."""
    path = s3_uri.split("?")[0]
    dot_idx = path.rfind(".")
    if dot_idx == -1:
        return ""
    return path[dot_idx:].lower()


def _download_to_temp(s3_client: Any, s3_uri: str) -> str:
    """Download an S3 object to a temp file."""
    bucket, key = _parse_s3_uri(s3_uri)
    ext = _get_extension(s3_uri)
    fd, local_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    s3_client.download_file(Bucket=bucket, Key=key, Filename=local_path)
    return local_path


def _cleanup_temp(local_path: str) -> None:
    """Remove a temp file if it exists."""
    try:
        if os.path.exists(local_path):
            os.remove(local_path)
    except OSError:
        pass


def _error_result(
    s3_uri: str, error: str, exc: Optional[BaseException] = None
) -> Dict[str, Any]:
    """Build a consistent error result for a document.

    Args:
        s3_uri: The document that failed.
        error: The human-readable error message.
        exc: The exception, when there is one, so the row carries a classified
            error_class and the botocore error_code; a non-exception failure (an
            unsupported extension) leaves error_class "unknown" and error_code empty.
    """
    return {
        "s3_uri": s3_uri,
        "document_type": "unknown",
        "page_count": 0,
        "element_count": 0,
        "table_count": 0,
        "content_preview": "",
        "structural_summary": "",
        "status": "error",
        "error": error,
        "error_class": (
            classify_exception(exc).value
            if exc is not None
            else ErrorClass.UNKNOWN.value
        ),
        "error_code": error_code_of(exc) if exc is not None else "",
    }


def _record_document_degradations(
    observability: Any, results: List[Dict[str, Any]]
) -> None:
    """Record one EDA degradation per error class across failed and partial documents.

    Error rows group by their ``error_class``; partial rows (BDA completed with no
    standard output) group under one ``no_standard_output`` key. A document error
    degrades the EDA and is surfaced in the report; it never trips the breaker.
    """
    groups: Counter = Counter()
    for row in results:
        if row.get("status") == "error":
            groups[row.get("error_class") or ErrorClass.UNKNOWN.value] += 1
        elif row.get("status") == "partial":
            groups["no_standard_output"] += 1
    for reason, count in groups.items():
        observability.record_degradation(
            phase="eda",
            role="bda",
            reason=reason,
            count=count,
            step="document_analysis",
        )


def _aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-document results into a summary."""
    total_pages = 0
    total_elements = 0
    total_tables = 0
    doc_types: Dict[str, int] = {}
    success_count = 0
    error_count = 0

    for doc in results:
        status = doc.get("status", "error")
        if status == "success":
            success_count += 1
            total_pages += doc.get("page_count", 0)
            total_elements += doc.get("element_count", 0)
            total_tables += doc.get("table_count", 0)
        else:
            error_count += 1

        dtype = doc.get("document_type", "unknown")
        doc_types[dtype] = doc_types.get(dtype, 0) + 1

    return {
        "total_pages": total_pages,
        "total_elements": total_elements,
        "total_tables": total_tables,
        "document_type_counts": doc_types,
        "success_count": success_count,
        "error_count": error_count,
    }


def _bda_output_to_metadata(s3_uri: str, bda_output: Dict[str, Any]) -> Dict[str, Any]:
    """Convert BDA standard output JSON to consistent metadata."""
    doc = bda_output.get("document", {})
    stats = doc.get("statistics", {})
    pages = bda_output.get("pages", [])

    preview = ""
    if pages:
        first_page = pages[0]
        if "representation" in first_page:
            preview = first_page["representation"].get("markdown", "")[:500]
        elif "elements" in first_page:
            parts = []
            for elem in first_page["elements"][:3]:
                rep = elem.get("representation", {})
                parts.append(rep.get("markdown", ""))
            preview = "\n".join(parts)[:500]

    return {
        "s3_uri": s3_uri,
        "document_type": os.path.splitext(s3_uri)[-1].lower(),
        "page_count": stats.get("page_count", len(pages)),
        "element_count": stats.get("element_count", 0),
        "table_count": stats.get("table_count", 0),
        "figure_count": stats.get("figure_count", 0),
        "content_preview": preview,
        "structural_summary": doc.get("summary", doc.get("description", "")),
        "status": "success",
    }


# ── Builder ──────────────────────────────────────────────────────────────────

def build_eda_tools(ctx: Any, boto3_session: Any, config: Any) -> list:
    """Build EDA @tool closures capturing shared state.

    Args:
        ctx: Pipeline Context instance.
        boto3_session: Active boto3 session for AWS calls.
        config: DSConfig or config dict for service configuration.

    Returns:
        List of @tool-decorated functions for the EDA Agent.
    """
    client_config = get_boto3_client_config()
    s3_client = boto3_session.client("s3", config=client_config)

    # ── Sampling Tool ────────────────────────────────────────────────────

    @tool
    def sampling_tool(
        n_documents: int = 10,
        train_qa_data: str = "",
        source_prefix: str = "",
        sampling_method: str = "random",
    ) -> str:
        """Sample documents from source data for exploratory analysis.

        Retrieves a representative subset of documents from S3 for the EDA
        Agent to analyze structure, format, and content characteristics.

        Args:
            n_documents: Number of documents to sample (must be positive).
            train_qa_data: S3 URI or local path to training Q&A jsonl/json file.
            source_prefix: S3 URI prefix for source documents.
            sampling_method: Sampling strategy — 'random' or 'diverse'.

        Returns:
            JSON string with sampled document URIs and statistics.
        """
        logger.debug("Executing document sampling: n=%d, method=%s", n_documents, sampling_method)

        if n_documents <= 0:
            raise ValueError("n_documents must be positive")
        if sampling_method not in ("random", "diverse"):
            raise ValueError(f"sampling_method must be 'random' or 'diverse', got '{sampling_method}'")

        # Load Q&A data if provided
        qa_data_list: List[Dict[str, Any]] = []
        if train_qa_data and train_qa_data.strip():
            qa_data_list = _sampling_load_qa_data(s3_client, train_qa_data)

        # Extract document URIs from Q&A data
        document_uris = _extract_document_uris_from_qa(qa_data_list)

        # Fallback to source prefix listing
        if not document_uris and source_prefix:
            document_uris = _list_documents_from_s3_prefix(s3_client, source_prefix)

        if not document_uris:
            raise ValueError("No document URIs found in Q&A data or source prefix")

        # Sample
        if sampling_method == "random":
            sampled_uris = _random_sample(document_uris, n_documents)
        else:
            sampled_uris = _diverse_sample(document_uris, n_documents)

        statistics = {
            "total_available": len(document_uris),
            "requested_sample_size": n_documents,
            "actual_sample_size": len(sampled_uris),
            "sampling_method": sampling_method,
            "coverage_ratio": len(sampled_uris) / len(document_uris) if document_uris else 0,
        }

        result = {
            "status": "success",
            "sampled_documents": sampled_uris,
            "sampling_statistics": statistics,
        }

        logger.debug("Successfully sampled %d documents using %s method", len(sampled_uris), sampling_method)
        return json.dumps(result, indent=2)

    # ── BDA Document Analyzer Tool ───────────────────────────────────────

    @tool
    def bda_document_analyzer_tool(
        s3_uris: list[str],
        output_s3_bucket: str = "",
        output_s3_prefix: str = "bda_output/",
    ) -> str:
        """Analyze document structure and content from S3 URIs.

        Routes PDF/DOCX through Bedrock Data Automation,
        Excel through openpyxl, CSV through Python csv,
        and TXT/MD through plain file read.
        Returns consistent structural metadata for all formats.

        Args:
            s3_uris: List of S3 URIs to analyze (e.g. s3://amzn-s3-demo-bucket/key.pdf).
            output_s3_bucket: S3 bucket for BDA output staging. Defaults to config.
            output_s3_prefix: S3 prefix for BDA output staging.

        Returns:
            JSON string with per-document results and aggregate summary.
        """
        from ds_agent.utils.aws import get_aws_region_name

        # Resolve BDA config from DSConfig or env
        bda_config = _get_bda_config(config)
        staging_bucket = output_s3_bucket or bda_config.get("s3_bucket", "")

        # BDA runtime client — same region as project ARN
        bda_region = bda_config.get("region", get_aws_region_name())
        bda_client = boto3_session.client(
            "bedrock-data-automation-runtime",
            config=client_config,
            region_name=bda_region,
        )
        sts_client = boto3_session.client("sts", config=client_config)

        results = []
        for uri in s3_uris:
            try:
                result = _analyze_single_document(
                    s3_client=s3_client,
                    bda_client=bda_client,
                    sts_client=sts_client,
                    bda_config=bda_config,
                    s3_uri=uri,
                    staging_bucket=staging_bucket,
                    staging_prefix=output_s3_prefix or "bda_output/",
                )
                results.append(result)
            except Exception as e:
                logger.error("Failed to analyze %s: %s", uri, str(e))
                results.append(_error_result(s3_uri=uri, error=str(e), exc=e))

        aggregate = _aggregate_results(results)

        # Surface failed and partial documents in the report, grouped by error class.
        observability = getattr(ctx, "observability", None)
        if observability is not None:
            _record_document_degradations(observability, results)

        return json.dumps(
            {
                "documents": results,
                "aggregate": aggregate,
                "total_documents": len(results),
                "timestamp": get_iso_timestamp(),
            },
            indent=2,
            default=str,
        )

    # ── QA Analyzer Tool ─────────────────────────────────────────────────

    @tool
    def qa_analyzer_tool(
        qa_data: str,
        analysis_types: list[str],
        sample_size: int = DEFAULT_SAMPLE_SIZE,
    ) -> str:
        """Analyze Q&A patterns for question types and domain terminology.

        Reads the ground truth QA file and performs requested analyses including
        question type classification, domain terminology extraction, answer
        complexity analysis, and length distributions.

        Args:
            qa_data: S3 URI, local path, or JSON string with Q&A pairs.
            analysis_types: Analyses to run. Valid values:
                question_type_classification, domain_terminology_extraction,
                answer_complexity_analysis, question_length_distribution,
                answer_length_distribution.
            sample_size: Maximum number of Q&A pairs to analyze.

        Returns:
            JSON string with analysis results and overall summary.
        """
        logger.debug("Executing QA analysis with %d analysis types", len(analysis_types))

        if not qa_data or not qa_data.strip():
            raise ValueError("qa_data cannot be empty")
        if not analysis_types:
            raise ValueError("analysis_types cannot be empty")

        valid_types = {
            "question_type_classification",
            "domain_terminology_extraction",
            "answer_complexity_analysis",
            "question_length_distribution",
            "answer_length_distribution",
        }
        for at in analysis_types:
            if at not in valid_types:
                raise ValueError(f"Invalid analysis type: {at}. Must be one of {valid_types}")

        # Load Q&A data
        qa_pairs = _qa_load_data(s3_client, qa_data, sample_size)
        if not qa_pairs:
            raise ValueError("No Q&A pairs found in the provided data")

        # Perform analyses
        analysis_results: Dict[str, Any] = {}
        for analysis_type in analysis_types:
            try:
                if analysis_type == "question_type_classification":
                    analysis_results[analysis_type] = _classify_question_types(qa_pairs)
                elif analysis_type == "domain_terminology_extraction":
                    analysis_results[analysis_type] = _extract_domain_terminology(qa_pairs)
                elif analysis_type == "answer_complexity_analysis":
                    analysis_results[analysis_type] = _analyze_answer_complexity(qa_pairs)
                elif analysis_type == "question_length_distribution":
                    analysis_results[analysis_type] = _analyze_question_length_distribution(qa_pairs)
                elif analysis_type == "answer_length_distribution":
                    analysis_results[analysis_type] = _analyze_answer_length_distribution(qa_pairs)
            except Exception as e:
                logger.error("Error in %s analysis: %s", analysis_type, str(e))
                analysis_results[analysis_type] = {"status": "failed", "error": str(e)}

        overall_summary = _generate_overall_summary(analysis_results, qa_pairs)

        result = {
            "status": "success",
            "analysis_results": analysis_results,
            "overall_summary": overall_summary,
            "qa_pairs_analyzed": len(qa_pairs),
            "analysis_timestamp": datetime.utcnow().isoformat() + "Z",
        }

        logger.debug("QA analysis completed successfully for %d pairs", len(qa_pairs))
        return json.dumps(result, indent=2)

    # ── Hyperparameter Recommender Tool ──────────────────────────────────

    @tool
    def hyperparameter_recommender_tool(
        document_analysis: dict,
        qa_analysis: dict,
        optimization_objectives: list[str],
        target_accuracy: float = 0.90,
    ) -> str:
        """Generate hyperparameter optimization ranges for RAG application.

        Synthesizes findings from document structure analysis and QA pattern
        analysis to recommend chunk sizes, overlap, embedding models, retriever
        settings, and generation parameters optimized for the specific use case.

        Args:
            document_analysis: Results dict from bda_document_analyzer_tool.
            qa_analysis: Results dict from qa_analyzer_tool.
            optimization_objectives: Objectives list (e.g. ['accuracy', 'quality']).
            target_accuracy: Target composite score threshold (0.0-1.0).

        Returns:
            JSON string with recommended hyperparameter ranges and strategy.
        """
        logger.debug("Generating hyperparameter recommendations with objectives: %s", optimization_objectives)

        if not document_analysis:
            raise ValueError("document_analysis cannot be empty. Call bda_document_analyzer first.")
        if not qa_analysis:
            raise ValueError("qa_analysis cannot be empty. Call qa_analyzer first.")
        if not optimization_objectives:
            raise ValueError("optimization_objectives cannot be empty.")

        allowed_objectives = ["accuracy", "quality"]
        for obj in optimization_objectives:
            if obj not in allowed_objectives:
                raise ValueError(f"Invalid objective '{obj}'. Must be one of {allowed_objectives}")
        if target_accuracy < 0.0 or target_accuracy > 1.0:
            raise ValueError("target_accuracy must be between 0.0 and 1.0")

        # Generate ranges
        hyperparameter_ranges = _generate_hyperparameter_ranges(
            document_analysis, qa_analysis, optimization_objectives
        )

        # Create optimization strategy
        optimization_strategy = _create_optimization_strategy(hyperparameter_ranges, target_accuracy)

        result = {
            "status": "success",
            "hyperparameter_ranges": hyperparameter_ranges,
            "optimization_strategy": optimization_strategy,
            "recommendations_metadata": {
                "generation_timestamp": get_iso_timestamp(),
                "confidence_level": _calculate_recommendation_confidence(document_analysis, qa_analysis),
                "optimization_objectives": optimization_objectives,
            },
        }

        logger.debug("Hyperparameter recommendations generated successfully")
        return json.dumps(result, indent=2)

    return [
        sampling_tool,
        bda_document_analyzer_tool,
        qa_analyzer_tool,
        hyperparameter_recommender_tool,
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — Sampling
# ══════════════════════════════════════════════════════════════════════════════

def _sampling_load_qa_data(s3_client: Any, qa_data_path: str) -> List[Dict[str, Any]]:
    """Load Q&A data from local file or S3 URI."""
    if qa_data_path.startswith("s3://"):
        parts = qa_data_path[5:].split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""
        try:
            response = s3_client.get_object(Bucket=bucket, Key=key)
            body = response["Body"].read().decode("utf-8")
        except Exception as e:
            raise FileNotFoundError(f"Failed to load Q&A data from S3: {qa_data_path} — {e}") from e

        qa_data: List[Dict[str, Any]] = []
        if qa_data_path.endswith(".jsonl"):
            for line in body.strip().splitlines():
                if line.strip():
                    qa_data.append(json.loads(line))
        elif qa_data_path.endswith(".json"):
            qa_data = json.loads(body)
        return qa_data

    if not os.path.exists(qa_data_path):
        raise FileNotFoundError(f"Q&A data file not found: {qa_data_path}")

    qa_data = []
    if qa_data_path.endswith(".jsonl"):
        with open(qa_data_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    qa_data.append(json.loads(line.strip()))
    elif qa_data_path.endswith(".json"):
        with open(qa_data_path, "r", encoding="utf-8") as f:
            qa_data = json.load(f)
    return qa_data


def _extract_document_uris_from_qa(qa_data: List[Dict[str, Any]]) -> List[str]:
    """Extract document URIs from Q&A data, filtered to supported types."""
    document_uris: set = set()

    for qa_item in qa_data:
        for field in ["s3_uri", "source_document", "document_uri", "source", "document_id"]:
            if field in qa_item:
                uri = qa_item[field]
                if isinstance(uri, str) and (uri.startswith("s3://") or uri.startswith("http")):
                    ext = os.path.splitext(uri)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        document_uris.add(uri)

        if "metadata" in qa_item and isinstance(qa_item["metadata"], dict):
            for _key, value in qa_item["metadata"].items():
                if isinstance(value, str) and (value.startswith("s3://") or value.startswith("http")):
                    ext = os.path.splitext(value)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        document_uris.add(value)

    return list(document_uris)


def _list_documents_from_s3_prefix(s3_client: Any, source_prefix: str) -> List[str]:
    """List documents from S3 prefix."""
    if not source_prefix.startswith("s3://"):
        raise ValueError(f"Invalid S3 prefix: {source_prefix}")

    parts = source_prefix[5:].split("/", 1)
    bucket = parts[0]
    prefix = parts[1] if len(parts) > 1 else ""

    document_uris: List[str] = []
    paginator = s3_client.get_paginator("list_objects_v2")
    page_iterator = paginator.paginate(Bucket=bucket, Prefix=prefix)

    for page in page_iterator:
        if "Contents" in page:
            for obj in page["Contents"]:
                key = obj["Key"]
                ext = os.path.splitext(key)[1].lower()
                if ext in SUPPORTED_EXTENSIONS:
                    document_uris.append(f"s3://{bucket}/{key}")

    logger.debug("Found %d documents in S3 prefix: %s", len(document_uris), source_prefix)
    return document_uris


def _random_sample(document_uris: List[str], n_documents: int) -> List[str]:
    """Perform random sampling of documents."""
    if n_documents >= len(document_uris):
        return document_uris.copy()
    random.seed(42)
    return random.sample(document_uris, n_documents)


def _diverse_sample(document_uris: List[str], n_documents: int) -> List[str]:
    """Perform diverse sampling based on document characteristics."""
    if n_documents >= len(document_uris):
        return document_uris.copy()

    extension_groups: Dict[str, List[str]] = {}
    for uri in document_uris:
        ext = uri.split(".")[-1].lower() if "." in uri else "unknown"
        if ext not in extension_groups:
            extension_groups[ext] = []
        extension_groups[ext].append(uri)

    sampled_uris: List[str] = []
    remaining_samples = n_documents

    for _ext, uris in extension_groups.items():
        if remaining_samples <= 0:
            break
        group_samples = min(
            remaining_samples,
            max(1, int(len(uris) / len(document_uris) * n_documents)),
        )
        random.seed(42)
        group_sampled = random.sample(uris, min(group_samples, len(uris)))
        sampled_uris.extend(group_sampled)
        remaining_samples -= len(group_sampled)

    if remaining_samples > 0:
        remaining_uris = [uri for uri in document_uris if uri not in sampled_uris]
        if remaining_uris:
            additional = random.sample(remaining_uris, min(remaining_samples, len(remaining_uris)))
            sampled_uris.extend(additional)

    return sampled_uris[:n_documents]


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — BDA Document Analyzer
# ══════════════════════════════════════════════════════════════════════════════

def _get_bda_config(config: Any) -> Dict[str, Any]:
    """Extract BDA config from DSConfig or environment."""
    if hasattr(config, "get_bda_config"):
        return config.get_bda_config()

    from ds_agent.utils.aws import get_aws_region_name
    return {
        "project_arn": os.environ.get("BDA_PROJECT_ARN", ""),
        "data_automation_profile": os.environ.get("BDA_DATA_AUTOMATION_PROFILE", ""),
        "project_stage": os.environ.get("BDA_PROJECT_STAGE", "LIVE"),
        "s3_bucket": os.environ.get("DS_S3_BUCKET", ""),
        "max_wait_seconds": int(os.environ.get("BDA_MAX_WAIT_SECONDS", "600")),
        "poll_interval_seconds": int(os.environ.get("BDA_POLL_INTERVAL_SECONDS", "10")),
        "success_statuses": ["Success", "COMPLETED"],
        "failure_statuses": [
            "Failed",
            "FAILED",
            "ServiceError",
            "CLIENT_ERROR",
            "ClientError",
        ],
        "region": get_aws_region_name(),
    }


def _analyze_single_document(
    s3_client: Any,
    bda_client: Any,
    sts_client: Any,
    bda_config: Dict[str, Any],
    s3_uri: str,
    staging_bucket: str,
    staging_prefix: str,
) -> Dict[str, Any]:
    """Route a single document to the appropriate handler."""
    ext = _get_extension(s3_uri)

    if ext in BDA_EXTENSIONS:
        return _analyze_via_bda(s3_client, bda_client, sts_client, bda_config, s3_uri, staging_bucket, staging_prefix)
    if ext in EXCEL_EXTENSIONS:
        return _analyze_excel(s3_client, s3_uri)
    if ext in CSV_EXTENSIONS:
        return _analyze_csv(s3_client, s3_uri)
    if ext in TEXT_EXTENSIONS:
        return _analyze_text(s3_client, s3_uri)

    return _error_result(s3_uri=s3_uri, error=f"Unsupported file extension: {ext}")


def _analyze_via_bda(
    s3_client: Any,
    bda_client: Any,
    sts_client: Any,
    bda_config: Dict[str, Any],
    s3_uri: str,
    staging_bucket: str,
    staging_prefix: str,
) -> Dict[str, Any]:
    """Process PDF/DOCX via Bedrock Data Automation."""
    region = bda_config.get("region", "us-west-2")

    project_arn = bda_config.get("project_arn", "")
    if not project_arn:
        project_arn = f"arn:aws:bedrock:{region}:aws:data-automation-project/public-default"

    profile_name = bda_config.get("data_automation_profile", "")
    account_id = sts_client.get_caller_identity()["Account"]
    if profile_name:
        profile_arn = f"arn:aws:bedrock:{region}:{account_id}:data-automation-profile/{profile_name}"
    else:
        profile_arn = f"arn:aws:bedrock:{region}:{account_id}:data-automation-profile/us.data-automation-v1"

    ts = int(time.time())
    output_s3_uri = f"s3://{staging_bucket}/{staging_prefix}{ts}"

    logger.info("Submitting BDA job for %s", s3_uri)
    response = bda_client.invoke_data_automation_async(
        inputConfiguration={"s3Uri": s3_uri},
        outputConfiguration={"s3Uri": output_s3_uri},
        dataAutomationProfileArn=profile_arn,
        dataAutomationConfiguration={
            "dataAutomationProjectArn": project_arn,
            "stage": bda_config.get("project_stage", "LIVE"),
        },
    )
    invocation_arn = response["invocationArn"]
    logger.info("BDA job submitted: %s", invocation_arn)

    # Poll
    status_response = _poll_bda_job(bda_client, bda_config, invocation_arn)

    # Extract results
    return _extract_bda_results(s3_client, s3_uri, status_response)


def _poll_bda_job(bda_client: Any, bda_config: Dict[str, Any], invocation_arn: str) -> Dict[str, Any]:
    """Poll BDA job until completion or timeout."""
    max_wait = bda_config.get("max_wait_seconds", 600)
    poll_interval = bda_config.get("poll_interval_seconds", 10)
    success_statuses = bda_config.get("success_statuses", ["Success", "COMPLETED"])
    failure_statuses = bda_config.get(
        "failure_statuses",
        ["Failed", "FAILED", "ServiceError", "CLIENT_ERROR", "ClientError"],
    )

    start = time.time()
    while time.time() - start < max_wait:
        resp = bda_client.get_data_automation_status(invocationArn=invocation_arn)
        status = resp.get("status", "UNKNOWN")

        if status in success_statuses:
            logger.info("BDA job completed: %s", status)
            return resp
        if status in failure_statuses:
            error_type = resp.get("errorType", "")
            error_message = resp.get("errorMessage", "")
            raise RuntimeError(
                f"BDA job failed with status: {status} ({error_type}: {error_message})"
            )

        time.sleep(poll_interval)

    raise TimeoutError(f"BDA job timed out after {max_wait} seconds")


def _extract_bda_results(s3_client: Any, s3_uri: str, status_response: Dict[str, Any]) -> Dict[str, Any]:
    """Extract structured metadata from BDA job output."""
    try:
        output_uri = status_response["outputConfiguration"]["s3Uri"]
        bucket, key = _parse_s3_uri(output_uri)
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        job_metadata = json.loads(obj["Body"].read().decode("utf-8"))

        for output_meta in job_metadata.get("output_metadata", []):
            for seg in output_meta.get("segment_metadata", []):
                if "standard_output_path" in seg:
                    std_path = seg["standard_output_path"]
                    sb, sk = _parse_s3_uri(std_path)
                    std_obj = s3_client.get_object(Bucket=sb, Key=sk)
                    std_output = json.loads(std_obj["Body"].read().decode("utf-8"))
                    return _bda_output_to_metadata(s3_uri=s3_uri, bda_output=std_output)

        return {
            "s3_uri": s3_uri,
            "document_type": _get_extension(s3_uri),
            "page_count": 0,
            "element_count": 0,
            "table_count": 0,
            "content_preview": "",
            "structural_summary": "BDA completed but no standard output found.",
            "status": "partial",
        }
    except Exception as e:
        logger.error("BDA result extraction failed for %s: %s", s3_uri, str(e))
        return _error_result(s3_uri=s3_uri, error=str(e), exc=e)


def _analyze_excel(s3_client: Any, s3_uri: str) -> Dict[str, Any]:
    """Analyze Excel file via openpyxl."""
    try:
        import openpyxl
    except ImportError as exc:
        return _error_result(
            s3_uri=s3_uri, error=f"openpyxl not installed: {exc}", exc=exc
        )

    local_path = _download_to_temp(s3_client, s3_uri)
    try:
        wb = openpyxl.load_workbook(local_path, read_only=True, data_only=True)
        sheet_names = wb.sheetnames
        total_rows = 0
        total_cols = 0
        headers: List[str] = []
        sample_rows: List[List[str]] = []

        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(max_row=6, values_only=True))
            if rows:
                total_rows += ws.max_row or 0
                total_cols = max(total_cols, ws.max_column or 0)
                if not headers:
                    headers = [str(c) if c is not None else "" for c in rows[0]]
                for row in rows[1:4]:
                    sample_rows.append([str(c) if c is not None else "" for c in row])
        wb.close()

        preview = "Sheets: %s\nHeaders: %s\nSample: %s" % (
            ", ".join(sheet_names),
            ", ".join(headers[:10]),
            json.dumps(sample_rows[:3], default=str),
        )

        return {
            "s3_uri": s3_uri,
            "document_type": _get_extension(s3_uri),
            "page_count": len(sheet_names),
            "row_count": total_rows,
            "column_count": total_cols,
            "element_count": total_rows * total_cols,
            "table_count": len(sheet_names),
            "content_preview": preview[:500],
            "structural_summary": "%d sheets, %d rows, %d columns. Headers: %s" % (
                len(sheet_names), total_rows, total_cols, ", ".join(headers[:5])
            ),
            "sheet_names": sheet_names,
            "headers": headers,
            "status": "success",
        }
    finally:
        _cleanup_temp(local_path)


def _analyze_csv(s3_client: Any, s3_uri: str) -> Dict[str, Any]:
    """Analyze CSV file via Python csv module."""
    local_path = _download_to_temp(s3_client, s3_uri)
    try:
        with open(local_path, "r", encoding="utf-8", errors="replace") as f:
            sample_text = f.read(4096)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample_text)
                delimiter = dialect.delimiter
            except csv.Error:
                delimiter = ","

            reader = csv.reader(f, delimiter=delimiter)
            rows: List[List[str]] = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i >= 5:
                    break

            f.seek(0)
            total_rows = sum(1 for _ in f) - 1

        headers = rows[0] if rows else []
        sample_data = rows[1:4] if len(rows) > 1 else []

        preview = "Columns: %s\nDelimiter: %r\nSample: %s" % (
            ", ".join(headers[:10]),
            delimiter,
            json.dumps(sample_data[:3], default=str),
        )

        return {
            "s3_uri": s3_uri,
            "document_type": ".csv",
            "page_count": 1,
            "row_count": total_rows,
            "column_count": len(headers),
            "element_count": total_rows * len(headers),
            "table_count": 1,
            "content_preview": preview[:500],
            "structural_summary": "%d rows, %d columns (delimiter=%r). Columns: %s" % (
                total_rows, len(headers), delimiter, ", ".join(headers[:5])
            ),
            "headers": headers,
            "delimiter": delimiter,
            "status": "success",
        }
    finally:
        _cleanup_temp(local_path)


def _analyze_text(s3_client: Any, s3_uri: str) -> Dict[str, Any]:
    """Analyze plain text or markdown file."""
    local_path = _download_to_temp(s3_client, s3_uri)
    try:
        with open(local_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()

        lines = content.split("\n")
        words = content.split()

        return {
            "s3_uri": s3_uri,
            "document_type": _get_extension(s3_uri),
            "page_count": 1,
            "element_count": len(lines),
            "table_count": 0,
            "character_count": len(content),
            "word_count": len(words),
            "line_count": len(lines),
            "content_preview": content[:500],
            "structural_summary": "%d characters, %d words, %d lines" % (len(content), len(words), len(lines)),
            "status": "success",
        }
    finally:
        _cleanup_temp(local_path)


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — QA Analysis
# ══════════════════════════════════════════════════════════════════════════════

def _qa_load_data(s3_client: Any, qa_data: str, sample_size: int) -> List[Dict[str, Any]]:
    """Load Q&A data from file, S3, or JSON string."""
    qa_pairs: List[Dict[str, Any]] = []

    if qa_data.startswith("s3://"):
        parts = qa_data.replace("s3://", "").split("/", 1)
        bucket = parts[0]
        key = parts[1] if len(parts) > 1 else ""
        response = s3_client.get_object(Bucket=bucket, Key=key)
        content = response["Body"].read().decode("utf-8")

        if key.endswith(".jsonl"):
            for line_num, line in enumerate(content.split("\n")):
                if line_num >= sample_size:
                    break
                if line.strip():
                    try:
                        qa_pairs.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        pass
        else:
            data = json.loads(content)
            if isinstance(data, list):
                qa_pairs = data[:sample_size]
            else:
                raise ValueError("S3 file must contain a list of Q&A pairs")
    elif os.path.exists(qa_data):
        if qa_data.endswith(".jsonl"):
            with open(qa_data, "r", encoding="utf-8") as f:
                for line_num, line in enumerate(f):
                    if line_num >= sample_size:
                        break
                    if line.strip():
                        try:
                            qa_pairs.append(json.loads(line.strip()))
                        except json.JSONDecodeError:
                            pass
        else:
            with open(qa_data, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    qa_pairs = data[:sample_size]
                else:
                    raise ValueError("JSON file must contain a list of Q&A pairs")
    else:
        try:
            data = json.loads(qa_data)
            if isinstance(data, list):
                qa_pairs = data[:sample_size]
            else:
                raise ValueError("JSON string must contain a list of Q&A pairs")
        except json.JSONDecodeError:
            raise ValueError("Invalid Q&A data format: not a valid file path or JSON string")

    # Validate structure
    validated: List[Dict[str, Any]] = []
    for pair in qa_pairs:
        if isinstance(pair, dict) and "question" in pair:
            if "answer" in pair:
                validated.append(pair)
            elif "ground_truth_answer" in pair:
                normalized = pair.copy()
                normalized["answer"] = pair["ground_truth_answer"]
                validated.append(normalized)
    return validated


def _classify_question_types(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Classify questions into types using regex patterns."""
    question_types = {
        "factual": 0, "procedural": 0, "conceptual": 0, "analytical": 0,
        "comparative": 0, "definitional": 0, "business_factual": 0,
        "financial_factual": 0, "temporal_factual": 0, "other": 0,
    }

    questions = [pair.get("question", "") for pair in qa_pairs]
    classifications = _classify_questions_regex(questions)

    question_details = []
    for i, classification in enumerate(classifications):
        question_types[classification] += 1
        question_details.append({
            "question": qa_pairs[i].get("question", "")[:100],
            "type": classification,
            "length": len(qa_pairs[i].get("question", "")),
        })

    total_questions = len(qa_pairs)
    type_percentages = {
        q_type: round((count / total_questions * 100), 2) if total_questions > 0 else 0.0
        for q_type, count in question_types.items()
    }

    stratification_feasible = _assess_stratification_feasibility(type_percentages)
    representative_details = _get_representative_question_details(question_details, question_types)

    return {
        "status": "success",
        "question_type_counts": question_types,
        "question_type_percentages": type_percentages,
        "stratification_feasible": stratification_feasible,
        "dominant_types": [qt for qt, pct in type_percentages.items() if pct >= 20 and qt != "other"],
        "question_details": representative_details,
        "classification_confidence": _calculate_classification_confidence(type_percentages),
    }


def _classify_questions_regex(questions: List[str]) -> List[str]:
    """Regex-based classification for business/financial domain."""
    classifications = []
    for question in questions:
        q = question.lower()

        if any(p in q for p in [
            "revenue", "sales", "income", "profit", "earnings", "margin",
            "cash flow", "ebitda", "operating income", "net income",
            "market cap", "stock price", "share price", "dividend",
            "investment", "expenditure", "cost", "expense", "budget",
        ]):
            if any(t in q for t in [
                "q1", "q2", "q3", "q4", "quarter", "year", "month",
                "2023", "2024", "january", "february", "march", "april",
                "may", "june", "july", "august", "september", "october",
                "november", "december",
            ]):
                classifications.append("temporal_factual")
            else:
                classifications.append("financial_factual")
        elif any(p in q for p in [
            "business", "segment", "division", "unit", "customers",
            "prime members", "aws", "retail", "advertising", "cloud",
            "service", "product", "operations", "fulfillment", "delivery",
        ]):
            classifications.append("business_factual")
        elif any(p in q for p in ["how to", "how do", "steps", "process", "procedure", "method", "way to", "calculate", "apply", "sign up"]):
            classifications.append("procedural")
        elif any(p in q for p in ["what is", "what does", "define", "definition", "meaning", "means", "term", "concept"]):
            classifications.append("definitional")
        elif any(p in q for p in ["why", "because", "reason", "cause", "factor", "impact", "effect", "implication", "analysis", "trend", "challenge"]):
            classifications.append("analytical")
        elif any(p in q for p in ["compare", "comparison", "versus", "vs", "difference", "better", "worse", "higher", "lower", "than", "compared"]):
            classifications.append("comparative")
        elif any(p in q for p in ["strategy", "approach", "philosophy", "vision", "mission", "goal", "objective", "principle", "framework", "believe"]):
            classifications.append("conceptual")
        elif any(p in q for p in ["when", "date", "timeline", "schedule"]):
            classifications.append("temporal_factual")
        elif any(p in q for p in ["what", "which", "who", "where", "how many", "how much", "number", "amount", "total", "count"]):
            classifications.append("factual")
        else:
            classifications.append("other")

    return classifications


def _assess_stratification_feasibility(type_percentages: Dict[str, float]) -> bool:
    """Assess if stratified splitting is feasible."""
    non_other = {k: v for k, v in type_percentages.items() if k != "other"}
    significant_types = sum(1 for v in non_other.values() if v >= 10)
    max_pct = max(type_percentages.values()) if type_percentages else 0
    return significant_types >= 2 and max_pct <= 80


def _get_representative_question_details(question_details: List[Dict], question_types: Dict[str, int]) -> List[Dict]:
    """Get representative sample of questions from each type (max 50 total)."""
    questions_by_type: Dict[str, List[Dict]] = {}
    for detail in question_details:
        q_type = detail["type"]
        if q_type not in questions_by_type:
            questions_by_type[q_type] = []
        questions_by_type[q_type].append(detail)

    representative_sample: List[Dict] = []
    sorted_types = sorted(question_types.items(), key=lambda x: x[1], reverse=True)

    for q_type, count in sorted_types:
        if q_type in questions_by_type and count > 0:
            representative_sample.extend(questions_by_type[q_type][:3])

    return representative_sample[:50]


def _calculate_classification_confidence(type_percentages: Dict[str, float]) -> str:
    """Calculate confidence in classification."""
    other_pct = type_percentages.get("other", 0)
    if other_pct <= 20:
        return "high"
    elif other_pct <= 40:
        return "medium"
    return "low"


def _extract_domain_terminology(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract domain-specific terminology from Q&A pairs."""
    all_text = []
    for pair in qa_pairs:
        all_text.append(pair.get("question", ""))
        all_text.append(pair.get("answer", ""))

    combined_text = " ".join(all_text).lower()
    raw_text = " ".join(all_text)

    technical_terms = re.findall(r"\b[A-Z]{2,}\b", raw_text)
    technical_terms.extend(re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)+\b", raw_text))

    domain_patterns = {
        "technical": re.findall(r"\b(?:API|SDK|HTTP|JSON|XML|SQL|database|server|client|protocol)\b", combined_text),
        "business": re.findall(r"\b(?:revenue|profit|customer|market|strategy|analysis|report)\b", combined_text),
        "medical": re.findall(r"\b(?:patient|diagnosis|treatment|symptom|medication|therapy)\b", combined_text),
        "legal": re.findall(r"\b(?:contract|agreement|clause|liability|compliance|regulation)\b", combined_text),
        "financial": re.findall(r"\b(?:investment|portfolio|risk|return|asset|liability|equity)\b", combined_text),
    }

    words = re.findall(r"\b[a-zA-Z]{3,}\b", combined_text)
    word_freq = Counter(words)

    common_words = {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had", "her", "was", "one", "our",
        "out", "day", "get", "has", "him", "his", "how", "man", "new", "now", "old", "see", "two", "way",
        "who", "boy", "did", "its", "let", "put", "say", "she", "too", "use", "what", "when", "where",
        "will", "with", "have", "this", "that", "they", "from", "been", "said", "each", "which", "their",
        "time", "would", "there", "could", "other", "after", "first", "well", "water", "call",
        "oil", "sit", "find", "long", "down", "come", "made", "may", "part",
    }

    domain_terms = {
        word: freq for word, freq in word_freq.most_common(100)
        if word not in common_words and freq >= 3 and len(word) >= 4
    }

    domain_scores = {domain: len(terms) for domain, terms in domain_patterns.items()}
    dominant_domain = max(domain_scores.items(), key=lambda x: x[1])[0] if domain_scores else "general"

    return {
        "status": "success",
        "technical_terms": list(set(technical_terms))[:20],
        "domain_patterns": {domain: list(set(terms))[:10] for domain, terms in domain_patterns.items()},
        "high_frequency_terms": dict(list(domain_terms.items())[:20]),
        "dominant_domain": dominant_domain,
        "domain_confidence": round(domain_scores.get(dominant_domain, 0) / max(sum(domain_scores.values()), 1), 2),
        "terminology_density": round(len(domain_terms) / max(len(word_freq), 1), 4),
        "unique_terms_count": len(set(words)),
    }


def _analyze_answer_complexity(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze answer complexity patterns."""
    complexity_metrics = {"simple": 0, "moderate": 0, "complex": 0}
    answer_lengths: List[int] = []
    sentence_counts: List[int] = []
    word_counts: List[int] = []

    for pair in qa_pairs:
        answer = pair.get("answer", "")
        word_count = len(answer.split())
        sentence_count = len([s for s in answer.split(".") if s.strip()])

        answer_lengths.append(len(answer))
        sentence_counts.append(sentence_count)
        word_counts.append(word_count)

        if word_count <= 20 and sentence_count <= 2:
            complexity_metrics["simple"] += 1
        elif word_count <= 100 and sentence_count <= 5:
            complexity_metrics["moderate"] += 1
        else:
            complexity_metrics["complex"] += 1

    total_answers = len(qa_pairs)
    avg_word_count = round(sum(word_counts) / max(total_answers, 1), 2)
    avg_sentence_count = round(sum(sentence_counts) / max(total_answers, 1), 2)
    avg_answer_length = round(sum(answer_lengths) / max(total_answers, 1), 2)

    complexity_percentages = {
        level: round((count / total_answers * 100), 2) if total_answers > 0 else 0.0
        for level, count in complexity_metrics.items()
    }

    if complexity_percentages["complex"] > 50:
        overall_complexity = "complex"
    elif complexity_percentages["moderate"] > 50:
        overall_complexity = "moderate"
    else:
        overall_complexity = "simple"

    return {
        "status": "success",
        "complexity_distribution": complexity_metrics,
        "complexity_percentages": complexity_percentages,
        "overall_complexity": overall_complexity,
        "average_metrics": {
            "avg_word_count": avg_word_count,
            "avg_sentence_count": avg_sentence_count,
            "avg_answer_length": avg_answer_length,
        },
        "recommendations": _generate_complexity_recommendations(overall_complexity, avg_word_count),
    }


def _generate_complexity_recommendations(overall_complexity: str, avg_word_count: float) -> List[str]:
    """Generate recommendations based on answer complexity."""
    recommendations: List[str] = []
    if overall_complexity == "complex":
        recommendations.extend([
            "Use larger chunk sizes (1024-2048 tokens) to capture complete context",
            "Increase chunk overlap (20-30%) for better context preservation",
            "Consider higher retrieval K values (10-15) for comprehensive answers",
        ])
    elif overall_complexity == "simple":
        recommendations.extend([
            "Smaller chunk sizes (256-512 tokens) may be sufficient",
            "Lower retrieval K values (3-7) should provide adequate context",
            "Focus on precision over recall in retrieval",
        ])
    else:
        recommendations.extend([
            "Standard chunk sizes (512-1024 tokens) are appropriate",
            "Moderate retrieval K values (5-10) should work well",
            "Balance precision and recall in retrieval optimization",
        ])
    if avg_word_count > 100:
        recommendations.append("Consider answer length in evaluation metrics")
    return recommendations


def _analyze_question_length_distribution(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze question length distribution."""
    char_lengths = [len(pair.get("question", "")) for pair in qa_pairs]
    word_counts = [len(pair.get("question", "").split()) for pair in qa_pairs]
    return _calculate_length_statistics(char_lengths, word_counts, "question")


def _analyze_answer_length_distribution(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze answer length distribution."""
    char_lengths = [len(pair.get("answer", "")) for pair in qa_pairs]
    word_counts = [len(pair.get("answer", "").split()) for pair in qa_pairs]
    return _calculate_length_statistics(char_lengths, word_counts, "answer")


def _calculate_length_statistics(char_lengths: List[int], word_counts: List[int], content_type: str) -> Dict[str, Any]:
    """Calculate length statistics."""
    if not char_lengths:
        return {"status": "failed", "error": f"No {content_type} data to analyze"}

    def percentile(data: List[int], p: int) -> int:
        index = int(len(data) * p / 100)
        return data[min(index, len(data) - 1)]

    sorted_chars = sorted(char_lengths)
    sorted_words = sorted(word_counts)

    char_pcts = {"25th": percentile(sorted_chars, 25), "50th": percentile(sorted_chars, 50), "75th": percentile(sorted_chars, 75), "90th": percentile(sorted_chars, 90)}
    word_pcts = {"25th": percentile(sorted_words, 25), "50th": percentile(sorted_words, 50), "75th": percentile(sorted_words, 75), "90th": percentile(sorted_words, 90)}

    length_categories = {"short": 0, "medium": 0, "long": 0}
    for length in char_lengths:
        if length <= char_pcts["25th"]:
            length_categories["short"] += 1
        elif length <= char_pcts["75th"]:
            length_categories["medium"] += 1
        else:
            length_categories["long"] += 1

    return {
        "status": "success",
        "content_type": content_type,
        "character_statistics": {"average": round(sum(char_lengths) / len(char_lengths), 2), "minimum": min(char_lengths), "maximum": max(char_lengths), "percentiles": char_pcts},
        "word_statistics": {"average": round(sum(word_counts) / len(word_counts), 2), "minimum": min(word_counts), "maximum": max(word_counts), "percentiles": word_pcts},
        "length_distribution": length_categories,
        "total_items": len(char_lengths),
    }


def _generate_overall_summary(analysis_results: Dict[str, Any], qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate overall analysis summary."""
    summary: Dict[str, Any] = {
        "total_qa_pairs": len(qa_pairs),
        "analyses_completed": len([r for r in analysis_results.values() if r.get("status") == "success"]),
        "analyses_failed": len([r for r in analysis_results.values() if r.get("status") == "failed"]),
        "key_findings": [],
        "recommendations": [],
    }

    if "question_type_classification" in analysis_results:
        qt = analysis_results["question_type_classification"]
        if qt.get("status") == "success":
            dominant = qt.get("dominant_types", [])
            if dominant:
                summary["key_findings"].append(f"Dominant question types: {', '.join(dominant)}")
            if qt.get("stratification_feasible", False):
                summary["key_findings"].append("Stratified splitting is feasible")
                summary["recommendations"].append("Use stratified splitting to maintain question type distribution")

    if "domain_terminology_extraction" in analysis_results:
        dt = analysis_results["domain_terminology_extraction"]
        if dt.get("status") == "success":
            dom = dt.get("dominant_domain", "general")
            summary["key_findings"].append(f"Dominant domain: {dom}")
            if dom != "general":
                summary["recommendations"].append(f"Consider {dom}-specific preprocessing and models")

    if "answer_complexity_analysis" in analysis_results:
        ac = analysis_results["answer_complexity_analysis"]
        if ac.get("status") == "success":
            summary["key_findings"].append(f"Answer complexity: {ac.get('overall_complexity', 'moderate')}")
            summary["recommendations"].extend(ac.get("recommendations", []))

    if not summary["recommendations"]:
        summary["recommendations"] = [
            "Standard RAG optimization approach is suitable",
            "Monitor evaluation metrics closely during optimization",
        ]

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# Private helpers — Hyperparameter Recommendation
# ══════════════════════════════════════════════════════════════════════════════

def _generate_hyperparameter_ranges(
    document_analysis: Dict[str, Any],
    qa_analysis: Dict[str, Any],
    optimization_objectives: List[str],
) -> Dict[str, Any]:
    """Generate hyperparameter ranges based on analysis results."""
    doc_complexity = _extract_document_complexity(document_analysis)
    qa_complexity = _extract_qa_complexity(qa_analysis)
    answer_length = _extract_answer_length_characteristics(qa_analysis)
    question_types = _extract_question_type_distribution(qa_analysis)
    structured_content = _extract_structured_content_characteristics(document_analysis)

    hyperparameter_ranges = {
        "chunk_size": _recommend_chunk_size_range(doc_complexity, answer_length),
        "chunk_overlap": _recommend_chunk_overlap_range(doc_complexity, qa_complexity),
        "embedding_model": _recommend_embedding_models(doc_complexity, optimization_objectives),
        "distance_metric": _recommend_distance_metrics(doc_complexity),
        "retriever_k": _recommend_retriever_k_range(qa_complexity, answer_length),
        "return_metadata": [True, False],
        "return_distance": [True, False],
        "generator_model": _recommend_generator_models(qa_complexity, optimization_objectives),
        "temperature": _recommend_temperature_range(qa_complexity, question_types, structured_content),
        "max_tokens": _recommend_max_tokens_range(answer_length),
        "mmr_lambda": _recommend_mmr_lambda_range(qa_complexity),
        "metadata_filters": _recommend_metadata_filters(document_analysis),
        "parameter_categories": {
            "ingestion_dependent": ["chunk_size", "chunk_overlap", "embedding_model", "distance_metric"],
            "runtime_only": ["retriever_k", "return_metadata", "return_distance", "mmr_lambda"],
            "generation_focused": ["generator_model", "temperature", "max_tokens"],
            "advanced_tuning": ["metadata_filters"],
        },
    }
    return hyperparameter_ranges


def _create_optimization_strategy(hyperparameter_ranges: Dict[str, Any], target_accuracy: float) -> Dict[str, Any]:
    """Create optimization strategy based on hyperparameter ranges."""
    return {
        "optimization_approach": "bayesian_optimization",
        "parameter_sequencing": {
            "phase_1": {"name": "Runtime Parameter Optimization", "parameters": hyperparameter_ranges["parameter_categories"]["runtime_only"], "expected_experiments": 20},
            "phase_2": {"name": "Generation Parameter Tuning", "parameters": hyperparameter_ranges["parameter_categories"]["generation_focused"], "expected_experiments": 15},
            "phase_3": {"name": "Ingestion Parameter Optimization", "parameters": hyperparameter_ranges["parameter_categories"]["ingestion_dependent"], "expected_experiments": 25},
            "phase_4": {"name": "Advanced Fine-tuning", "parameters": hyperparameter_ranges["parameter_categories"]["advanced_tuning"], "expected_experiments": 10},
        },
        "early_stopping": {"enabled": True, "patience": 10, "min_improvement": 0.01, "accuracy_threshold": target_accuracy},
        "parallel_execution": {"enabled": True, "max_concurrent_runtime_experiments": 3, "max_concurrent_ingestion_experiments": 1},
    }


def _extract_document_complexity(document_analysis: Dict[str, Any]) -> str:
    complexity_dist = document_analysis.get("aggregated_results", {}).get("complexity_distribution", {})
    if complexity_dist.get("complex", 0) > complexity_dist.get("simple", 0):
        return "complex"
    elif complexity_dist.get("simple", 0) > complexity_dist.get("moderate", 0):
        return "simple"
    return "moderate"


def _extract_qa_complexity(qa_analysis: Dict[str, Any]) -> str:
    ac = qa_analysis.get("answer_complexity_analysis", {})
    if ac.get("status") == "success":
        return ac.get("overall_complexity", "moderate")
    return "moderate"


def _extract_answer_length_characteristics(qa_analysis: Dict[str, Any]) -> str:
    ald = qa_analysis.get("answer_length_distribution", {})
    if ald.get("status") == "success":
        avg = ald.get("word_statistics", {}).get("average", 50)
        if avg > 100:
            return "long"
        elif avg < 30:
            return "short"
    return "medium"


def _extract_question_type_distribution(qa_analysis: Dict[str, Any]) -> Dict[str, float]:
    qt = qa_analysis.get("question_type_classification", {})
    if qt.get("status") == "success":
        return qt.get("question_type_percentages", {})
    return {}


def _extract_structured_content_characteristics(document_analysis: Dict[str, Any]) -> Dict[str, Any]:
    summary = document_analysis.get("aggregated_results", {}).get("structured_content_summary", {})
    return {
        "docs_with_tables": summary.get("docs_with_tables", 0),
        "docs_with_code_blocks": summary.get("docs_with_code_blocks", 0),
        "any_code_is_primary_content": summary.get("any_code_is_primary_content", False),
        "max_table_size": summary.get("max_table_size", "none"),
        "dominant_table_content_type": summary.get("dominant_table_content_type", "none"),
    }


def _priors_range(tunable: str, default: List[int]) -> List[int]:
    """Return the ``[lo, hi]`` search-space bound for a tunable from config.json agent_priors.

    The consolidated ``config.json["agent_priors"]`` is the single source of the
    tuning space; the recommender bands are clamped within it. Falls back to ``default`` if the
    tunable or its range is absent.

    Args:
        tunable: Hyperparameter name (e.g., "retriever_k").
        default: Fallback ``[lo, hi]`` if the source config lacks the tunable.

    Returns:
        The ``[lo, hi]`` bound.
    """
    for hyperparameter in get_agent_priors().get("hyperparameters", []):
        if hyperparameter.get("name") == tunable and "range" in hyperparameter:
            return hyperparameter["range"]
    return default


def _clamp_band(band: List[int], bounds: List[int]) -> List[int]:
    """Clamp a ``[lo, hi]`` band within the source-config ``[lo, hi]`` bounds.

    Args:
        band: The recommended ``[lo, hi]`` (order-insensitive; min/max taken).
        bounds: The source-config ``[bound_lo, bound_hi]``.

    Returns:
        A ``[lo, hi]`` fully inside ``bounds`` (never emits outside it).
    """
    bound_lo, bound_hi = bounds[0], bounds[1]
    lo = max(bound_lo, min(min(band), bound_hi))
    hi = max(bound_lo, min(max(band), bound_hi))
    return [lo, hi]


def _recommend_chunk_size_range(doc_complexity: str, answer_length: str) -> List[int]:
    """Recommend a per-corpus ``[lo, hi]`` chunk-size band, clamped within agent_priors.

    Returns a ``[lo, hi]`` bound (not a discrete candidate list): a genuinely narrower band
    keyed on document complexity and answer length, clamped within the ``chunk_size_tokens``
    search space. The clamp is what prevents the former long-answer ``[2048, 3072, 4096]`` from
    exceeding the source-config ceiling of 2048.

    Args:
        doc_complexity: "simple" | "moderate" | "complex".
        answer_length: "short" | "medium" | "long".

    Returns:
        A ``[lo, hi]`` band within the ``chunk_size_tokens`` agent_priors range.
    """
    base_ranges = {"simple": [256, 768], "moderate": [512, 1536], "complex": [1024, 2048]}
    lo, hi = base_ranges.get(doc_complexity, base_ranges["moderate"])
    if answer_length == "long":
        lo, hi = lo * 2, hi * 2
    elif answer_length == "short":
        lo, hi = max(128, lo // 2), max(128, hi // 2)
    return _clamp_band([lo, hi], _priors_range("chunk_size_tokens", [128, 2048]))


def _recommend_chunk_overlap_range(doc_complexity: str, qa_complexity: str) -> List[float]:
    if doc_complexity == "complex" or qa_complexity == "complex":
        return [0.1, 0.2, 0.3]
    elif doc_complexity == "simple" and qa_complexity == "simple":
        return [0.0, 0.1, 0.2]
    return [0.1, 0.2]


def _recommend_embedding_models(doc_complexity: str, optimization_objectives: List[str]) -> List[str]:
    models = ["amazon.titan-embed-text-v2:0"]
    if "accuracy" in optimization_objectives:
        models.extend(["cohere.embed-english-v3", "amazon.titan-embed-text-v1"])
    if doc_complexity == "complex":
        models.append("cohere.embed-multilingual-v3")
    return list(set(models))


def _recommend_distance_metrics(doc_complexity: str) -> List[str]:
    metrics = ["cosine"]
    if doc_complexity in ("moderate", "complex"):
        metrics.append("euclidean")
    return metrics


def _recommend_retriever_k_range(qa_complexity: str, answer_length: str) -> List[int]:
    """Recommend a per-corpus ``[lo, hi]`` retriever_k band, clamped within agent_priors.

    Returns a ``[lo, hi]`` bound (not a discrete candidate list): a narrower band keyed on QA
    complexity and answer length, clamped within the ``retriever_k`` search space.

    Args:
        qa_complexity: "simple" | "moderate" | "complex".
        answer_length: "short" | "medium" | "long".

    Returns:
        A ``[lo, hi]`` band within the ``retriever_k`` agent_priors range.
    """
    lo, hi = 5, 15
    if qa_complexity == "complex" or answer_length == "long":
        hi = 25
    elif qa_complexity == "simple" and answer_length == "short":
        lo, hi = 3, 7
    return _clamp_band([lo, hi], _priors_range("retriever_k", [1, 50]))


def _recommend_generator_models(qa_complexity: str, optimization_objectives: List[str]) -> List[str]:
    models = ["claude-haiku-v4.5"]
    if "accuracy" in optimization_objectives:
        models.extend(["claude-sonnet-v4.5", "claude-sonnet-v4.6"])
    if qa_complexity == "complex":
        models.append("claude-sonnet-v4.5")
    return list(set(models))


def _recommend_temperature_range(qa_complexity: str, question_types: Dict[str, float], structured_content: Optional[Dict[str, Any]] = None) -> List[float]:
    if structured_content and structured_content.get("any_code_is_primary_content", False):
        return [0.0, 0.1]
    base_range = [0.1, 0.3, 0.7]
    if question_types.get("factual", 0) > 50:
        base_range = [0.0, 0.1, 0.3]
    elif question_types.get("analytical", 0) > 30:
        base_range = [0.3, 0.5, 0.7, 0.9]
    return base_range


def _recommend_max_tokens_range(answer_length: str) -> List[int]:
    ranges = {"short": [256, 512], "medium": [512, 1024], "long": [1024, 2048]}
    return ranges.get(answer_length, ranges["medium"])


def _recommend_mmr_lambda_range(qa_complexity: str) -> List[float]:
    if qa_complexity == "complex":
        return [0.3, 0.5, 0.7]
    return [0.5, 0.7]


def _recommend_metadata_filters(document_analysis: Dict[str, Any]) -> List[Optional[Dict[str, Any]]]:
    filters: List[Optional[Dict[str, Any]]] = [None]
    doc_types = document_analysis.get("aggregated_results", {}).get("document_types", {})
    if len(doc_types) > 1:
        filters.append({"document_type": "primary"})
    return filters


def _calculate_recommendation_confidence(document_analysis: Dict[str, Any], qa_analysis: Dict[str, Any]) -> str:
    doc_success = document_analysis.get("successful_analyses", 0) > 0
    qa_success = qa_analysis.get("analysis_results", {})
    successful_qa = sum(
        1 for a in qa_success.values()
        if isinstance(a, dict) and a.get("status") == "success"
    )
    if doc_success and successful_qa >= 3:
        return "high"
    elif doc_success or successful_qa >= 2:
        return "medium"
    return "low"
