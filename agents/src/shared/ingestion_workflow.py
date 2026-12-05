"""ingestion_workflow.py - Deterministic Bedrock KB Ingestion Workflow."""

import hashlib
import json
import os
import time
from logging import Logger
from typing import Any, Dict, List, Optional

from ds_agent.utils.aws import (
    get_boto3_client_config,
    get_boto3_session,
    get_iso_timestamp,
    get_logger,
)
from shared.config import DSConfig


# ============================================================================
# Custom Exceptions
# ============================================================================


class IngestionWorkflowError(Exception):
    """Base exception for ingestion workflow errors."""


class ConnectivityError(IngestionWorkflowError):
    """Raised when service connectivity validation fails."""


class IngestionError(IngestionWorkflowError):
    """Raised when KB creation, data source creation, or sync fails."""


class ValidationError(IngestionWorkflowError):
    """Raised when input parameters fail validation."""


class ConfigurationError(IngestionWorkflowError):
    """Raised when DSConfig is invalid or incomplete."""



class BedrockKBIngestionWorkflow:
    """
    Deterministic workflow for Bedrock Knowledge Base lifecycle management.

    Manages KB creation, data source configuration, ingestion sync,
    status monitoring, reuse logic, and cleanup. Called directly by
    EDA Agent as a Python method call.
    """

    DEFAULT_POLL_INTERVAL_SECONDS: int = 30
    DEFAULT_TIMEOUT_MINUTES: int = 60
    POLL_LOG_INTERVAL: int = 5
    KB_NAME_PREFIX: str = "autorag"
    REGISTRY_FILENAME: str = "kb_registry.json"
    TEST_QUERY: str = "Summarize the main topics in this document collection"

    logger: Logger = None
    config: DSConfig = None
    session_id: str = None
    connectivity_validated: bool = False
    kb_registry: Dict[str, Any] = None

    def __init__(self, config: DSConfig, session_id: str) -> None:
        """
        Initialize Ingestion Workflow.

        Args:
            config: DS Agent configuration containing Bedrock KB settings
            session_id: Unique session identifier for KB naming and registry
        """
        self.logger = get_logger(f"{__name__}.BedrockKBIngestionWorkflow")
        self.config = config
        self.session_id = session_id
        self.connectivity_validated = False

        # Load workflow-specific config
        self.workflow_config = config.get_ingestion_workflow_config()
        self.kb_config = config.get_bedrock_kb_config()

        # Initialize boto3 clients
        session = get_boto3_session()
        client_config = get_boto3_client_config()
        self.bedrock_agent_client = session.client(
            "bedrock-agent", config=client_config
        )
        self.bedrock_runtime_client = session.client(
            "bedrock-agent-runtime", config=client_config
        )
        self.s3_client = session.client("s3", config=client_config)

        # Load KB registry from S3
        self.kb_registry = self._load_registry()

        self.logger.debug(
            "BedrockKBIngestionWorkflow initialized for session: %s",
            session_id,
        )

    # ── Public Entry Points ──────────────────────────────────────

    def start_ingestion(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fire-and-return: create KB + data source + start sync, return immediately.

        Args:
            config: Ingestion hyperparameters containing chunking_strategy,
                    embedding_model, and strategy-specific params

        Returns:
            Dict with kb_id, data_source_id, ingestion_job_id, reused, ingestion_config
        """
        self.logger.info("Starting ingestion with config: %s", json.dumps(config))

        # Validate connectivity on first call
        if not self.connectivity_validated:
            self._validate_connectivity()

        # Check for reuse
        reuse_result = self._check_reuse(config=config)
        if reuse_result and not reuse_result.get("needs_resync"):
            # Validate KB still exists before reusing
            kb_id = reuse_result["kb_id"]
            try:
                kb_resp = self.bedrock_agent_client.get_knowledge_base(knowledgeBaseId=kb_id)
                kb_status = kb_resp.get("knowledgeBase", {}).get("status", "")
                if kb_status in ("ACTIVE", "CREATING"):
                    self.logger.info("Reusing existing KB: %s", kb_id)
                    return {
                        "kb_id": kb_id,
                        "data_source_id": reuse_result["data_source_id"],
                        "ingestion_job_id": None,
                        "reused": True,
                        "ingestion_config": config,
                    }
                else:
                    self.logger.warning(
                        "KB %s exists but status is %s — removing from registry, creating new",
                        kb_id, kb_status,
                    )
                    self._remove_from_registry(kb_id)
                    reuse_result = None
            except Exception as e:
                if "ResourceNotFoundException" in str(e) or "not found" in str(e).lower():
                    self.logger.warning(
                        "KB %s no longer exists — removing from registry, creating new", kb_id
                    )
                    self._remove_from_registry(kb_id)
                    reuse_result = None
                else:
                    raise

        # Create new KB or resync existing
        if reuse_result and reuse_result.get("needs_resync"):
            kb_id = reuse_result["kb_id"]
            data_source_id = reuse_result["data_source_id"]
            self.logger.info("Re-syncing existing KB: %s", kb_id)
        else:
            kb_id = self._create_knowledge_base(embedding_model=config["embedding_model"])
            self._wait_for_kb_active(kb_id=kb_id)
            data_source_id = self._create_data_source(
                kb_id=kb_id, chunking_config=config
            )

        # Start ingestion job
        ingestion_job_id = self._start_ingestion_job(
            kb_id=kb_id, data_source_id=data_source_id
        )

        # Register in KB registry
        fingerprint = self._compute_config_fingerprint(config=config)
        self._register_kb(
            kb_id=kb_id,
            data_source_id=data_source_id,
            config=config,
            fingerprint=fingerprint,
            status="IN_PROGRESS",
        )

        return {
            "kb_id": kb_id,
            "data_source_id": data_source_id,
            "ingestion_job_id": ingestion_job_id,
            "reused": False,
            "ingestion_config": config,
        }

    def wait_for_ingestion(
        self,
        kb_id: str,
        data_source_id: str,
        ingestion_job_id: str,
        timeout_minutes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Block until ingestion job completes or times out.

        Args:
            kb_id: Knowledge Base ID
            data_source_id: Data Source ID
            ingestion_job_id: Ingestion Job ID to monitor
            timeout_minutes: Max wait time

        Returns:
            Dict with status, documents_processed, ingestion_duration_seconds,
            retrieval_validated, test_retrieval_result_count

        Raises:
            IngestionError: If ingestion job fails
            TimeoutError: If timeout exceeded
        """
        timeout = timeout_minutes or self.workflow_config.get(
            "timeout_minutes", self.DEFAULT_TIMEOUT_MINUTES
        )

        poll_result = self._poll_ingestion_status(
            kb_id=kb_id,
            data_source_id=data_source_id,
            ingestion_job_id=ingestion_job_id,
            timeout_minutes=timeout,
        )

        # Validate retrieval
        retrieval_result = self._validate_retrieval(kb_id=kb_id)

        # Update registry
        self._update_registry_status(
            kb_id=kb_id,
            status=poll_result["status"],
            documents_processed=poll_result.get("documents_processed", 0),
            duration=poll_result.get("duration_seconds", 0),
            retrieval_validated=retrieval_result.get("retrieval_validated", False),
        )

        return {
            "status": poll_result["status"],
            "documents_processed": poll_result.get("documents_processed", 0),
            "documents_indexed": poll_result.get("documents_indexed", 0),
            "ingestion_duration_seconds": poll_result.get("duration_seconds", 0),
            "retrieval_validated": retrieval_result.get("retrieval_validated", False),
            "test_retrieval_result_count": retrieval_result.get("result_count", 0),
        }

    def run_full_ingestion(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Synchronous: full pipeline from reuse check to retrieval validation.

        Args:
            config: Ingestion hyperparameters

        Returns:
            Dict with success, kb_id, data_source_id, ingestion_job_id,
            reused, ingestion_config, and timing details
        """
        timestamps = {"start": get_iso_timestamp()}

        start_result = self.start_ingestion(config=config)
        timestamps["ingestion_started"] = get_iso_timestamp()

        if start_result["reused"]:
            timestamps["end"] = get_iso_timestamp()
            return {
                "success": True,
                "reused": True,
                **start_result,
                "ingestion_duration_seconds": 0,
                "documents_processed": 0,
                "retrieval_validated": True,
                "timestamps": timestamps,
            }

        # Wait for completion
        wait_result = self.wait_for_ingestion(
            kb_id=start_result["kb_id"],
            data_source_id=start_result["data_source_id"],
            ingestion_job_id=start_result["ingestion_job_id"],
        )
        timestamps["end"] = get_iso_timestamp()

        return {
            "success": wait_result["status"] == "COMPLETE",
            **start_result,
            **wait_result,
            "timestamps": timestamps,
        }

    def list_knowledge_bases(self) -> List[Dict[str, Any]]:
        """List all KBs in the registry for this session.

        Returns:
            List of KB entries from the registry
        """
        kbs = self.kb_registry.get("knowledge_bases", {})
        return list(kbs.values())

    def describe_knowledge_base(self, kb_id: str) -> Dict[str, Any]:
        """Get detailed KB info from Bedrock API + registry.

        Args:
            kb_id: Knowledge Base ID

        Returns:
            Dict with full KB details
        """
        try:
            response = self.bedrock_agent_client.get_knowledge_base(
                knowledgeBaseId=kb_id
            )
            kb_info = response.get("knowledgeBase", {})

            # Merge with registry data
            registry_entry = self.kb_registry.get("knowledge_bases", {}).get(
                kb_id, {}
            )

            return {
                "kb_id": kb_id,
                "name": kb_info.get("name"),
                "status": kb_info.get("status"),
                "registry_data": registry_entry,
                "timestamp": get_iso_timestamp(),
            }
        except Exception as e:
            self.logger.error("Failed to describe KB %s: %s", kb_id, str(e))
            raise IngestionError(f"Failed to describe KB: {e}") from e

    def cleanup_non_winning_kbs(self, winning_kb_id: str) -> Dict[str, Any]:
        """Delete all non-winning KBs to minimize ongoing costs.

        Args:
            winning_kb_id: KB ID to keep

        Returns:
            Dict with total_kbs_deleted, total_kbs_failed, winning_kb_id, failed_kb_ids
        """
        self.logger.info("Cleaning up non-winning KBs, keeping: %s", winning_kb_id)
        kbs = self.kb_registry.get("knowledge_bases", {})
        deleted = 0
        failed = 0
        failed_ids = []

        for kb_id in list(kbs.keys()):
            if kb_id == winning_kb_id:
                continue

            try:
                kb_entry = kbs[kb_id]
                # Delete data sources first
                ds_id = kb_entry.get("data_source_id")
                if ds_id:
                    try:
                        self.bedrock_agent_client.delete_data_source(
                            knowledgeBaseId=kb_id, dataSourceId=ds_id
                        )
                    except Exception as ds_err:
                        self.logger.warning(
                            "Failed to delete DS %s: %s", ds_id, str(ds_err)
                        )

                # Delete KB
                self.bedrock_agent_client.delete_knowledge_base(
                    knowledgeBaseId=kb_id
                )
                del kbs[kb_id]
                deleted += 1
                self.logger.info(
                    "Deleted KB: %s (%s)", kb_id, kb_entry.get("name", "")
                )
            except Exception as e:
                self.logger.warning("Failed to delete KB %s: %s", kb_id, str(e))
                failed += 1
                failed_ids.append(kb_id)

        self._save_registry()

        return {
            "total_kbs_deleted": deleted,
            "total_kbs_failed": failed,
            "winning_kb_id": winning_kb_id,
            "failed_kb_ids": failed_ids,
        }


    # ── Internal Methods ─────────────────────────────────────────

    def _validate_connectivity(self) -> None:
        """Validate Bedrock KB service access, IAM role, and S3 source.

        Raises:
            ConnectivityError: If any check fails
        """
        self.logger.info("Validating Bedrock KB connectivity")
        errors = []

        # Check bedrock-agent API access
        try:
            self.bedrock_agent_client.list_knowledge_bases(maxResults=1)
        except Exception as e:
            errors.append(f"bedrock-agent API access failed: {e}")

        # Check S3 source bucket
        s3_bucket = self.kb_config.get("s3_bucket", "")
        s3_prefix = self.kb_config.get("s3_prefix", "")
        if s3_bucket:
            try:
                response = self.s3_client.list_objects_v2(
                    Bucket=s3_bucket, Prefix=s3_prefix, MaxKeys=1
                )
                if response.get("KeyCount", 0) == 0:
                    errors.append(
                        f"No objects found at s3://{s3_bucket}/{s3_prefix}"
                    )
            except Exception as e:
                errors.append(f"S3 source access failed: {e}")

        if errors:
            error_msg = "; ".join(errors)
            self.logger.error("Connectivity validation failed: %s", error_msg)
            raise ConnectivityError(error_msg)

        self.connectivity_validated = True
        self.logger.info("Connectivity validation passed")

    def _check_reuse(self, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Check KB_Registry for existing KB matching config fingerprint.

        Args:
            config: Ingestion hyperparameters

        Returns:
            Existing KB entry if match found, None otherwise
        """
        fingerprint = self._compute_config_fingerprint(config=config)
        kbs = self.kb_registry.get("knowledge_bases", {})

        for kb_entry in kbs.values():
            if kb_entry.get("config_fingerprint") == fingerprint:
                status = kb_entry.get("status", "")
                if status == "COMPLETE":
                    return kb_entry
                if status == "FAILED":
                    return {**kb_entry, "needs_resync": True}

        return None

    def _create_knowledge_base(self, embedding_model: str) -> str:
        """Create a Bedrock KB with specified embedding model.

        Uses Aurora PostgreSQL (pgvector) as the vector store.

        Args:
            embedding_model: Bedrock embedding model ID

        Returns:
            kb_id string

        Raises:
            IngestionError: If creation fails
        """
        region = os.environ.get("AWS_REGION", "us-west-2")
        embedding_arn = (
            f"arn:aws:bedrock:{region}::foundation-model/{embedding_model}"
        )
        kb_name = self._build_kb_name(
            embedding_model=embedding_model,
            chunking_strategy="pending",
        )

        # Validate Aurora config
        aurora_resource_arn = self.kb_config.get("aurora_cluster_arn", "")
        aurora_credentials_secret_arn = self.kb_config.get("aurora_credentials_secret_arn", "")
        aurora_database_name = self.kb_config.get("aurora_database_name", "ds_agent")
        aurora_table_name = self.kb_config.get("aurora_table_name", "bedrock_integration.bedrock_kb_vectors")

        if not aurora_resource_arn or not aurora_credentials_secret_arn:
            raise ConfigurationError(
                "Aurora configuration required: BEDROCK_KB_AURORA_CLUSTER_ARN and "
                "BEDROCK_KB_AURORA_CREDENTIALS_SECRET_ARN must be set."
            )

        try:
            response = self.bedrock_agent_client.create_knowledge_base(
                name=kb_name,
                roleArn=self.kb_config.get("role_arn", ""),
                knowledgeBaseConfiguration={
                    "type": "VECTOR",
                    "vectorKnowledgeBaseConfiguration": {
                        "embeddingModelArn": embedding_arn,
                    },
                },
                storageConfiguration={
                    "type": "RDS",
                    "rdsConfiguration": {
                        "resourceArn": aurora_resource_arn,
                        "credentialsSecretArn": aurora_credentials_secret_arn,
                        "databaseName": aurora_database_name,
                        "tableName": aurora_table_name,
                        "fieldMapping": {
                            "primaryKeyField": "id",
                            "vectorField": "embedding",
                            "textField": "chunks",
                            "metadataField": "metadata",
                        },
                    },
                },
            )

            kb_id = response["knowledgeBase"]["knowledgeBaseId"]
            self.logger.info("Created KB: %s (id=%s, backend=aurora)", kb_name, kb_id)
            return kb_id

        except Exception as e:
            self.logger.error("KB creation failed: %s", str(e))
            raise IngestionError(f"KB creation failed: {e}") from e

    def _wait_for_kb_active(self, kb_id: str, timeout_seconds: int = 120) -> None:
        """Wait for KB status to become ACTIVE after creation.

        Args:
            kb_id: Knowledge Base ID
            timeout_seconds: Max wait time

        Raises:
            IngestionError: If KB does not become ACTIVE in time
        """
        import time
        start = time.time()
        while time.time() - start < timeout_seconds:
            response = self.bedrock_agent_client.get_knowledge_base(
                knowledgeBaseId=kb_id
            )
            status = response["knowledgeBase"]["status"]
            if status == "ACTIVE":
                self.logger.info("KB %s is ACTIVE", kb_id)
                return
            if status == "FAILED":
                raise IngestionError(f"KB {kb_id} entered FAILED status")
            self.logger.debug("KB %s status: %s, waiting...", kb_id, status)
            time.sleep(5)
        raise IngestionError(f"KB {kb_id} did not become ACTIVE within {timeout_seconds}s")

    def _create_data_source(
        self, kb_id: str, chunking_config: Dict[str, Any]
    ) -> str:
        """Create a data source within a KB with specified chunking config.

        Args:
            kb_id: Knowledge Base ID
            chunking_config: Dict with chunking_strategy and params

        Returns:
            data_source_id string

        Raises:
            IngestionError: If creation fails
        """
        s3_bucket = self.kb_config.get("s3_bucket", "")
        s3_prefix = self.kb_config.get("s3_prefix", "")

        # Build chunking configuration for API
        chunking_api_config = self._build_chunking_api_config(
            config=chunking_config
        )

        try:
            # Build S3 configuration — skip inclusionPrefixes if prefix is empty
            s3_config = {"bucketArn": f"arn:aws:s3:::{s3_bucket}"}
            if s3_prefix:
                s3_config["inclusionPrefixes"] = [s3_prefix]

            response = self.bedrock_agent_client.create_data_source(
                knowledgeBaseId=kb_id,
                name=f"ds-{self.session_id[:12]}",
                dataSourceConfiguration={
                    "type": "S3",
                    "s3Configuration": s3_config,
                },
                vectorIngestionConfiguration={
                    "chunkingConfiguration": chunking_api_config
                },
            )

            ds_id = response["dataSource"]["dataSourceId"]
            self.logger.info("Created data source: %s for KB: %s", ds_id, kb_id)
            return ds_id

        except Exception as e:
            self.logger.error("Data source creation failed: %s", str(e))
            raise IngestionError(f"Data source creation failed: {e}") from e

    def _start_ingestion_job(self, kb_id: str, data_source_id: str) -> str:
        """Trigger StartIngestionJob and return job ID.

        Args:
            kb_id: Knowledge Base ID
            data_source_id: Data Source ID

        Returns:
            ingestion_job_id string

        Raises:
            IngestionError: If start fails
        """
        try:
            response = self.bedrock_agent_client.start_ingestion_job(
                knowledgeBaseId=kb_id, dataSourceId=data_source_id
            )
            job_id = response["ingestionJob"]["ingestionJobId"]
            self.logger.info("Started ingestion job: %s", job_id)
            return job_id

        except Exception as e:
            self.logger.error("Start ingestion failed: %s", str(e))
            raise IngestionError(f"Start ingestion failed: {e}") from e

    def _poll_ingestion_status(
        self,
        kb_id: str,
        data_source_id: str,
        ingestion_job_id: str,
        timeout_minutes: int,
    ) -> Dict[str, Any]:
        """Poll GetIngestionJob at intervals until complete/failed/timeout.

        Args:
            kb_id: Knowledge Base ID
            data_source_id: Data Source ID
            ingestion_job_id: Ingestion Job ID
            timeout_minutes: Max polling duration

        Returns:
            Dict with status, documents_processed, duration_seconds

        Raises:
            IngestionError: If job fails
            TimeoutError: If timeout exceeded
        """
        poll_interval = self.workflow_config.get(
            "poll_interval_seconds", self.DEFAULT_POLL_INTERVAL_SECONDS
        )
        max_polls = (timeout_minutes * 60) // poll_interval
        start_time = time.time()

        last_poll_error: Optional[Exception] = None
        for poll_count in range(max_polls):
            last_poll_error = None
            try:
                response = self.bedrock_agent_client.get_ingestion_job(
                    knowledgeBaseId=kb_id,
                    dataSourceId=data_source_id,
                    ingestionJobId=ingestion_job_id,
                )
                job = response.get("ingestionJob", {})
                status = job.get("status", "")
                stats = job.get("statistics", {})

                if status == "COMPLETE":
                    duration = time.time() - start_time
                    self.logger.info(
                        "Ingestion completed in %.1f seconds", duration
                    )
                    return {
                        "status": "COMPLETE",
                        "documents_processed": stats.get(
                            "numberOfDocumentsScanned", 0
                        ),
                        # Actually-embedded docs (new + modified) — the exact embedding
                        # volume, without the scanned-not-embedded over-count.
                        "documents_indexed": (
                            stats.get("numberOfNewDocumentsIndexed", 0)
                            + stats.get("numberOfModifiedDocumentsIndexed", 0)
                        ),
                        "duration_seconds": duration,
                    }

                if status in ("FAILED", "STOPPED"):
                    reasons = job.get("failureReasons", [])
                    raise IngestionError(
                        f"Ingestion job {status}: {reasons}"
                    )

                # Log progress periodically
                if (poll_count + 1) % self.POLL_LOG_INTERVAL == 0:
                    elapsed = time.time() - start_time
                    self.logger.info(
                        "Ingestion in progress (%.0fs elapsed, %d docs scanned)",
                        elapsed,
                        stats.get("numberOfDocumentsScanned", 0),
                    )

            except IngestionError:
                raise
            except Exception as e:
                last_poll_error = e
                self.logger.warning("Poll error (will retry): %s", str(e))

            time.sleep(poll_interval)

        if last_poll_error is not None:
            # The final poll raised; re-raise it so its code reaches the classifier
            # instead of a generic TimeoutError.
            raise last_poll_error
        raise TimeoutError(
            f"Ingestion timed out after {timeout_minutes} minutes"
        )

    def _validate_retrieval(self, kb_id: str) -> Dict[str, Any]:
        """Test retrieval query to validate KB is returning results.

        Args:
            kb_id: Knowledge Base ID

        Returns:
            Dict with retrieval_validated and result_count. A genuine zero-result
            retrieval after every attempt returns retrieval_validated False.

        Raises:
            Exception: The final attempt's error, so its code reaches the classifier
                rather than being masked as a zero-result validation.
        """
        import time
        # Aurora pgvector index rebuild takes 5-10 min after ingestion reports COMPLETE.
        # The ingestion job reports COMPLETE when data is written to the table, but the
        # IVFFlat/HNSW index rebuild is async and can lag significantly for pgvector.
        # 15 attempts with 45s intervals = ~11 min total wait (covers observed 10 min lag).
        max_attempts = 15
        wait_seconds = 45
        for attempt in range(1, max_attempts + 1):
            try:
                response = self.bedrock_runtime_client.retrieve(
                    knowledgeBaseId=kb_id,
                    retrievalQuery={"text": self.TEST_QUERY},
                    retrievalConfiguration={
                        "vectorSearchConfiguration": {"numberOfResults": 5}
                    },
                )
                results = response.get("retrievalResults", [])
                if len(results) > 0:
                    return {
                        "retrieval_validated": True,
                        "result_count": len(results),
                    }

                if attempt < max_attempts:
                    self.logger.info(
                        "Retrieval returned 0 results for KB %s, retrying in %ds (attempt %d/%d)",
                        kb_id, wait_seconds, attempt, max_attempts,
                    )
                    time.sleep(wait_seconds)
                else:
                    self.logger.warning("Retrieval validation returned 0 results for KB: %s", kb_id)
                    return {
                        "retrieval_validated": False,
                        "result_count": 0,
                    }
            except Exception as e:
                self.logger.warning("Retrieval validation failed: %s", str(e))
                if attempt < max_attempts:
                    time.sleep(wait_seconds)
                else:
                    raise  # the final attempt's error, not a masked "0 results"
        return {"retrieval_validated": False, "result_count": 0}

    # to_ingestion_config() supplies every key read below except hierarchical_overlap_tokens and
    # semantic_buffer_size, which have no ExperimentConfig field — so those two literals are the
    # only defaults still reachable, and they are hashed. Changing either invalidates KB reuse for
    # every matching registry entry, so change them only alongside a registry reset. The remaining
    # reads are subscripts on purpose: a missing key is a producer bug and should raise, not
    # silently substitute a second copy of a default that already lives on the model.
    def _compute_config_fingerprint(self, config: Dict[str, Any]) -> str:
        """Compute deterministic hash of ingestion config.

        Args:
            config: Ingestion hyperparameters

        Returns:
            SHA-256 hex digest string
        """
        normalized = {
            "embedding_model": config["embedding_model"],
            "chunking_strategy": config["chunking_strategy"],
            "s3_source_prefix": self.kb_config.get("s3_prefix", ""),
        }

        strategy = config["chunking_strategy"]
        if strategy == "FIXED_SIZE":
            normalized["max_tokens"] = config["chunk_size_tokens"]
            normalized["overlap_percentage"] = config["chunk_overlap_pct"]
        elif strategy == "HIERARCHICAL":
            normalized["parent_max_tokens"] = config["hierarchical_parent_tokens"]
            normalized["child_max_tokens"] = config["hierarchical_child_tokens"]
            normalized["overlap_tokens"] = config.get("hierarchical_overlap_tokens", 50)
        elif strategy == "SEMANTIC":
            normalized["max_tokens"] = config["semantic_max_tokens"]
            normalized["breakpoint_threshold"] = config["semantic_breakpoint_threshold"]
            normalized["buffer_size"] = config.get("semantic_buffer_size", 1)

        canonical = json.dumps(normalized, sort_keys=True)
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"

    def _build_chunking_api_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Build Bedrock API chunking configuration from hyperparameters.

        Args:
            config: Ingestion hyperparameters

        Returns:
            Dict matching Bedrock CreateDataSource chunkingConfiguration format
        """
        strategy = config["chunking_strategy"]

        if strategy == "NONE":
            return {"chunkingStrategy": "NONE"}

        if strategy == "FIXED_SIZE":
            return {
                "chunkingStrategy": "FIXED_SIZE",
                "fixedSizeChunkingConfiguration": {
                    "maxTokens": config["chunk_size_tokens"],
                    "overlapPercentage": config["chunk_overlap_pct"],
                },
            }

        if strategy == "HIERARCHICAL":
            return {
                "chunkingStrategy": "HIERARCHICAL",
                "hierarchicalChunkingConfiguration": {
                    "levelConfigurations": [
                        {"maxTokens": config["hierarchical_parent_tokens"]},
                        {"maxTokens": config["hierarchical_child_tokens"]},
                    ],
                    "overlapTokens": config.get("hierarchical_overlap_tokens", 50),
                },
            }

        if strategy == "SEMANTIC":
            return {
                "chunkingStrategy": "SEMANTIC",
                "semanticChunkingConfiguration": {
                    "maxTokens": config["semantic_max_tokens"],
                    "breakpointPercentileThreshold": config["semantic_breakpoint_threshold"],
                    "bufferSize": config.get("semantic_buffer_size", 1),
                },
            }

        return {"chunkingStrategy": "FIXED_SIZE", "fixedSizeChunkingConfiguration": {"maxTokens": 512, "overlapPercentage": 10}}

    def _build_kb_name(self, embedding_model: str, chunking_strategy: str) -> str:
        """Build KB name following naming convention.

        Args:
            embedding_model: Embedding model ID
            chunking_strategy: Chunking strategy name

        Returns:
            KB name string
        """
        embedding_short = embedding_model.split(".")[-1][:10]
        chunking_short = chunking_strategy.lower()[:8]
        timestamp = get_iso_timestamp().replace(":", "-").replace(".", "-")[:19]
        return f"{self.KB_NAME_PREFIX}-{self.session_id[:12]}-{embedding_short}-{chunking_short}-{timestamp}"

    def _register_kb(
        self,
        kb_id: str,
        data_source_id: str,
        config: Dict[str, Any],
        fingerprint: str,
        status: str,
    ) -> None:
        """Add or update a KB entry in the registry.

        Args:
            kb_id: Knowledge Base ID
            data_source_id: Data Source ID
            config: Ingestion hyperparameters
            fingerprint: Config fingerprint
            status: Current status
        """
        if "knowledge_bases" not in self.kb_registry:
            self.kb_registry["knowledge_bases"] = {}

        self.kb_registry["knowledge_bases"][kb_id] = {
            "kb_id": kb_id,
            "data_source_id": data_source_id,
            "embedding_model": config["embedding_model"],
            "chunking_strategy": config["chunking_strategy"],
            "chunking_params": config,
            "config_fingerprint": fingerprint,
            "status": status,
            "created_at": get_iso_timestamp(),
        }
        self.kb_registry["updated_at"] = get_iso_timestamp()
        self._save_registry()

    def _remove_from_registry(self, kb_id: str) -> None:
        """Remove a KB entry from the registry (e.g., when KB no longer exists).

        Args:
            kb_id: Knowledge Base ID to remove.
        """
        if "knowledge_bases" in self.kb_registry:
            if kb_id in self.kb_registry["knowledge_bases"]:
                del self.kb_registry["knowledge_bases"][kb_id]
                self.kb_registry["updated_at"] = get_iso_timestamp()
                self._save_registry()
                self.logger.info("Removed KB %s from registry", kb_id)

    def _update_registry_status(
        self,
        kb_id: str,
        status: str,
        documents_processed: int = 0,
        duration: float = 0,
        retrieval_validated: bool = False,
    ) -> None:
        """Update KB registry entry with completion status.

        Args:
            kb_id: Knowledge Base ID
            status: Final status
            documents_processed: Number of documents processed
            duration: Ingestion duration in seconds
            retrieval_validated: Whether retrieval was validated
        """
        kbs = self.kb_registry.get("knowledge_bases", {})
        if kb_id in kbs:
            kbs[kb_id]["status"] = status
            kbs[kb_id]["documents_processed"] = documents_processed
            kbs[kb_id]["ingestion_duration_seconds"] = duration
            kbs[kb_id]["retrieval_validated"] = retrieval_validated
            kbs[kb_id]["completed_at"] = get_iso_timestamp()
            self.kb_registry["updated_at"] = get_iso_timestamp()
            self._save_registry()

    def _load_registry(self) -> Dict[str, Any]:
        """Load KB_Registry from S3. Returns empty dict if not found.

        Returns:
            Registry dict
        """
        bucket = os.environ.get("DS_S3_BUCKET", "")
        if not bucket:
            return {"session_id": self.session_id, "knowledge_bases": {}}

        key = f"sessions/{self.session_id}/{self.REGISTRY_FILENAME}"
        try:
            response = self.s3_client.get_object(Bucket=bucket, Key=key)
            content = response["Body"].read().decode("utf-8")
            return json.loads(content)
        except Exception:
            self.logger.debug("No existing registry found, starting fresh")
            return {
                "session_id": self.session_id,
                "created_at": get_iso_timestamp(),
                "knowledge_bases": {},
            }

    def _save_registry(self) -> None:
        """Persist KB_Registry to S3."""
        bucket = os.environ.get("DS_S3_BUCKET", "")
        if not bucket:
            self.logger.warning("DS_S3_BUCKET not set, registry not persisted")
            return

        key = f"sessions/{self.session_id}/{self.REGISTRY_FILENAME}"
        try:
            self.s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=json.dumps(self.kb_registry, indent=2).encode("utf-8"),
                ContentType="application/json",
            )
        except Exception as e:
            self.logger.warning("Failed to save registry: %s", str(e))
