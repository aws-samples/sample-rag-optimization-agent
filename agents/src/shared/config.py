"""Unified configuration management for the DS Agent system."""

import json
import os
from logging import Logger
from pathlib import Path
from typing import Any, Dict

from ds_agent.utils.aws import get_aws_region_name, get_logger

# Sole fallback for the {persona} system-prompt variable when config.json has no rag block.
DEFAULT_PERSONA = "helpful"


class DSConfig:
    """
    Unified configuration management for DS Agent system.

    Reads config.json and the environment, and hands out the model, RAG and
    infrastructure settings the orchestrators need.
    """

    logger: Logger = get_logger(f"{__name__}.DSConfig")
    _config_data: Dict[str, Any] = None

    def __init__(self) -> None:
        """Initialize DS Agent configuration with environment validation."""
        self.logger.debug("Initializing DS Agent configuration")

        self._validate_environment()

        self.logger.debug("DS Agent configuration initialized successfully")

    @classmethod
    def _load_config_file(cls) -> Dict[str, Any]:
        """
        Load configuration from config.json file (singleton pattern).

        Returns:
            Dict containing configuration data
        """
        # Return cached config if already loaded
        if cls._config_data is not None:
            return cls._config_data

        try:
            # Determine config file path
            current_dir = Path(__file__).parent.parent
            config_path = current_dir / "config.json"

            # Check if config file exists, with fallbacks
            if not config_path.exists():
                import os

                # Try env var
                env_path = os.environ.get("DS_AGENT_CONFIG")
                if env_path and Path(env_path).exists():
                    config_path = Path(env_path)
                else:
                    # The only fallback is DS_AGENT_CONFIG. What stood here was one
                    # developer's absolute home directory, which resolves nowhere else and
                    # would have masked a missing config with a stale one on that machine.
                    cls.logger.warning(
                        "Config file not found at %s and DS_AGENT_CONFIG is unset or "
                        "points at a missing file, using empty configuration",
                        config_path,
                    )
                    cls._config_data = {}
                    return cls._config_data

            # Load config file (strip // comments, handling URLs in strings)
            with open(config_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
            cleaned_lines = []
            for line in lines:
                # Remove // comments that are not inside quoted strings
                result = []
                in_string = False
                i = 0
                while i < len(line):
                    ch = line[i]
                    if ch == '"' and (i == 0 or line[i - 1] != "\\"):
                        in_string = not in_string
                        result.append(ch)
                    elif (
                        ch == "/"
                        and not in_string
                        and i + 1 < len(line)
                        and line[i + 1] == "/"
                    ):
                        break
                    else:
                        result.append(ch)
                    i += 1
                cleaned_lines.append("".join(result))
            cls._config_data = json.loads("".join(cleaned_lines))

            cls.logger.debug("Loaded configuration from %s", config_path)
            return cls._config_data

        except json.JSONDecodeError as e:
            cls.logger.error("Failed to parse config.json: %s", str(e))
            cls._config_data = {}
            return cls._config_data
        except Exception as e:
            cls.logger.error("Error loading config file: %s", str(e))
            cls._config_data = {}
            return cls._config_data

    def _validate_environment(self) -> None:
        """Validate environment variables for DS Agent system.

        In local CLI mode, these are optional with sensible defaults.
        In ECS/container mode, they're required.
        """
        # Default region
        if not os.environ.get("AWS_REGION"):
            os.environ["AWS_REGION"] = "us-east-1"
            self.logger.debug("AWS_REGION defaulted to us-east-1")
        # Default S3 bucket — derived from account + region if not explicitly set
        if not os.environ.get("DS_S3_BUCKET"):
            self.logger.warning(
                "DS_S3_BUCKET not set — required for pipeline operation"
            )
        # Bedrock KB — all values must come from env vars (injected by Terraform or env.properties)
        if not os.environ.get("BEDROCK_KB_ROLE_ARN"):
            self.logger.warning("BEDROCK_KB_ROLE_ARN not set — KB creation will fail")
        if not os.environ.get("BEDROCK_KB_S3_BUCKET"):
            os.environ["BEDROCK_KB_S3_BUCKET"] = os.environ.get("DS_S3_BUCKET", "")
        if not os.environ.get("BEDROCK_KB_S3_PREFIX"):
            os.environ["BEDROCK_KB_S3_PREFIX"] = ""
        if not os.environ.get("BEDROCK_EVAL_ROLE_ARN"):
            self.logger.warning("BEDROCK_EVAL_ROLE_ARN not set — evaluation will fail")

        # Optional environment variables with defaults
        # NOTE: score_target and max_experiments now live on Context
        # (score_target=0.90, max_experiments=30)
        self.bedrock_eval_role_arn = os.environ.get("BEDROCK_EVAL_ROLE_ARN", "")
        self.bedrock_eval_judge_model = os.environ.get(
            "BEDROCK_EVAL_JUDGE_MODEL",
            "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        )
        self.optimization_train_subset_size = int(
            os.environ.get("DS_OPTIM_TRAIN_SUBSET", "100")
        )
        self.optimization_val_subset_size = int(
            os.environ.get("DS_OPTIM_VAL_SUBSET", "50")
        )

        # Observability substrate flags.
        # DS_METRICS_ENABLED is the master kill-switch: false makes every record*/checkpoint
        # a no-op. DS_METRICS_S3_PREFIX is the parent folder only (the write key is always
        # {prefix}/{session_id}/observability.json).
        self.metrics_enabled = (
            os.environ.get("DS_METRICS_ENABLED", "true").lower() != "false"
        )
        self.metrics_s3_prefix = os.environ.get("DS_METRICS_S3_PREFIX", "sessions")

        self.logger.debug("Environment validation completed")

    def get_bedrock_kb_config(self) -> Dict[str, Any]:
        """
        Get Bedrock Knowledge Base configuration for the Ingestion Workflow.

        Uses Aurora PostgreSQL (pgvector) as the vector store backend.

        Returns:
            Dict containing Bedrock KB configuration
        """
        return {
            # Required Bedrock KB settings
            "role_arn": os.environ.get("BEDROCK_KB_ROLE_ARN", ""),
            "s3_bucket": os.environ.get("BEDROCK_KB_S3_BUCKET", ""),
            "s3_prefix": os.environ.get("BEDROCK_KB_S3_PREFIX", ""),
            "region": os.environ.get("BEDROCK_KB_REGION", get_aws_region_name()),
            # Aurora PostgreSQL (pgvector) vector store configuration
            "aurora_cluster_arn": os.environ.get("BEDROCK_KB_AURORA_CLUSTER_ARN", ""),
            "aurora_credentials_secret_arn": os.environ.get(
                "BEDROCK_KB_AURORA_CREDENTIALS_SECRET_ARN", ""
            ),
            "aurora_database_name": os.environ.get(
                "BEDROCK_KB_AURORA_DATABASE_NAME", "ds_agent"
            ),
            "aurora_table_name": os.environ.get(
                "BEDROCK_KB_AURORA_TABLE_NAME", "bedrock_integration.bedrock_kb_vectors"
            ),
            # Ingestion polling settings
            "poll_interval_seconds": int(
                os.environ.get("BEDROCK_KB_POLL_INTERVAL", "30")
            ),
            "timeout_minutes": int(os.environ.get("BEDROCK_KB_TIMEOUT_MINUTES", "60")),
            "poll_log_interval": int(
                os.environ.get("BEDROCK_KB_POLL_LOG_INTERVAL", "5")
            ),
            # Default embedding model
            "default_embedding_model": os.environ.get(
                "BEDROCK_KB_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"
            ),
        }

    def get_split_agent_config(self) -> Dict[str, Any]:
        """
        Get Split Agent-specific configuration.

        Returns:
            Dict containing Split Agent configuration
        """
        return {
            "default_split_strategy": os.environ.get(
                "DS_DEFAULT_SPLIT_STRATEGY", "stratified"
            ),
            "default_train_ratio": 0.6,
            "default_val_ratio": 0.2,
            "default_test_ratio": 0.2,
            "default_n_sample_documents": int(
                os.environ.get("DS_DEFAULT_N_SAMPLE", "10")
            ),
            "default_sampling_method": "random",
            "min_records_for_split": 10,
            "min_records_for_stratification": 30,
            "critical_min_records": 5,
            "s3_bucket": os.environ.get("DS_S3_BUCKET", ""),
        }

    def get_eda_agent_config(self) -> Dict[str, Any]:
        """
        Get EDA Agent-specific configuration.

        Returns:
            Dict containing EDA Agent configuration
        """
        return {
            "analysis_timeout": int(os.environ.get("BEDROCK_ANALYSIS_TIMEOUT", "300")),
            "validation_threshold": 0.7,
            "default_chunk_size": 512,
            "default_chunk_overlap": 10,
            "default_chunking_strategy": "FIXED_SIZE",
            "default_embedding_model": os.environ.get(
                "BEDROCK_KB_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"
            ),
        }

    def get_bda_config(self) -> Dict[str, Any]:
        """
        Get Bedrock Data Automation configuration for the BDA Document Analyzer tool.

        Env vars follow the BDA reference spec patterns. The tool uses these to
        submit async BDA jobs, poll for completion, and extract results.

        Returns:
            Dict containing BDA configuration
        """
        return {
            # BDA project ARN — use public-default if not set
            "project_arn": os.environ.get("BDA_PROJECT_ARN", ""),
            # Data automation profile name (used to build profile ARN)
            "data_automation_profile": os.environ.get(
                "BDA_DATA_AUTOMATION_PROFILE", ""
            ),
            # Project stage for BDA job
            "project_stage": os.environ.get("BDA_PROJECT_STAGE", "LIVE"),
            # S3 bucket for BDA input/output staging (reuses the main DS bucket)
            "s3_bucket": os.environ.get("DS_S3_BUCKET", ""),
            # Polling configuration
            "max_wait_seconds": int(os.environ.get("BDA_MAX_WAIT_SECONDS", "600")),
            "poll_interval_seconds": int(
                os.environ.get("BDA_POLL_INTERVAL_SECONDS", "10")
            ),
            # Job status values
            "success_statuses": ["Success", "COMPLETED"],
            "failure_statuses": [
                "Failed",
                "FAILED",
                "ServiceError",
                "CLIENT_ERROR",
                "ClientError",
            ],
            # AWS region (for building ARNs). Resolved through the shared helper so every caller
            # agrees on one region instead of each reading the environment its own way.
            "region": get_aws_region_name(),
        }

    def get_ingestion_workflow_config(self) -> Dict[str, Any]:
        """
        Get Ingestion Workflow configuration (combines Bedrock KB config with workflow settings).

        Returns:
            Dict containing Ingestion Workflow configuration
        """
        kb_config = self.get_bedrock_kb_config()
        return {
            **kb_config,
            "s3_working_bucket": os.environ.get("DS_S3_BUCKET", ""),
        }

    def get_llm_entry_for_model(self, model_name: str) -> Dict[str, Any]:
        """
        Look up a model entry from config.json's llm array by model_name.

        Used by MaterializationOrchestrator to get the model_id and inference
        parameters for the RAG chain, and by DSPy/Bedrock Evaluations to get model_id.

        Args:
            model_name: The config.json model_name (e.g., 'claude-sonnet-v4.5')

        Returns:
            Dict with type, vendor_name, model_name, model_id, model_type and the
            entry's 'parameters' block. The parameters block is returned verbatim and
            is empty when the entry declares none, so a caller reading
            parameters.temperature gets None rather than a fabricated default.

        Raises:
            ValueError: If model_name not found in config.json llm array
        """
        config_data = self._load_config_file()
        llm_configs = config_data.get("llm", [])

        for llm in llm_configs:
            if llm.get("model_name") == model_name:
                # Normalize type field — config.json stores it as a list
                llm_type = llm.get("type", ["bedrock"])
                if isinstance(llm_type, list):
                    llm_type = llm_type[0]
                return {
                    "type": llm_type,
                    "vendor_name": llm.get("vendor_name", ""),
                    "model_name": model_name,
                    "model_id": llm.get("model_id", ""),
                    "model_type": llm.get("model_type", "text"),
                    "parameters": llm.get("parameters", {}),
                }

        raise ValueError(
            "Model '%s' not found in config.json llm array. "
            "Available models: %s"
            % (model_name, [l.get("model_name") for l in llm_configs])
        )

    def get_rag_config(self) -> Dict[str, Any]:
        """
        Return the top-level 'rag' block from config.json with defaults applied.

        Holds retrieval-and-generation values that are global to a run rather than
        per model or per experiment. Currently the 'persona' system-prompt variable.

        Returns:
            Dict with at least a 'persona' key. A missing 'rag' block yields
            DEFAULT_PERSONA rather than raising. It previously yielded "", which
            rendered an empty <persona></persona> element.
        """
        config_data = self._load_config_file()
        rag_config = config_data.get("rag", {})
        return {
            "persona": rag_config.get("persona") or DEFAULT_PERSONA,
        }

    def get_dspy_config(self) -> Dict[str, Any]:
        """Return the raw 'dspy' block from config.json, or {} when absent.

        Bakes in no defaults (unlike get_rag_config); the DSPy stage applies each
        knob's config-first / env-override / code-default fallback itself.
        """
        return self._load_config_file().get("dspy", {})
