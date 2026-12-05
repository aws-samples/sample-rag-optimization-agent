"""Shared Pydantic data models for the DS Agent system.

ModelConfig, ExperimentConfig and SplitRecommendation are the single source of truth for model
properties, experiment configuration and split recommendations across all phases. Import from
here; never redefine these as loose dicts elsewhere.
"""

from typing import Any, ClassVar, Dict, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ModelConfig(BaseModel):
    """One resolved config.json ``llm`` entry: model identity plus its inference parameters.

    config.json is the single place a model's properties are declared, and each entry declares
    its own, so these are not module constants anywhere else. Build with :meth:`from_llm_entry`
    over ``DSConfig.get_llm_entry_for_model``. The defaults below apply only to an entry that
    omits the parameter, and they match what the recorded baseline runs sent.
    """

    # model_id / model_name would otherwise collide with pydantic's protected model_ namespace.
    model_config = ConfigDict(extra="ignore", protected_namespaces=())

    model_id: str = Field(description="Bedrock model id, e.g. 'us.anthropic.claude-sonnet-4-5-20250929-v1:0'.")
    model_name: str = Field(default="", description="config.json alias, e.g. 'claude-sonnet-v4.5'.")

    # ── Inference parameters (config.json llm[].parameters) ──

    max_tokens: int = Field(
        default=32000,
        gt=0,
        description="Converse inferenceConfig.maxTokens. Bedrock's own default is far smaller "
                    "and truncates answers mid-sentence, which reads as a quality regression.",
    )
    temperature: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Sent only when not None. None leaves Bedrock applying its own, which is "
                    "what the recorded baseline did, so None is the parity setting.",
    )
    thinking: Dict[str, Any] = Field(
        default_factory=lambda: {"type": "disabled"},
        description="Extended-thinking block, sent inside additionalModelRequestFields. "
                    "An empty dict sends none.",
    )

    #: The parameters ModelConfig owns. Anything else in an entry's block is not an inference knob.
    INFERENCE_PARAMETERS: ClassVar[Tuple[str, ...]] = ("max_tokens", "temperature", "thinking")

    @classmethod
    def from_llm_entry(cls, entry: Dict[str, Any]) -> "ModelConfig":
        """Resolve a ``DSConfig.get_llm_entry_for_model`` result into a ModelConfig.

        Only the parameters the entry actually declares are read, so an entry that omits one
        keeps this model's default rather than getting a value invented by the caller.
        """
        parameters = entry.get("parameters", {})
        return cls(
            model_id=entry["model_id"],
            model_name=entry.get("model_name", ""),
            **{k: parameters[k] for k in cls.INFERENCE_PARAMETERS if k in parameters},
        )

    def inference_config(self) -> Dict[str, Any]:
        """Return the Converse ``inferenceConfig`` block: generation limits only.

        Distinct from :meth:`model_request_fields`, which carries model-specific behaviour that
        the Converse API does not accept inside inferenceConfig.
        """
        config: Dict[str, Any] = {"maxTokens": self.max_tokens}
        if self.temperature is not None:
            config["temperature"] = self.temperature
        return config

    def model_request_fields(self) -> Dict[str, Any]:
        """Return the Converse ``additionalModelRequestFields`` block, empty when there is none."""
        return {"thinking": self.thinking} if self.thinking else {}


# Display label for the built-in prompt. Saved state and experiment history show it in place of an
# empty prompt, so a config rebuilt from either can carry it. It is never a prompt body.
DEFAULT_PROMPT_LABEL: str = "default"


class ExperimentConfig(BaseModel):
    """Configuration for a single RAG experiment.

    Produced by the EDA Agent (Phase 1), mutated by the Bayesian optimizer (Phase 3),
    consumed by the MaterializationOrchestrator (Phase 2) to build and evaluate a RAG chatbot.

    Fields are grouped by mutability cost:
    - Runtime fields (cheap to change between experiments — no KB rebuild needed)
    - Ingestion fields (expensive to change — requires new KB creation + data source sync)

    Extra fields (e.g., 'reasoning' from EDA Agent responses) are silently
    ignored during parsing so agent JSON can be passed directly.
    """

    model_config = ConfigDict(extra="ignore")

    # ── Runtime fields (cheap to change) ──────────────────────────

    generator_model: str = Field(
        description="model_name from the config.json llm array, e.g. 'claude-sonnet-v4.5'. "
                    "NOT the Bedrock model_id — look up model_id from config.json when needed."
    )
    # Seeds the sweep; it is not an inference default. See ModelConfig.inference_config.
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    prompt_template: str = Field(
        default="",
        description="Current prompt text. Starts empty (EDA Agent recommends one), "
                    "updated by DSPy optimization. The materialize pipeline reads this "
                    "to create the RAG chain's custom prompt.",
    )
    prompt_template_version: str = Field(default="v1")

    @field_validator("prompt_template", mode="before")
    @classmethod
    def _label_means_builtin_prompt(cls, value: Any) -> Any:
        """Map the display label (and None) back to "" so the built-in prompt serves."""
        if value is None or value == DEFAULT_PROMPT_LABEL:
            return ""
        return value
    persona: str = Field(
        default="",
        description="Fills the {persona} variable in the RAG system prompt. A role, as a short "
                    "noun phrase ('IT support assistant'), not a sentence describing the task. "
                    "The EDA Agent is asked for one in initial_build mode and may return nothing; "
                    "empty falls back to config.json rag.persona.",
    )
    retriever_k: int = Field(default=10, ge=1, le=50)
    search_type: str = Field(
        default="SEMANTIC",
        description="SEMANTIC or HYBRID",
    )

    # ── Ingestion fields (expensive to change — new KB required) ──

    chunking_strategy: str = Field(
        default="FIXED_SIZE",
        description="FIXED_SIZE, HIERARCHICAL, SEMANTIC, or NONE",
    )
    chunk_size_tokens: Optional[int] = Field(
        default=512,
        description="Max tokens per chunk. Used by FIXED_SIZE strategy.",
    )
    chunk_overlap_pct: Optional[int] = Field(
        default=10,
        ge=0,
        le=50,
        description="Overlap percentage between chunks. Used by FIXED_SIZE strategy.",
    )
    embedding_model: str = Field(
        default="amazon.titan-embed-text-v2:0",
        description="Bedrock embedding model ID.",
    )

    # ── Strategy-specific fields (only populated for their strategy) ──

    hierarchical_parent_tokens: Optional[int] = Field(
        default=None,
        description="Parent chunk max tokens. Only when chunking_strategy == HIERARCHICAL.",
    )
    hierarchical_child_tokens: Optional[int] = Field(
        default=None,
        description="Child chunk max tokens. Only when chunking_strategy == HIERARCHICAL.",
    )
    semantic_max_tokens: Optional[int] = Field(
        default=None,
        description="Max tokens per semantic chunk. Only when chunking_strategy == SEMANTIC.",
    )
    semantic_breakpoint_threshold: Optional[int] = Field(
        default=None,
        description="Breakpoint percentile threshold (80-95). Only when chunking_strategy == SEMANTIC.",
    )

    # ── Derived/convenience ──

    def needs_new_kb(self, baseline: "ExperimentConfig") -> bool:
        """Check if this config requires a new KB compared to a baseline.

        Compares ingestion fields only. If any differ, a new KB + data source
        sync is needed. Used by the optimizer to decide whether to reuse the
        existing KB or create a new one.

        Args:
            baseline: The ExperimentConfig to compare against.

        Returns:
            True if ingestion fields differ (new KB needed), False if only
            runtime fields changed (can reuse existing KB).
        """
        return self.to_ingestion_config() != baseline.to_ingestion_config()

    def to_ingestion_config(self) -> dict:
        """Extract ingestion-only fields for BedrockKBIngestionWorkflow.

        Returns dict matching the format expected by ingestion_workflow.start_ingestion().
        """
        config = {
            "embedding_model": self.embedding_model,
            "chunking_strategy": self.chunking_strategy,
        }
        if self.chunking_strategy == "FIXED_SIZE":
            config["chunk_size_tokens"] = self.chunk_size_tokens
            config["chunk_overlap_pct"] = self.chunk_overlap_pct
        elif self.chunking_strategy == "HIERARCHICAL":
            config["hierarchical_parent_tokens"] = self.hierarchical_parent_tokens or 2048
            config["hierarchical_child_tokens"] = self.hierarchical_child_tokens or 512
        elif self.chunking_strategy == "SEMANTIC":
            config["semantic_max_tokens"] = self.semantic_max_tokens or 512
            config["semantic_breakpoint_threshold"] = self.semantic_breakpoint_threshold or 90
        return config


class SplitRecommendation(BaseModel):
    """Output of EDA Agent split exploration mode.

    Consumed by the data splitting node in InitializationOrchestrator.
    """

    train_ratio: float = Field(default=0.6, ge=0.0, le=1.0)
    val_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    test_ratio: float = Field(default=0.2, ge=0.0, le=1.0)
    split_strategy: str = Field(
        default="random",
        description="'stratified' or 'random'",
    )
    stratification_field: Optional[str] = Field(
        default=None,
        description="Field to stratify by, e.g. 'question_type'. None for random split.",
    )
    reasoning: str = Field(
        default="",
        description="EDA Agent's reasoning for the recommendation.",
    )
    data_quality_assessment: dict = Field(default_factory=dict)
    document_analysis_summary: dict = Field(default_factory=dict)
    qa_dataset_path: str = Field(default="")
    raw_data_source: str = Field(default="")
