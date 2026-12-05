"""EDAAgent — SingleTurnDSAgent for Phase 1 exploratory data analysis.

Two modes:
- split_exploration: Explore data, recommend splits (returns SplitRecommendation-like JSON)
- initial_build: Analyze training fold, produce initial ExperimentConfig

Two-pass typed output: structured_output_model does NOT compose with tool-calling
in a single pass. EDA uses a two-pass approach:
1. First pass: tool-calling loop (structured_output_model=None) — LLM calls tools,
   gathers findings, produces natural-language summary with embedded JSON.
2. Second pass: structured-output invocation (structured_output_model set) — a
   fresh Agent coerces the first-pass output into the typed Pydantic model.

After Phase 1 completes (split_exploration mode): writes eda_observations.md
to ctx.project_dir for user review and downstream phase injection.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from strands import Agent

from ds_agent.agents.base import SingleTurnDSAgent
from ds_agent.models import InitializationOutput
from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)

VALID_MODES = ("split_exploration", "initial_build")


@dataclass
class EDAAgent(SingleTurnDSAgent):
    """EDA Agent with dual mode: split_exploration and initial_build.

    Uses a two-pass approach for typed output:
    - Pass 1: tool-calling loop (no structured_output_model)
    - Pass 2: coercion into typed model (structured_output_model set, no tools)
    """

    mode: str = "split_exploration"
    metrics_role: str = "eda_agent"
    metrics_phase: str = "initialization"

    def __post_init__(self):
        if self.mode not in VALID_MODES:
            raise ValueError(
                f"Invalid mode '{self.mode}'. Must be one of: {VALID_MODES}"
            )

    def _role(self) -> str:
        return (
            "You are an expert data scientist analyzing RAG pipeline data. "
            "You systematically explore document structure, Q&A patterns, and "
            "data quality to inform chunking strategy and evaluation design."
        )

    def _task(self) -> str:
        if self.mode == "split_exploration":
            return (
                "Analyze the raw data and ground truth Q&A dataset to recommend a "
                "train/val/test split strategy.\n\n"
                "WORKFLOW:\n"
                "1. Use sampling_tool to sample documents from the raw data source.\n"
                "2. Use bda_document_analyzer_tool on the sampled document S3 URIs.\n"
                "3. Use qa_analyzer_tool on the ground truth Q&A dataset.\n"
                "4. Reason about stratification feasibility based on document types.\n"
                "5. Assess data quality from BDA results.\n"
                "6. Recommend split ratios (default 60/20/20) and strategy.\n"
                "7. Validate no overlapping documents between splits.\n"
                "8. Assemble the final JSON payload.\n\n"
                "FAIL-FAST: Stop immediately if <10 Q&A pairs, inaccessible S3 URIs, "
                "or poor quality (>20% empty answers)."
            )
        return (
            "Analyze the training fold to recommend initial RAG hyperparameters.\n\n"
            "WORKFLOW:\n"
            "1. Use sampling_tool to sample documents from training fold.\n"
            "2. Use bda_document_analyzer_tool to analyze document structure.\n"
            "3. Use qa_analyzer_tool to analyze training Q&A patterns.\n"
            "4. Use hyperparameter_recommender_tool with BDA + QA analysis outputs.\n"
            "5. Return a validated ExperimentConfig JSON.\n\n"
            "Base your recommendations on observed document lengths, structure complexity, "
            "and question types."
        )

    def _output(self) -> str:
        if self.mode == "split_exploration":
            return (
                "Return a JSON object with keys:\n"
                "- train_ratio (float, e.g., 0.6)\n"
                "- val_ratio (float, e.g., 0.2)\n"
                "- test_ratio (float, e.g., 0.2)\n"
                "- split_strategy ('stratified' or 'random')\n"
                "- stratification_key (string or null)\n"
                "- reasoning (string explaining the recommendation)\n"
                "- document_analysis_summary (string)\n"
                "- qa_dataset_path (string, S3 URI)\n"
                "- raw_data_source (string, S3 URI)"
            )

        # Load valid embedding models from config.json agent_priors
        from ds_agent.config.ds_config import get_agent_priors
        priors = get_agent_priors()
        valid_embeddings = ["amazon.titan-embed-text-v2:0"]  # default fallback
        for hp in priors.get("hyperparameters", []):
            if hp.get("name") == "embedding_model" and "values" in hp:
                valid_embeddings = hp["values"]
                break
        embedding_constraint = ", ".join(f"'{v}'" for v in valid_embeddings)

        return (
            "Return a JSON ExperimentConfig with keys:\n"
            "- generator_model (string — MUST be a model_name from config.json: 'claude-sonnet-v4.5', 'claude-haiku-v4.5', 'claude-sonnet-v4.6', or 'nova-2-lite'. Do NOT use raw Bedrock model IDs. Default to 'claude-sonnet-v4.5' unless there's a specific reason to choose otherwise.)\n"
            "- temperature (float, 0.0-1.0)\n"
            "- persona (string — the role the answering assistant should adopt, stated as a short "
            "noun phrase and derived from the task description plus what the documents actually "
            "contain. This fills the {persona} variable in the RAG system prompt, so describe the "
            "task in the language of a role, e.g. 'IT support assistant' or 'financial analyst', "
            "not a sentence about the task.)\n"
            "- prompt_template (string)\n"
            "- prompt_template_version (string)\n"
            "- retriever_k (int)\n"
            "- search_type ('SEMANTIC' or 'HYBRID')\n"
            "- chunking_strategy ('FIXED_SIZE', 'HIERARCHICAL', 'SEMANTIC', or 'NONE')\n"
            "- chunk_size_tokens (int)\n"
            "- chunk_overlap_pct (int, 5-20)\n"
            f"- embedding_model (string — MUST be one of: {embedding_constraint}. Do NOT use any other embedding model.)"
        )

    def _guidelines(self) -> str:
        return (
            "- Call tools in the specified order. Do not skip steps.\n"
            "- Return valid JSON matching the output schema exactly.\n"
            "- Base all recommendations on observed data, not assumptions.\n"
            "- If data quality is poor, explain why and stop early.\n"
            "- Prefer stratified splitting when document type metadata is available."
        )

    def _user(self) -> str:
        ctx = self.ctx
        if self.mode == "split_exploration":
            parts = [
                f"Data source: {ctx.data_source}",
                f"Ground truth QA: {ctx.ground_truth_dataset}",
            ]
            if ctx.task_description:
                parts.append(f"Task description: {ctx.task_description}")
            return "\n".join(parts)

        # initial_build mode
        parts = [f"Task description: {ctx.task_description}"]
        if ctx.split_results:
            parts.append(f"Split results: {json.dumps(ctx.split_results)}")
        return "\n".join(parts)

    def run(self) -> Any:
        """Two-pass execution: tool loop then typed coercion.

        Pass 1: Run with tools (structured_output_model=None on the Agent).
        Pass 2: Fresh agent with structured_output_model coerces findings.

        After split_exploration completes: writes eda_observations.md.
        """
        # Pass 1: tool-calling loop (no structured output)
        # structured_output_model is None by default on this agent
        self._agent = self._create_agent()
        try:
            tool_result = self._invoke(self._agent, self._user())
        finally:
            self._agent = None

        if tool_result is None:
            logger.warning("EDA tool pass returned None")
            return None

        # Write eda_observations.md after split_exploration
        if self.mode == "split_exploration":
            self._write_observations(tool_result)

        return tool_result

    def run_with_typed_output(self):
        """Two-pass: tool loop + typed coercion into the mode-specific Pydantic model.

        - split_exploration mode → coerces into SplitRecommendation
        - initial_build mode → coerces into ExperimentConfig

        This follows the original EDA agent pattern: run the tool-calling loop,
        then a second LLM call coerces findings into the structured model.
        """
        from shared.models import ExperimentConfig, SplitRecommendation

        # Pass 1: tool loop (no structured_output_model — tools don't compose with it)
        tool_result = self.run()
        if tool_result is None:
            return None

        # Determine target model based on mode
        if self.mode == "split_exploration":
            target_model = SplitRecommendation
            extraction_instruction = (
                "Extract the split recommendation from the EDA output. "
                "Return train_ratio, val_ratio, test_ratio (must sum to 1.0), "
                "split_strategy ('random' or 'stratified'), stratification_field (if stratified), "
                "and reasoning. Include data_quality_assessment and document_analysis_summary if available."
            )
        else:  # initial_build
            target_model = ExperimentConfig
            extraction_instruction = (
                "Extract the experiment configuration from the EDA output. "
                "Return chunking_strategy, chunk_size_tokens, chunk_overlap_pct, "
                "embedding_model, retriever_k, search_type, generator_model, temperature, "
                "and persona. For persona, give the role the answering assistant should adopt as "
                "a short noun phrase, derived from the task description and the document content "
                "(e.g. 'IT support assistant'). Leave persona empty only if neither says anything "
                "about the task, since an empty value falls back to a generic default."
            )

        # Pass 2: coerce into typed model
        coercion_prompt = (
            f"{extraction_instruction}\n\n"
            f"EDA Output:\n{tool_result}"
        )

        # Create a fresh agent with structured_output_model, no tools
        coercion_agent = Agent(
            model=self.model,
            system_prompt=(
                "You are a data extraction assistant. Parse the given EDA output "
                "into the exact structured format requested. Do not invent data. "
                "Use the values found in the EDA output."
            ),
            structured_output_model=target_model,
        )

        try:
            result = self._invoke(coercion_agent, coercion_prompt)
            # Write observations after successful extraction
            self._write_observations(tool_result)
            return result
        except Exception as e:
            logger.error("Typed output coercion failed: %s", e)
            return None

    def _write_observations(self, result: Any) -> None:
        """Write eda_observations.md to project_dir and S3 after Phase 1 completion."""
        from ds_agent.constants import ARTIFACT_EDA_OBSERVATIONS

        if not self.ctx:
            return

        summary = str(result) if not isinstance(result, str) else result

        content = (
            "# EDA Observations\n\n"
            f"{summary[:5000]}\n\n"
            "---\n"
            "*Edit this file to steer Phases 2-3. "
            "Changes are injected into sub-agent prompts at dispatch time.*\n"
        )
        self.ctx.save_artifact(ARTIFACT_EDA_OBSERVATIONS, content)
        logger.info("Wrote %s (local + S3)", ARTIFACT_EDA_OBSERVATIONS)
