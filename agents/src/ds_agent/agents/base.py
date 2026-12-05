"""Base agent classes — 3-layer hierarchy per design spec.

Layer 1: LLMAgent — prompt templates, Strands Agent creation, retry, streaming
Layer 2: SingleTurnDSAgent — ctx, extra_instructions, run() (fresh agent per call)
Layer 2: ConversationalDSAgent — ctx, converse() with persistent Agent

Key design facts:
- structured_output_model does NOT compose with tool-calling in a single pass.
  Agents needing both (EDA) use a two-pass approach.
- Strands built-in retry_strategy handles throttling (6 attempts, exponential backoff).
- App-level temperature escalation handles StructuredOutputException (4 attempts).
- SlidingWindowConversationManager(window_size=40) trims oldest messages.
- Only the orchestrator is conversational; all sub-agents are single-turn.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Generic, Type, TypeVar

from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager
from strands.models import BedrockModel

from ds_agent.utils.aws import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


# ─── Layer 1: LLMAgent ────────────────────────────────────────────────────────


@dataclass
class LLMAgent(Generic[T], ABC):
    """Prompt templates + Strands Agent creation + retry + streaming.

    Prompt template methods (_role, _task, _input, _output, _guidelines) are
    assembled into a system prompt. Subclasses override to customize.
    """

    model: BedrockModel
    tools: list
    structured_output_model: Type[T] | None = None
    response_callback: Callable | None = None
    # Observability attribution. An agent opts into token capture
    # by setting metrics_role; only fresh-agent-per-call agents (SingleTurnDSAgent)
    # do so, because a persistent agent's accumulated_usage would double-count.
    metrics_role: str = ""
    metrics_phase: str = ""

    @abstractmethod
    def _role(self) -> str:
        """Agent role description. Required."""
        ...

    def _task(self) -> str:
        """Task description. Optional."""
        return ""

    def _input(self) -> str:
        """Input context (overridden by Layer 2 to inject pipeline state)."""
        return ""

    def _output(self) -> str:
        """Expected output format."""
        return ""

    def _guidelines(self) -> str:
        """Behavioral guidelines and constraints."""
        return ""

    def system(self) -> str:
        """Assemble non-empty template methods into system prompt."""
        parts = []
        for label, content in [
            ("Role", self._role()),
            ("Task", self._task()),
            ("Input", self._input()),
            ("Output", self._output()),
            ("Guidelines", self._guidelines()),
        ]:
            if content and content.strip():
                parts.append(f"## {label}\n{content.strip()}")
        return "\n\n".join(parts)

    def _create_agent(self) -> Agent:
        """Create Strands Agent with model, tools, system prompt, callback.

        Uses Strands built-in retry_strategy (ModelRetryStrategy: 6 attempts,
        initial_delay=4s, max_delay=240s, doubling) for throttling — fires on
        ModelThrottledException at the Agent/event-loop layer.

        conversation_manager: SlidingWindowConversationManager window=40
        (Strands default is 40; set explicitly for clarity).

        structured_output_model is NOT set on tool-calling agents.
        Agents needing both tools AND typed output (EDA) use the two-pass
        approach: run the tool loop, then a second call coerces findings.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system_prompt": self.system(),
            "conversation_manager": SlidingWindowConversationManager(window_size=40),
        }
        # Only pass tools if non-empty
        if self.tools:
            kwargs["tools"] = self.tools
        # Callback handler for streaming (ds-chat) or None (ds one-shot)
        if self.response_callback and self.response_callback != "default":
            kwargs["callback_handler"] = self.response_callback
        elif self.response_callback == "default":
            pass  # Let Strands use its built-in PrintingCallbackHandler
        else:
            # Pass None explicitly to suppress Strands' default PrintingCallbackHandler.
            # Strands uses null_callback_handler when callback_handler=None.
            kwargs["callback_handler"] = None
        # structured_output_model — only for agents that don't also call tools
        if self.structured_output_model:
            kwargs["structured_output_model"] = self.structured_output_model
        return Agent(**kwargs)

    def _invoke(self, agent: Agent, prompt: str) -> T | Any | None:
        """Call agent. Throttling retries handled by Strands built-in retry_strategy.

        For structured output failures (StructuredOutputException), retries with
        temperature escalation (0.0 -> 0.3 -> 0.6 -> 0.9) up to 4 attempts via
        model.update_config(temperature=x) between attempts.
        """
        temperatures = [0.0, 0.3, 0.6, 0.9]
        last_error: Exception | None = None

        for attempt, temp in enumerate(temperatures):
            try:
                if attempt > 0:
                    self.model.update_config(temperature=temp)
                    logger.info("Retry attempt %d with temperature %.1f", attempt, temp)
                result = agent(prompt)
                self._record_usage(result)
                return result
            except Exception as e:
                error_str = str(e).lower()
                if "structured" in error_str or "output" in error_str:
                    last_error = e
                    logger.warning(
                        "Structured output failure (attempt %d/%d): %s",
                        attempt + 1,
                        len(temperatures),
                        e,
                    )
                    continue
                # Non-structured-output errors propagate immediately
                raise

        logger.error("All %d structured output attempts failed", len(temperatures))
        raise last_error  # type: ignore[misc]

    def _record_usage(self, result: Any) -> None:
        """Record this call's token usage to the observability substrate.

        The single chokepoint every agent call (including EDA's two-pass coercion)
        flows through. A no-op unless the agent declares a metrics_role and its ctx
        carries an Observability instance, so persistent conversational agents (which
        do not set metrics_role) never double-count their accumulated_usage.
        """
        ctx = getattr(self, "ctx", None)
        obs = getattr(ctx, "observability", None)
        if obs is None or not self.metrics_role:
            return
        # Observability is a side-channel: a metrics failure must never fail or
        # retry the agent call that already succeeded, so swallow-and-log here
        # rather than let it reach the _invoke retry handler.
        try:
            metrics = getattr(result, "metrics", None)
            usage = getattr(metrics, "accumulated_usage", None)
            if not usage:
                return
            try:
                model_id = self.model.get_config().get("model_id")
            except Exception:  # pylint: disable=broad-exception-caught
                model_id = None
            obs.record_converse_usage(
                phase=self.metrics_phase
                or getattr(ctx, "running_phase", "")
                or "unknown",
                role=self.metrics_role,
                model_id=model_id,
                usage=dict(usage),
                experiment_id=None,
            )
        except Exception:  # pylint: disable=broad-exception-caught
            logger.warning(
                "Usage recording failed for role %s (ignored)",
                self.metrics_role,
                exc_info=True,
            )


# ─── Layer 2: SingleTurnDSAgent ────────────────────────────────────────────────


@dataclass
class SingleTurnDSAgent(LLMAgent[T], ABC):
    """Single-shot agent with Context injection. Fresh agent per run().

    - ctx: pipeline Context (shared state)
    - extra_instructions: merged eda_observations + user_instructions content
    - _user(): abstract — subclass provides the user prompt
    - run(): creates fresh Strands Agent, invokes with _user(), discards
    """

    ctx: Any = None  # Context (runtime import to avoid circular)
    extra_instructions: str = ""
    _agent: Agent | None = field(init=False, default=None, repr=False)

    @abstractmethod
    def _user(self) -> str:
        """User prompt for this single-turn invocation."""
        ...

    def _input(self) -> str:
        """Inject prior pipeline context + extra instructions into system prompt."""
        parts = []
        if self.ctx:
            prior = self.ctx.prior_context_prompt()
            if prior:
                parts.append(prior)
        if self.extra_instructions:
            parts.append(self.extra_instructions)
        return "\n\n".join(parts)

    def run(self) -> T | Any | None:
        """Create fresh agent, invoke with _user() prompt, discard.

        Sub-agents are stateless per invocation — each reads pipeline state
        fresh via _input(). No conversation history accumulates.
        """
        self._agent = self._create_agent()
        try:
            return self._invoke(self._agent, self._user())
        finally:
            self._agent = None


# ─── Layer 2: ConversationalDSAgent ────────────────────────────────────────────


@dataclass
class ConversationalDSAgent(LLMAgent[T], ABC):
    """Multi-turn agent. Strands Agent retains history across converse() calls.

    Only the RAGOrchestratorAgent is conversational. History is framework-owned
    (Strands agent.messages), in-memory, and ephemeral. Summarized into
    Context.conversation_summary on save_state() for crash recovery.
    """

    ctx: Any = None  # Context
    _agent: Agent = field(init=False, repr=False)

    def __post_init__(self):
        self._agent = self._create_agent()

    def _input(self) -> str:
        """Inject prior pipeline context into system prompt."""
        if self.ctx:
            return self.ctx.prior_context_prompt()
        return ""

    def converse(self, text: str) -> T | Any | None:
        """Send message. Strands Agent retains history automatically.

        History accumulates across converse() calls within the session.
        SlidingWindowConversationManager trims oldest messages at window=40.
        """
        return self._invoke(self._agent, text)

    def reset(self):
        """Reset conversation by creating fresh agent (clears history)."""
        self._agent = self._create_agent()
