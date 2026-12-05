"""dspy_optimizers.py - COPRO adaptations for the RAG prompt-optimization stage."""

from __future__ import annotations

import logging
from typing import Any, Optional

import dspy

logger = logging.getLogger(__name__)


class NEmulationLM(dspy.LM):
    """Emulate n>1 completions with n sequential single-completion calls.

    Used as COPRO's proposer LM. Bedrock Converse rejects the OpenAI ``n``
    parameter, so a request for ``n`` completions is served by ``n`` independent
    calls whose choices are merged (and token usage summed) into one response.
    For ``n <= 1`` it behaves exactly as the base ``dspy.LM``.
    """

    def forward(
        self, prompt: Optional[str] = None, messages: Optional[list] = None, **kwargs: Any
    ) -> Any:
        """Serve n>1 as n sequential single calls; passthrough for n<=1.

        Returns the base LM response, with the n calls' choices merged into one response.
        """
        n = kwargs.pop("n", 1)
        if n is None or n <= 1:
            # Passthrough: identical to the base LM (n dropped so it never reaches Bedrock).
            return super().forward(prompt=prompt, messages=messages, **kwargs)

        merged = None
        for i in range(n):
            # Distinct rollout_id per call; on providers/caches where it matters this
            # differentiates calls. Real sampling diversity comes from temperature > 0.
            result = super().forward(prompt=prompt, messages=messages, rollout_id=i, **kwargs)
            # dspy's usage tracker already records each call's tokens (add_usage runs inside the
            # parent LM.forward), so per-call token accounting is correct without summing into the
            # merged response's usage field (which nothing reads). Log per-call usage for visibility.
            logger.debug(
                "NEmulationLM proposer call %d/%d usage=%s", i + 1, n, getattr(result, "usage", None)
            )
            if merged is None:
                merged = result
            else:
                merged.choices.extend(result.choices)
        return merged
