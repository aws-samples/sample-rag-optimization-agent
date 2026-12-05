"""Bedrock Knowledge Base RAG chain: one Retrieve call plus one Converse call.

Replaces the legacy KB RAG chain. Four contracts, because breaking any shifts scores with
nothing raised: every swept dimension is a keyword argument (no env reads, no global mutation);
the prompt lives in module constants with OUTPUT_FORMAT_CONTRACT appended outside the
DSPy-editable body; format_context reproduces the old chain's block byte for byte; and invoke
returns the raw response unless strip_answer_tags is set. invoke keeps no per-question state, so
one instance serves all QA workers.
"""

import os
import re
from typing import Any, Callable, Dict, List, Optional

from botocore.config import Config
from botocore.exceptions import ClientError
from strands import tool

from ds_agent.utils.aws import get_boto3_client_config, get_boto3_session, get_logger
from shared.models import ModelConfig

logger = get_logger(__name__)


class SizeLimitError(Exception):
    """Raised when a Retrieve response exceeds Aurora's 1 MB RDS Data API cap.

    Deterministic and non-transient: the same request always overflows, so callers retry at a
    lower ``numberOfResults`` (the adaptive fallback) rather than backing off.
    """


_SIZE_LIMIT_MARKER = "size limit"


def _is_size_limit_error(exc: Exception) -> bool:
    """Return True for the Aurora RDS Data API 1 MB ValidationException.

    Args:
        exc: The exception raised by the Retrieve call.

    Returns:
        True when ``exc`` is the deterministic 1 MB size-limit ``ValidationException``.
    """
    if not isinstance(exc, ClientError):
        return False
    err = exc.response.get("Error", {})
    return err.get("Code") == "ValidationException" and _SIZE_LIMIT_MARKER in err.get("Message", "").lower()


# ── Prompt constants ─────────────────────────────────────────

# legacy's `qa_prompt_template`, verbatim from
# legacy_core/prompts/basic/anthropic_claude_prompt_template.py:12-20. Named by symbol because
# the wheel ships two user templates that differ in the variable that matters here:
# `summarization_prompt_template` (at :127) has no {question}.
USER_QA_TEMPLATE = """
<documents>
{context}
</documents>

<question>
{question}
</question>
"""

# The seed system body. DSPy replaces this wholesale via ExperimentConfig.prompt_template, so
# nothing here may be load-bearing. Deliberately unlike legacy's system template: no topic
# gate, because no use-case field exists to derive one from, and no <thinking>/<answer> pair,
# which cost a per-question output-token multiplier for text the caller discards.
DEFAULT_SYSTEM_PROMPT = """
You are a <persona>{persona}</persona> conversational AI answering questions from the documents supplied
to you and nothing else.

<instruction>
Answer only from the content inside the <documents> tag. Never add information that is not there.
If the documents do not contain the answer, say that you do not know.
</instruction>
"""

# Appended to whatever system body is in force, and never part of the text DSPy sees. The parser
# below returns the model's entire raw response when this tag is absent, so the instruction and
# the strip must ship together or every scored answer changes with nothing raised.
OUTPUT_FORMAT_CONTRACT = """
<output_format>
You MUST wrap your entire answer in <final_answer></final_answer> tags:

<final_answer>the final answer to the original input question</final_answer>
</output_format>
"""

# The QA phase runs this many threads against one shared instance. botocore's connection
# pool defaults to 10, so leaving it alone serializes the phase into two waves and surfaces as a
# latency regression rather than an error. Mirrors materialization_orchestrator.py:324.
_DEFAULT_QA_WORKERS = "20"

_FINAL_ANSWER_OPEN = "<final_answer>"
_FINAL_ANSWER_CLOSE = "</final_answer>"


def _compose_system_message(body: str, persona: str) -> str:
    """Substitute ``{persona}`` and append the output-format contract.

    Persona is substituted with ``replace``, not ``format``: a DSPy-rewritten body may hold
    literal braces, and ``format`` would raise KeyError mid-experiment. A body that dropped
    ``{persona}`` still renders, and one that kept it still gets the value.
    """
    return body.replace("{persona}", persona) + OUTPUT_FORMAT_CONTRACT


def resolved_default_system_prompt(persona: str) -> str:
    """Return the default system prompt body exactly as the baseline serves it.

    Builds the string ``KnowledgeBaseRag`` sends when an experiment supplies no
    ``prompt_template``: :data:`DEFAULT_SYSTEM_PROMPT` with ``{persona}`` filled and
    :data:`OUTPUT_FORMAT_CONTRACT` appended. Lets callers display what the ``"default"``
    label dereferences to without instantiating the chain.

    Args:
        persona: Value for the ``{persona}`` variable, from ``config.json`` ``rag.persona``.

    Returns:
        The resolved default system message string.
    """
    return _compose_system_message(DEFAULT_SYSTEM_PROMPT, persona)

# Single-pass placeholder substitution. One pass matters: a retrieved chunk that happens to
# contain the literal text "{question}" must stay literal rather than being filled in on a
# second pass.
_PLACEHOLDER_RE = re.compile(r"\{(context|question)\}")


def _fill(template: str, *, context: str, question: str) -> str:
    """Substitute ``{context}`` and ``{question}`` in one pass.

    Not ``str.format``: retrieved chunks routinely contain braces and would raise mid-experiment.
    """
    values = {"context": context, "question": question}
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def format_context(results: List[Dict[str, Any]]) -> str:
    """Assemble the ``<document>`` blocks from a ``Retrieve`` response's ``retrievalResults``.

    Byte-for-byte parity with the chain this replaces. Three details look like bugs but are not:
    ``<url>`` is empty and no ``<title>``/``<id>`` is emitted (those branches are unreachable on a
    Bedrock retriever); a falsy score is omitted; and there is no outer wrapper, since
    ``<documents>`` belongs to :data:`USER_QA_TEMPLATE`. Returns "" when nothing was retrieved.
    """
    blocks = []
    for result in results:
        excerpt = result.get("content", {}).get("text", "")
        score = result.get("score")

        block = "\n\n<document>\n<url></url>" + f"<excerpt>{excerpt}</excerpt>\n"
        if score:
            block += f"<score>{score}</score>\n"
        block += "</document>"
        blocks.append(block)

    return "".join(blocks)


def parse_final_answer(text: str) -> tuple[str, str]:
    """Extract the ``<final_answer>`` payload, returning ``(answer, path)``.

    Reproduces the parser this replaces, including all five of its silent paths: fixing them here
    would move the composite alongside the migration. The path name is the one addition, so
    callers can count the silent ones.

    - ``final_answer``: well-formed tag pair, payload between the tags.
    - ``no_tag``: opening tag absent or differently cased, so the **entire raw response** is
      scored. A non-zero count invalidates a run's composite score.
    - ``unclosed``: no closing tag, so the literal open tag plus the partial answer. Also what a
      ``max_tokens`` cutoff produces.
    - ``empty_tags``: empty pair, returns the literal ``<final_answer>``.
    - ``whitespace_tags``: whitespace-only pair, returns an empty answer.
    """
    if _FINAL_ANSWER_OPEN not in text:
        return text, "no_tag"

    match = re.search(
        _FINAL_ANSWER_OPEN + r"(.*?)" + _FINAL_ANSWER_CLOSE,
        text,
        re.DOTALL | re.IGNORECASE,
    )

    extracted = None
    if match is not None:
        for group in match.groups():
            if group is not None and len(group) > 0:
                extracted = group
                break

    if extracted is None:
        # The upstream parser falls back to the whole response here, then splits on the closing
        # tag. An empty tag pair leaves the opening tag as the answer; no closing tag leaves the
        # opening tag plus everything after it.
        answer = text.split(_FINAL_ANSWER_CLOSE)[0].strip()
        path = "empty_tags" if _FINAL_ANSWER_CLOSE in text else "unclosed"
        return answer, path

    answer = extracted.split(_FINAL_ANSWER_CLOSE)[0].strip()
    return answer, "final_answer" if answer else "whitespace_tags"


def default_client_config() -> Config:
    """Return the botocore config both Bedrock clients must share.

    Layers ``max_pool_connections`` over :func:`get_boto3_client_config`. Both overridden defaults
    fail quietly rather than loudly: boto3's legacy retry mode shrinks throttle headroom inside the
    orchestrator's own retries, and its pool of 10 blocks half the QA threads.
    """
    workers = int(os.environ.get("DS_QA_PARALLEL_WORKERS", _DEFAULT_QA_WORKERS))
    return get_boto3_client_config(Config(max_pool_connections=workers))


class KnowledgeBaseRag:
    """Retrieval-augmented generation against one Bedrock knowledge base.

    One instance per experiment, shared by every QA worker: ``invoke`` accumulates nothing, which
    is what makes sharing safe and what the per-worker chain list it replaces could not offer.
    """

    def __init__(
        self,
        *,
        kb_id: str,
        model: ModelConfig,
        retriever_k: int,
        search_type: str,
        persona: str,
        system_prompt: str = "",
        client_config: Optional[Config] = None,
        user_template: str = USER_QA_TEMPLATE,
        strip_answer_tags: bool = False,
    ) -> None:
        """Build the chain and both Bedrock clients.

        Args:
            kb_id: Bedrock knowledge base id.
            model: The resolved config.json llm entry, carrying the model id and every inference
                parameter. This module declares no inference default of its own, so a model whose
                entry omits a parameter is not silently overridden here.
            retriever_k: Documents to retrieve, sent as ``numberOfResults``.
            search_type: ``SEMANTIC`` or ``HYBRID``, sent as ``overrideSearchType``.
            persona: Value for the ``{persona}`` variable. Required, with no default here:
                ``config.json``'s ``rag.persona`` (via ``DSConfig.get_rag_config``) is the one source.
            system_prompt: The system body, normally ``ExperimentConfig.prompt_template``. Empty
                falls back to :data:`DEFAULT_SYSTEM_PROMPT`. :data:`OUTPUT_FORMAT_CONTRACT` is
                appended either way.
            client_config: botocore config for both clients. Defaults to
                :func:`default_client_config`.
            user_template: The user message template. Overridable for tests only.
            strip_answer_tags: Whether ``invoke`` returns the parsed answer or the raw response.
                ``False`` reproduces the recorded baseline, where every scored answer carried the
                ``<final_answer>`` tags, so stripping them lands separately.
        """
        self.kb_id = kb_id
        self.model = model
        self.model_id = model.model_id
        self.retriever_k = retriever_k
        self.search_type = search_type
        self.persona = persona
        self.user_template = user_template
        self.strip_answer_tags = strip_answer_tags

        self.system_message = _compose_system_message(
            system_prompt or DEFAULT_SYSTEM_PROMPT, persona
        )

        config = default_client_config() if client_config is None else client_config
        session = get_boto3_session()
        self.retrieval_client = session.client("bedrock-agent-runtime", config=config)
        self.generation_client = session.client("bedrock-runtime", config=config)

    def retrieve(self, question: str, number_of_results: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve the top ``number_of_results`` chunks for a question.

        Args:
            question: The question text. Stripped before sending, as the current chain does.
            number_of_results: Per-call breadth override; defaults to ``self.retriever_k``. Passed
                as a call argument and never written to ``self.retriever_k``, so the chain shared
                across QA workers keeps full breadth for other in-flight questions.

        Returns:
            The ``retrievalResults`` list, empty when the knowledge base matched nothing.

        Raises:
            SizeLimitError: When the response exceeds Aurora's 1 MB cap; the caller retries at a
                lower ``number_of_results``.
        """
        n = number_of_results or self.retriever_k
        try:
            response = self.retrieval_client.retrieve(
                knowledgeBaseId=self.kb_id,
                retrievalQuery={"text": question.strip()},
                retrievalConfiguration={
                    "vectorSearchConfiguration": {
                        "numberOfResults": n,
                        "overrideSearchType": self.search_type,
                    }
                },
            )
        except ClientError as exc:
            if _is_size_limit_error(exc):
                raise SizeLimitError(f"Retrieve exceeded the 1 MB cap at numberOfResults={n}") from exc
            raise
        return response.get("retrievalResults", [])

    def invoke(self, question: str, number_of_results: Optional[int] = None) -> Dict[str, Any]:
        """Answer a question from the knowledge base with exactly two Bedrock API calls.

        Args:
            question: The question to answer.
            number_of_results: Per-call retrieval breadth override, forwarded to ``retrieve``;
                defaults to ``self.retriever_k``.

        Returns:
            ``result`` (raw response, or the parsed answer when ``strip_answer_tags`` is set),
            ``source_documents`` (one excerpt and score per retrieved chunk), ``usage`` (Converse
            token counts) and ``parse_path`` (which of the parser's five paths returned). The
            first two match the shape the chain this replaces returned; the last two are additive.
        """
        results = self.retrieve(question, number_of_results=number_of_results)
        context = format_context(results)

        if not results:
            logger.warning("Knowledge base %s returned no documents for a question", self.kb_id)

        user_message = _fill(self.user_template, context=context, question=question)

        # Converse splits a model's settings across two blocks that are not interchangeable:
        # inferenceConfig takes the generation limits it defines for every model, while anything
        # model-specific must go in additionalModelRequestFields or the call is rejected.
        request: Dict[str, Any] = {
            "modelId": self.model.model_id,
            "system": [{"text": self.system_message}],
            "messages": [{"role": "user", "content": [{"text": user_message}]}],
            "inferenceConfig": self.model.inference_config(),
        }
        model_request_fields = self.model.model_request_fields()
        if model_request_fields:
            request["additionalModelRequestFields"] = model_request_fields

        response = self.generation_client.converse(**request)

        raw = response["output"]["message"]["content"][0]["text"]
        answer, parse_path = parse_final_answer(raw)

        if parse_path != "final_answer":
            # Path no_tag means the whole raw response became the scored answer. Log it here and
            # let the caller decide; it invalidates a composite score rather than an answer.
            logger.warning("Output parser returned via the %s path", parse_path)

        # The path is reported either way, so the parse-path counters work before stripping is
        # turned on. Only the returned text depends on the flag.
        if not self.strip_answer_tags:
            answer = raw

        return {
            "result": answer,
            "source_documents": [
                {"excerpt": r.get("content", {}).get("text", ""), "score": r.get("score")} for r in results
            ],
            "usage": response.get("usage", {}),
            "parse_path": parse_path,
        }


def make_kb_rag_tool(chain: KnowledgeBaseRag) -> Callable[[str], Dict[str, Any]]:
    """Wrap a chain instance as a Strands tool an ``Agent`` can be given.

    A factory, not a decorator over a global chain (which would pin the first experiment's
    ``kb_id``/``retriever_k`` for the process's life). Serves two callers: the optimization
    harness calls it directly (Strands forwards to the undecorated function, so the measured path
    is exactly ``invoke`` with no agent loop), and ``Agent(tools=[...])`` gives a model
    knowledge-base access.
    """

    @tool(name="kb_rag_answer")
    def kb_rag_answer(question: str) -> Dict[str, Any]:
        """Answer a question from the knowledge base.

        Args:
            question: The question to answer.

        Returns:
            A dict with result, source_documents, usage, and parse_path.
        """
        return chain.invoke(question)

    return kb_rag_answer
