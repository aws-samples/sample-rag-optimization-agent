"""Unit tests for shared.kb_rag, the legacy replacement chain (Tasks 14, 14b, 15).

Everything here runs against mocked boto3 clients: no network, no knowledge base, no cost. Two
groups of assertions are load-bearing rather than routine. The context-format tests compare
against the recorded B0 wire capture, because the migration is only a caller change if the prompt
bytes are identical. The parser tests pin all five of legacy's silent failure paths, which are
reproduced on purpose so that fixing them later is a separately measurable change.
"""

import json
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from shared.kb_rag import (
    DEFAULT_SYSTEM_PROMPT,
    OUTPUT_FORMAT_CONTRACT,
    USER_QA_TEMPLATE,
    KnowledgeBaseRag,
    default_client_config,
    format_context,
    make_kb_rag_tool,
    parse_final_answer,
)
from shared.models import ModelConfig

SONNET_MODEL_ID = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"

# The inference defaults now belong to ModelConfig, so read them off it rather than restating
# them: an entry in config.json that omits a parameter falls back to exactly these.
_REFERENCE_MODEL = ModelConfig(model_id=SONNET_MODEL_ID)
DEFAULT_MAX_TOKENS = _REFERENCE_MODEL.max_tokens
DEFAULT_THINKING = _REFERENCE_MODEL.thinking

#: make_chain overrides that configure the model rather than the chain.
MODEL_OVERRIDES = ("model_id", "model_name", "max_tokens", "temperature", "thinking")

CAPTURE_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "12b-converse-request-capture.json"
)

CONVERSE_OK = {
    "output": {"message": {"content": [{"text": "<final_answer>11.2 billion</final_answer>"}]}},
    "usage": {"inputTokens": 100, "outputTokens": 5, "totalTokens": 105},
}


def _retrieval_response(n=2):
    return {
        "retrievalResults": [
            {
                "content": {"text": f"chunk {i}"},
                "score": 0.9 - (i / 10),
                "location": {"type": "S3", "s3Location": {"uri": f"s3://amzn-s3-demo-bucket/doc{i}.txt"}},
                "metadata": {"x-amz-bedrock-kb-source-uri": f"s3://amzn-s3-demo-bucket/doc{i}.txt"},
            }
            for i in range(n)
        ]
    }


def make_chain(**overrides):
    """Build a chain whose two Bedrock clients are mocks. Returns (chain, retrieval, generation)."""
    model_kwargs = {"model_id": SONNET_MODEL_ID}
    model_kwargs.update({k: overrides.pop(k) for k in list(overrides) if k in MODEL_OVERRIDES})

    kwargs = {
        "kb_id": "KB123",
        "model": ModelConfig(**model_kwargs),
        "retriever_k": 5,
        "search_type": "SEMANTIC",
        "persona": "helpful",
    }
    kwargs.update(overrides)

    retrieval, generation = MagicMock(), MagicMock()
    session = MagicMock()
    session.client.side_effect = lambda name, config=None: retrieval if name == "bedrock-agent-runtime" else generation

    with patch("shared.kb_rag.get_boto3_session", return_value=session):
        chain = KnowledgeBaseRag(**kwargs)

    retrieval.retrieve.return_value = _retrieval_response()
    generation.converse.return_value = CONVERSE_OK
    return chain, retrieval, generation


class TestRetrievalRequest:
    """The swept retrieval dimensions reach the Retrieve call, and only through arguments."""

    @pytest.mark.parametrize("search_type", ["SEMANTIC", "HYBRID"])
    def test_search_type_maps_to_override_search_type(self, search_type):
        chain, retrieval, _ = make_chain(search_type=search_type)
        chain.invoke("q")
        cfg = retrieval.retrieve.call_args.kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]
        assert cfg["overrideSearchType"] == search_type

    def test_retriever_k_maps_to_number_of_results(self):
        chain, retrieval, _ = make_chain(retriever_k=12)
        chain.invoke("q")
        cfg = retrieval.retrieve.call_args.kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]
        assert cfg["numberOfResults"] == 12

    def test_kb_id_and_stripped_query(self):
        chain, retrieval, _ = make_chain()
        chain.invoke("  what was operating income?  ")
        kwargs = retrieval.retrieve.call_args.kwargs
        assert kwargs["knowledgeBaseId"] == "KB123"
        assert kwargs["retrievalQuery"] == {"text": "what was operating income?"}

    def test_reads_no_environment_variable_for_swept_values(self, monkeypatch):
        # The env-var handoff this replaces wrote these three under a lock (D11). A stale value
        # left in the environment must not be able to influence the request.
        monkeypatch.setenv("KNOWLEDGE_BASE_ID", "STALE")
        monkeypatch.setenv("KNOWLEDGE_BASE_K", "99")
        monkeypatch.setenv("KNOWLEDGE_BASE_SEARCH_TYPE", "HYBRID")
        chain, retrieval, _ = make_chain(kb_id="KB123", retriever_k=5, search_type="SEMANTIC")
        chain.invoke("q")
        kwargs = retrieval.retrieve.call_args.kwargs
        cfg = kwargs["retrievalConfiguration"]["vectorSearchConfiguration"]
        assert kwargs["knowledgeBaseId"] == "KB123"
        assert cfg["numberOfResults"] == 5
        assert cfg["overrideSearchType"] == "SEMANTIC"


class TestContextFormat:
    """The document block is reproduced byte for byte from what B0 sent (FINDING-8)."""

    def test_single_document_block_exact(self):
        results = [{"content": {"text": "EXCERPT"}, "score": 0.5}]
        expected = "\n\n<document>\n<url></url><excerpt>EXCERPT</excerpt>\n<score>0.5</score>\n</document>"
        assert format_context(results) == expected

    def test_no_outer_wrapper(self):
        # The <documents> wrapper belongs to the user template; wrapping here would double it.
        out = format_context([{"content": {"text": "x"}, "score": 0.1}])
        assert "<documents>" not in out

    def test_falsy_score_omits_the_score_tag(self):
        # Upstream guards with `if score`, not a presence check, so a zero score emits no tag.
        out = format_context([{"content": {"text": "x"}, "score": 0.0}])
        assert "<score>" not in out

    def test_blocks_concatenate_in_order(self):
        out = format_context(_retrieval_response(3)["retrievalResults"])
        assert out.count("<document>") == 3
        assert out.index("chunk 0") < out.index("chunk 1") < out.index("chunk 2")

    def test_matches_the_recorded_wire_capture(self):
        capture = json.loads(CAPTURE_PATH.read_text(encoding="utf-8"))["converse"]
        head, tail = capture["user_message_head"], capture["user_message_tail"]

        # The opening delimiters, including the empty <url> tag with no newline after it.
        generated = format_context([{"content": {"text": "X"}, "score": 0.22925014670193933}])
        assert generated.startswith("\n\n<document>\n<url></url><excerpt>")
        assert "\n\n<document>\n<url></url><excerpt>" in head

        # The closing delimiters: the newline placement between excerpt, score, and document end.
        score = re.search(r"<score>([0-9.]+)</score>", tail).group(1)
        assert generated.endswith(f"X</excerpt>\n<score>{score}</score>\n</document>")
        assert f"</excerpt>\n<score>{score}</score>\n</document>" in tail

    def test_no_title_or_id_tag_from_a_bedrock_knowledge_base(self):
        # The upstream formatter looks for title/document_id/source_uri while a Bedrock KB returns
        # location and x-amz-bedrock-kb-* keys, so those branches are unreachable on this path.
        out = format_context(_retrieval_response(2)["retrievalResults"])
        assert "<title>" not in out
        assert "<id>" not in out
        assert out.count("<url></url>") == 2


class TestSystemMessage:
    """The prompt composition contract (D4, D13)."""

    def test_default_body_carries_the_output_contract(self):
        chain, _, _ = make_chain()
        assert OUTPUT_FORMAT_CONTRACT in chain.system_message
        assert chain.system_message.endswith(OUTPUT_FORMAT_CONTRACT)

    def test_dspy_supplied_body_still_carries_the_output_contract(self):
        chain, _, _ = make_chain(system_prompt="An arbitrary optimized instruction body.")
        assert OUTPUT_FORMAT_CONTRACT in chain.system_message
        assert "Answer only from the content inside" not in chain.system_message

    def test_empty_body_falls_back_to_the_default(self):
        chain, _, _ = make_chain(system_prompt="")
        assert "Answer only from the content inside" in chain.system_message

    def test_persona_is_substituted(self):
        chain, _, _ = make_chain(persona="financial analyst")
        assert "<persona>financial analyst</persona>" in chain.system_message
        assert "{persona}" not in chain.system_message

    def test_a_body_with_literal_braces_does_not_raise(self):
        # str.format would raise KeyError here; str.replace is the contract.
        body = 'Return {"key": "value"} as {persona}. Ignore {unknown_variable}.'
        chain, _, _ = make_chain(system_prompt=body, persona="analyst")
        assert "as analyst." in chain.system_message
        assert "{unknown_variable}" in chain.system_message

    def test_a_body_without_the_persona_variable_still_renders(self):
        chain, _, _ = make_chain(system_prompt="No persona variable here.")
        assert "No persona variable here." in chain.system_message

    def test_the_caller_persona_renders(self):
        chain, _, _ = make_chain(persona="concise financial")
        assert "<persona>concise financial</persona>" in chain.system_message

    def test_persona_is_required(self):
        """No default here. config.json's rag.persona is the one source, so a caller that
        forgets it fails loudly rather than silently getting a value this module invented."""
        with pytest.raises(TypeError):
            KnowledgeBaseRag(
                kb_id="K",
                model=ModelConfig(model_id="m"),
                retriever_k=1,
                search_type="SEMANTIC",
            )


class TestUserMessage:
    """The question reaches the model, which is the defect the migration fixes."""

    def test_question_and_context_both_present(self):
        chain, _, generation = make_chain()
        chain.invoke("What was operating income?")
        text = generation.converse.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "<question>\nWhat was operating income?\n</question>" in text
        assert "<documents>" in text
        assert "chunk 0" in text

    def test_a_chunk_containing_a_placeholder_stays_literal(self):
        # Substitution is single pass, so retrieved text that looks like a placeholder is not
        # filled in on a second pass.
        chain, retrieval, generation = make_chain()
        retrieval.retrieve.return_value = {
            "retrievalResults": [{"content": {"text": "literal {question} here"}, "score": 0.4}]
        }
        chain.invoke("REAL QUESTION")
        text = generation.converse.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "literal {question} here" in text
        assert text.count("REAL QUESTION") == 1

    def test_template_placeholders_are_all_consumed(self):
        chain, _, generation = make_chain()
        chain.invoke("q")
        text = generation.converse.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "{context}" not in text
        assert "{question}" not in text


class TestInferenceConfig:
    """The four explicitly carried inference values (FINDING-10, D4a)."""

    def test_max_tokens_always_sent(self):
        chain, _, generation = make_chain()
        chain.invoke("q")
        assert generation.converse.call_args.kwargs["inferenceConfig"]["maxTokens"] == DEFAULT_MAX_TOKENS
        assert DEFAULT_MAX_TOKENS == 32000

    def test_no_temperature_by_default(self):
        # Parity with B0, which sent none and let Bedrock apply its own default.
        chain, _, generation = make_chain()
        chain.invoke("q")
        assert "temperature" not in generation.converse.call_args.kwargs["inferenceConfig"]

    def test_temperature_sent_when_supplied(self):
        chain, _, generation = make_chain(temperature=0.0)
        chain.invoke("q")
        assert generation.converse.call_args.kwargs["inferenceConfig"]["temperature"] == 0.0

    def test_thinking_disabled_by_default(self):
        chain, _, generation = make_chain()
        chain.invoke("q")
        assert generation.converse.call_args.kwargs["additionalModelRequestFields"] == {"thinking": DEFAULT_THINKING}

    def test_thinking_can_be_suppressed_entirely(self):
        chain, _, generation = make_chain(thinking={})
        chain.invoke("q")
        assert "additionalModelRequestFields" not in generation.converse.call_args.kwargs

    def test_model_id_is_sent_verbatim(self):
        chain, _, generation = make_chain(model_id="us.amazon.nova-lite-v1:0")
        chain.invoke("q")
        assert generation.converse.call_args.kwargs["modelId"] == "us.amazon.nova-lite-v1:0"


def _expected_request_shape(question, *, temperature=None, thinking=DEFAULT_THINKING):
    """Rebuild the whole Converse request from parts the chain does not assemble.

    Nothing here calls a KnowledgeBaseRag method, so the comparison is against an independent
    reconstruction rather than against the code under test. ``format_context`` is already pinned
    to the recorded B0 wire capture by TestContextFormat, and the template substitution is a plain
    two-step replace because the fixture chunks contain no placeholder-looking text.
    """
    context = format_context(_retrieval_response()["retrievalResults"])
    user_message = USER_QA_TEMPLATE.replace("{context}", context).replace("{question}", question)

    inference_config = {"maxTokens": DEFAULT_MAX_TOKENS}
    if temperature is not None:
        inference_config["temperature"] = temperature

    request = {
        "modelId": SONNET_MODEL_ID,
        "system": [{"text": DEFAULT_SYSTEM_PROMPT.replace("{persona}", "helpful") + OUTPUT_FORMAT_CONTRACT}],
        "messages": [{"role": "user", "content": [{"text": user_message}]}],
        "inferenceConfig": inference_config,
    }
    if thinking:
        request["additionalModelRequestFields"] = {"thinking": thinking}
    return request


class TestRequestShapeIsPinned:
    """The whole Converse request, not one key at a time.

    The request carries values from three layers in one flat dict, and a later change is meant to
    give each layer its own assembly path. These four cases are the entire space of shapes this
    code can produce: the cross product of the two conditionals, temperature supplied or omitted
    and thinking enabled or suppressed. Asserting on the whole dict is the point, because the
    failure mode a per-key assertion cannot catch is a key that starts or stops being sent.
    """

    def test_request_shape_no_temperature_thinking_enabled(self):
        chain, _, generation = make_chain()
        chain.invoke("q")
        assert generation.converse.call_args.kwargs == _expected_request_shape("q")

    def test_request_shape_temperature_supplied_thinking_enabled(self):
        chain, _, generation = make_chain(temperature=0.1)
        chain.invoke("q")
        assert generation.converse.call_args.kwargs == _expected_request_shape("q", temperature=0.1)

    def test_request_shape_no_temperature_thinking_suppressed(self):
        chain, _, generation = make_chain(thinking={})
        chain.invoke("q")
        assert generation.converse.call_args.kwargs == _expected_request_shape("q", thinking={})

    def test_request_shape_temperature_supplied_thinking_suppressed(self):
        chain, _, generation = make_chain(temperature=0.1, thinking={})
        chain.invoke("q")
        assert generation.converse.call_args.kwargs == _expected_request_shape(
            "q", temperature=0.1, thinking={}
        )


class TestClientConfig:
    """Both clients share one config, and the two quiet botocore defaults are overridden."""

    def test_pool_size_follows_the_worker_count(self, monkeypatch):
        monkeypatch.setenv("DS_QA_PARALLEL_WORKERS", "20")
        cfg = default_client_config()
        assert cfg.max_pool_connections == 20
        assert cfg.retries["max_attempts"] == 5
        assert cfg.retries["mode"] == "standard"

    def test_pool_size_tracks_a_changed_worker_count(self, monkeypatch):
        monkeypatch.setenv("DS_QA_PARALLEL_WORKERS", "8")
        assert default_client_config().max_pool_connections == 8

    def test_both_clients_receive_the_same_config(self):
        session = MagicMock()
        with patch("shared.kb_rag.get_boto3_session", return_value=session):
            KnowledgeBaseRag(
                kb_id="K",
                model=ModelConfig(model_id="m"),
                retriever_k=1,
                search_type="SEMANTIC",
                persona="helpful",
            )

        names = [c.args[0] for c in session.client.call_args_list]
        configs = [c.kwargs["config"] for c in session.client.call_args_list]
        assert sorted(names) == ["bedrock-agent-runtime", "bedrock-runtime"]
        assert configs[0] is configs[1]
        assert configs[0].max_pool_connections is not None


class TestParseFinalAnswer:
    """All five of legacy's parser paths, reproduced rather than fixed (FINDING-9)."""

    def test_well_formed_tag_pair(self):
        raw = "preamble <final_answer>  the answer </final_answer>"
        assert parse_final_answer(raw) == ("the answer", "final_answer")

    def test_missing_tag_returns_the_whole_raw_response(self):
        raw = "Here is my reasoning, and the answer is 42."
        assert parse_final_answer(raw) == (raw, "no_tag")

    def test_case_mismatched_opening_tag_returns_the_whole_raw_response(self):
        # The presence check is case-sensitive even though the extracting regex is not.
        raw = "<FINAL_ANSWER>42</FINAL_ANSWER>"
        assert parse_final_answer(raw) == (raw, "no_tag")

    def test_missing_closing_tag_keeps_the_literal_opening_tag(self):
        answer, path = parse_final_answer("<final_answer>42 and then truncated")
        assert answer == "<final_answer>42 and then truncated"
        assert path == "unclosed"

    def test_empty_tag_pair_returns_the_literal_opening_tag(self):
        assert parse_final_answer("<final_answer></final_answer>") == ("<final_answer>", "empty_tags")

    def test_whitespace_only_tag_pair_returns_an_empty_answer(self):
        assert parse_final_answer("<final_answer>   \n </final_answer>") == ("", "whitespace_tags")

    def test_case_mismatched_closing_tag_still_extracts(self):
        assert parse_final_answer("<final_answer>42</FINAL_ANSWER>") == ("42", "final_answer")


class TestInvokeResult:
    """The returned dict, and what downstream reads from it."""

    def test_result_and_source_documents(self):
        chain, _, _ = make_chain()
        out = chain.invoke("q")
        # Raw by default, tags included: that is what the recorded baseline scored (D4b).
        assert out["result"] == "<final_answer>11.2 billion</final_answer>"
        assert out["source_documents"] == [
            {"excerpt": "chunk 0", "score": 0.9},
            {"excerpt": "chunk 1", "score": 0.8},
        ]

    def test_source_document_keys_are_exactly_excerpt_and_score(self):
        # evaluation.py and the DSPy trainset builder both read `excerpt` and fail silently if it
        # is renamed.
        chain, _, _ = make_chain()
        for doc in chain.invoke("q")["source_documents"]:
            assert set(doc) == {"excerpt", "score"}

    def test_usage_and_parse_path_are_reported(self):
        chain, _, _ = make_chain()
        out = chain.invoke("q")
        assert out["usage"] == CONVERSE_OK["usage"]
        assert out["parse_path"] == "final_answer"

    def test_parse_path_surfaces_the_silent_no_tag_case(self):
        chain, _, generation = make_chain()
        generation.converse.return_value = {
            "output": {"message": {"content": [{"text": "untagged answer"}]}},
            "usage": {},
        }
        out = chain.invoke("q")
        assert out["parse_path"] == "no_tag"
        assert out["result"] == "untagged answer"

    def test_exactly_two_bedrock_calls(self):
        chain, retrieval, generation = make_chain()
        chain.invoke("q")
        assert retrieval.retrieve.call_count == 1
        assert generation.converse.call_count == 1

    def test_invoke_keeps_no_per_question_state(self):
        # One shared instance serves 20 workers, so nothing may accumulate between calls (D11).
        chain, _, _ = make_chain()
        first = chain.invoke("q1")
        second = chain.invoke("q2")
        assert first["source_documents"] == second["source_documents"]
        assert len(second["source_documents"]) == 2


class TestAnswerTagStripping:
    """`strip_answer_tags` selects baseline reproduction or the fixed behavior (D4b).

    The recorded runs scored answers with the `<final_answer>` tags still in them, because the
    framework's parser ran per streamed chunk and no single chunk held a tag. Reproducing that is
    what keeps L4 a no-op on answer text, so stripping is off by default and lands at L5.
    """

    def test_default_returns_the_raw_response_with_tags(self):
        chain, _, _ = make_chain()
        assert chain.strip_answer_tags is False
        assert chain.invoke("q")["result"] == "<final_answer>11.2 billion</final_answer>"

    def test_flag_on_returns_the_parsed_answer(self):
        chain, _, _ = make_chain(strip_answer_tags=True)
        assert chain.invoke("q")["result"] == "11.2 billion"

    def test_parse_path_is_reported_regardless_of_the_flag(self):
        # The §7.2 counters have to work before the behavior changes, so the path is computed
        # either way and only the returned text depends on the flag.
        raw = {
            "output": {"message": {"content": [{"text": "<final_answer>  </final_answer>"}]}},
            "usage": {},
        }
        for strip in (False, True):
            chain, _, generation = make_chain(strip_answer_tags=strip)
            generation.converse.return_value = raw
            assert chain.invoke("q")["parse_path"] == "whitespace_tags"

    def test_raw_default_preserves_leading_and_trailing_whitespace(self):
        # The streamed concatenation was verbatim, so the baseline answer text was not stripped.
        chain, _, generation = make_chain()
        generation.converse.return_value = {
            "output": {"message": {"content": [{"text": "\n<final_answer>\nbody\n</final_answer>"}]}},
            "usage": {},
        }
        assert chain.invoke("q")["result"] == "\n<final_answer>\nbody\n</final_answer>"


class TestDegradedResponses:
    """Empty and malformed responses."""

    def test_empty_retrieval_still_answers(self):
        chain, retrieval, generation = make_chain()
        retrieval.retrieve.return_value = {"retrievalResults": []}
        out = chain.invoke("q")
        assert out["source_documents"] == []
        text = generation.converse.call_args.kwargs["messages"][0]["content"][0]["text"]
        assert "<documents>\n\n</documents>" in text

    def test_retrieve_response_without_the_results_key(self):
        chain, retrieval, _ = make_chain()
        retrieval.retrieve.return_value = {}
        assert chain.invoke("q")["source_documents"] == []

    def test_retrieval_result_missing_content(self):
        chain, retrieval, _ = make_chain()
        retrieval.retrieve.return_value = {"retrievalResults": [{"score": 0.3}]}
        assert chain.invoke("q")["source_documents"] == [{"excerpt": "", "score": 0.3}]

    def test_retrieval_result_missing_score(self):
        chain, retrieval, _ = make_chain()
        retrieval.retrieve.return_value = {"retrievalResults": [{"content": {"text": "t"}}]}
        out = chain.invoke("q")
        assert out["source_documents"] == [{"excerpt": "t", "score": None}]

    def test_malformed_converse_response_raises_rather_than_scoring_a_blank(self):
        # A silently empty answer would be scored as a wrong answer. Raising surfaces it.
        chain, _, generation = make_chain()
        generation.converse.return_value = {"usage": {}}
        with pytest.raises(KeyError):
            chain.invoke("q")

    def test_converse_response_without_usage(self):
        chain, _, generation = make_chain()
        generation.converse.return_value = {"output": CONVERSE_OK["output"]}
        assert chain.invoke("q")["usage"] == {}


class TestToolEntryPoint:
    """The @tool surface, and that the measured path does not go through an agent (Task 14b)."""

    def test_direct_call_matches_invoke(self):
        chain, _, _ = make_chain()
        tool_fn = make_kb_rag_tool(chain)
        assert tool_fn("q") == chain.invoke("q")

    def test_direct_call_makes_exactly_two_bedrock_calls_and_no_agent_loop(self):
        chain, retrieval, generation = make_chain()
        tool_fn = make_kb_rag_tool(chain)
        tool_fn("q")
        assert retrieval.retrieve.call_count == 1
        assert generation.converse.call_count == 1

    def test_registers_with_an_agent(self):
        # The direct-call guarantee rests on DecoratedFunctionTool.__call__ forwarding to the
        # undecorated function, a Strands API contract. This test is what detects an upgrade
        # breaking it (NFR-5).
        from strands import Agent

        chain, _, _ = make_chain()
        tool_fn = make_kb_rag_tool(chain)
        assert tool_fn.tool_name == "kb_rag_answer"
        agent = Agent(tools=[tool_fn])
        assert "kb_rag_answer" in agent.tool_registry.registry

    def test_factory_returns_independent_tools_per_chain(self):
        # A module-level decorator over a global chain would pin the first experiment's kb_id.
        first, first_retrieval, _ = make_chain(kb_id="KB_A")
        second, second_retrieval, _ = make_chain(kb_id="KB_B")
        make_kb_rag_tool(first)("q")
        make_kb_rag_tool(second)("q")
        assert first_retrieval.retrieve.call_args.kwargs["knowledgeBaseId"] == "KB_A"
        assert second_retrieval.retrieve.call_args.kwargs["knowledgeBaseId"] == "KB_B"


class TestModuleConstants:
    """The constants are the migration's contract with the prompt, so pin their content."""

    def test_user_template_is_the_legacy_qa_template(self):
        assert USER_QA_TEMPLATE == "\n<documents>\n{context}\n</documents>\n\n<question>\n{question}\n</question>\n"

    def test_default_system_prompt_has_no_topic_gate_and_no_thinking_block(self):
        assert "{persona}" in DEFAULT_SYSTEM_PROMPT
        assert "search_topics" not in DEFAULT_SYSTEM_PROMPT
        assert "<thinking>" not in DEFAULT_SYSTEM_PROMPT
        assert "<answer>" not in DEFAULT_SYSTEM_PROMPT

    def test_output_contract_names_the_tag_the_parser_strips(self):
        assert "<final_answer>" in OUTPUT_FORMAT_CONTRACT
        assert "</final_answer>" in OUTPUT_FORMAT_CONTRACT
