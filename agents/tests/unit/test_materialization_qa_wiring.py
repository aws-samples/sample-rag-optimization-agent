"""How the materialization orchestrator wires the Q&A run onto shared.kb_rag.

The Q&A path is the only place in the pipeline that talks to the generator, and it changed
three things about it that no other test covers:

1. **One shared chain, not one per worker.** The list of twenty legacy chains existed only to
   give each worker its own ``source_documents`` accumulator. ``KnowledgeBaseRag`` accumulates
   nothing, so a single instance serves every worker.
2. **``retrieved_contexts`` is this question's retrieval, whole.** The ``all_docs[-retriever_k:]``
   slice it replaces took the tail of an accumulator, which spliced passages retrieved for other
   questions into 70 of the 820 recorded baseline questions.
3. **Temperature is sent only when a model entry declares one.** No entry in ``config.json`` does,
   which is what reproduces the recorded baseline rather than a missing value.

The chain itself is faked. These tests pin the orchestrator's argument resolution and its handling
of what ``invoke`` returns, not Bedrock behavior, which ``test_kb_rag`` covers.
"""

import pytest

from shared.kb_rag import SizeLimitError
from shared.materialization_orchestrator import MaterializationOrchestrator
from shared.models import ExperimentConfig

KB_ID = "TESTKB00001"


class FakeChain:
    """Stands in for KnowledgeBaseRag, recording construction and every invoke."""

    instances = []
    usage_per_call = {}

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.questions = []
        self.model_id = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
        FakeChain.instances.append(self)

    def invoke(self, question, number_of_results=None):
        """Return a retrieval whose excerpts name the question, so splices are visible."""
        self.questions.append(question)
        k = number_of_results or self.kwargs["retriever_k"]
        return {
            "result": f"answer to {question}",
            "source_documents": [
                {"excerpt": f"{question} passage {i}", "score": 0.9 - 0.1 * i}
                for i in range(k)
            ],
            "usage": dict(FakeChain.usage_per_call),
            "parse_path": "final_answer",
        }


@pytest.fixture(autouse=True)
def fake_chain(monkeypatch):
    """Replace KnowledgeBaseRag in the orchestrator's namespace and reset the recorder."""
    FakeChain.instances = []
    FakeChain.usage_per_call = {}
    monkeypatch.setattr(
        "shared.materialization_orchestrator.KnowledgeBaseRag", FakeChain
    )
    return FakeChain


@pytest.fixture
def orchestrator():
    """A minimally constructed orchestrator; the constructor only stores its arguments."""
    from shared.config import DSConfig

    return MaterializationOrchestrator(config=DSConfig(), session_id="test-session")


def _questions(count):
    """Return ``count`` distinct Q&A pairs."""
    return [
        {"question": f"q{i}", "ground_truth_answer": f"gt{i}"} for i in range(count)
    ]


class TestOneSharedChain:
    """The per-worker chain list is gone."""

    def test_exactly_one_chain_is_built(self, orchestrator):
        orchestrator._run_qa_against_kb(
            questions=_questions(40),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        assert len(FakeChain.instances) == 1, (
            f"built {len(FakeChain.instances)} chains; the shared-instance contract is one per "
            "experiment regardless of worker count"
        )

    def test_every_question_reaches_the_chain(self, orchestrator):
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(40),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        assert len(results) == 40
        # The warmup re-sends the first question, so it is seen twice by design.
        assert sorted(set(FakeChain.instances[0].questions)) == sorted(
            f"q{i}" for i in range(40)
        )

    def test_answers_stay_in_input_order(self, orchestrator):
        """Completion order is arbitrary under the executor; the returned list is not."""
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(30),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        assert [r["question"] for r in results] == [f"q{i}" for i in range(30)]
        assert [r["generated_answer"] for r in results] == [
            f"answer to q{i}" for i in range(30)
        ]
        assert [r["ground_truth_answer"] for r in results] == [
            f"gt{i}" for i in range(30)
        ]

    def test_no_internal_index_key_leaks(self, orchestrator):
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(5),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        assert all("_idx" not in r for r in results)


class TestNoContextSplicing:
    """The slice that borrowed other questions' passages is gone."""

    def test_every_context_belongs_to_its_own_question(self, orchestrator):
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(40),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", retriever_k=20
            ),
            phase="materialize_1",
        )
        foreign = [
            (r["question"], ctx["excerpt"])
            for r in results
            for ctx in r["retrieved_contexts"]
            if not ctx["excerpt"].startswith(r["question"] + " ")
        ]
        assert not foreign, f"passages retrieved for another question: {foreign[:5]}"

    def test_contexts_are_returned_whole(self, orchestrator):
        """The old slice silently truncated; a short retrieval must survive intact."""
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(3),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", retriever_k=7
            ),
            phase="materialize_1",
        )
        assert [len(r["retrieved_contexts"]) for r in results] == [7, 7, 7]

    def test_scores_stay_in_descending_order(self, orchestrator):
        """A leading low-scoring block was the splice signature; there must be none."""
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(20),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", retriever_k=10
            ),
            phase="materialize_1",
        )
        for r in results:
            scores = [c["score"] for c in r["retrieved_contexts"]]
            assert scores == sorted(
                scores, reverse=True
            ), f"{r['question']} scores: {scores}"


class TestChainArguments:
    """What the orchestrator resolves before constructing the chain."""

    def _build(self, orchestrator, **overrides):
        """Run one question and return the kwargs the chain was constructed with."""
        orchestrator._run_qa_against_kb(
            questions=_questions(1),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", **overrides
            ),
            phase="materialize_1",
        )
        return FakeChain.instances[0].kwargs

    def test_model_id_is_resolved_from_the_alias(self, orchestrator):
        """The chain takes a Bedrock model id, not the config.json alias."""
        model = self._build(orchestrator)["model"]
        assert model.model_id.startswith("us.anthropic.claude-sonnet-4-5")
        assert model.model_id != "claude-sonnet-v4.5"
        assert model.model_name == "claude-sonnet-v4.5"

    def test_kb_and_retrieval_settings_are_passed_not_env(
        self, orchestrator, monkeypatch
    ):
        """The env vars the old chain read must not be written on the way through."""
        for name in (
            "KNOWLEDGE_BASE_ID",
            "KNOWLEDGE_BASE_K",
            "KNOWLEDGE_BASE_SEARCH_TYPE",
        ):
            monkeypatch.delenv(name, raising=False)

        kwargs = self._build(orchestrator, retriever_k=25, search_type="HYBRID")

        assert kwargs["kb_id"] == KB_ID
        assert kwargs["retriever_k"] == 25
        assert kwargs["search_type"] == "HYBRID"

        import os

        leaked = [
            name
            for name in (
                "KNOWLEDGE_BASE_ID",
                "KNOWLEDGE_BASE_K",
                "KNOWLEDGE_BASE_SEARCH_TYPE",
            )
            if name in os.environ
        ]
        assert not leaked, f"orchestrator still writes KB env vars: {leaked}"

    def test_prompt_template_is_passed_as_the_system_prompt(self, orchestrator):
        kwargs = self._build(
            orchestrator, prompt_template="You are a financial analyst."
        )
        assert kwargs["system_prompt"] == "You are a financial analyst."

    def test_empty_prompt_template_is_passed_through(self, orchestrator):
        """The fallback belongs to KnowledgeBaseRag, so the orchestrator must not substitute."""
        kwargs = self._build(orchestrator)
        assert kwargs["system_prompt"] == ""


class TestPersonaResolution:
    """ExperimentConfig wins; an empty value falls back to config.json's rag block."""

    def test_experiment_persona_wins(self, orchestrator):
        orchestrator._run_qa_against_kb(
            questions=_questions(1),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", persona="financial analyst"
            ),
            phase="materialize_1",
        )
        assert FakeChain.instances[0].kwargs["persona"] == "financial analyst"

    def test_empty_persona_falls_back_to_config(self, orchestrator):
        orchestrator._run_qa_against_kb(
            questions=_questions(1),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        expected = orchestrator.config.get_rag_config()["persona"]
        assert (
            expected
        ), "config.json rag.persona must be non-empty for this fallback to mean anything"
        assert FakeChain.instances[0].kwargs["persona"] == expected


class TestInferenceParameters:
    """Each inference parameter comes from the model entry, or from ModelConfig's default."""

    def _model(self, orchestrator, **overrides):
        """Run one question and return the ModelConfig the chain was constructed with."""
        orchestrator._run_qa_against_kb(
            questions=_questions(1),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", **overrides
            ),
            phase="materialize_1",
        )
        return FakeChain.instances[0].kwargs["model"]

    def test_declared_parameters_come_from_the_entry(self, orchestrator):
        """max_tokens and thinking are declared, so the entry supplies them, not a default."""
        parameters = orchestrator.config.get_llm_entry_for_model("claude-sonnet-v4.5")[
            "parameters"
        ]
        model = self._model(orchestrator)
        assert model.max_tokens == parameters["max_tokens"]
        assert model.thinking == parameters["thinking"]

    def test_temperature_is_absent_when_the_entry_declares_none(self, orchestrator):
        """This is the live config and therefore the baseline-parity case."""
        parameters = orchestrator.config.get_llm_entry_for_model("claude-sonnet-v4.5")[
            "parameters"
        ]
        assert "temperature" not in parameters, (
            "config.json now declares a temperature; this test's premise changed, and so did "
            "parity with the recorded baseline"
        )
        model = self._model(orchestrator)
        assert model.temperature is None
        assert "temperature" not in model.inference_config()

    def test_declared_temperature_is_forwarded(self, orchestrator, monkeypatch):
        """Uncommenting parameters.temperature must reach the chain without further edits."""
        real = orchestrator.config.get_llm_entry_for_model

        def with_temperature(model_name):
            entry = real(model_name)
            entry["parameters"] = {**entry["parameters"], "temperature": 0.0}
            return entry

        monkeypatch.setattr(
            orchestrator.config, "get_llm_entry_for_model", with_temperature
        )
        model = self._model(orchestrator)
        assert model.temperature == 0.0
        assert model.inference_config()["temperature"] == 0.0

    def test_experiment_temperature_is_not_forwarded(self, orchestrator):
        """ExperimentConfig.temperature is a swept dimension the chain never received.

        The optimizer records it and the chain this replaces dropped it, so forwarding it here
        would be a behavior change disguised as a migration. It stays unsent until its own landing.
        """
        model = self._model(orchestrator, temperature=0.7)
        assert model.temperature is None
        assert "temperature" not in model.inference_config()


class _SizeLimitingChain(FakeChain):
    """A chain that overflows the 1 MB cap above a breadth threshold, succeeds at or below it.

    ``always_overflow_q`` names a question that overflows at every breadth (to exercise the
    floor-exhaustion skip on one question while others answer).
    """

    fits_at_or_below = 15
    always_overflow_q = None

    def invoke(self, question, number_of_results=None):
        n = number_of_results or self.kwargs["retriever_k"]
        if (
            question == _SizeLimitingChain.always_overflow_q
            or n > _SizeLimitingChain.fits_at_or_below
        ):
            raise SizeLimitError(f"over 1 MB at numberOfResults={n}")
        return super().invoke(question, number_of_results=n)


class TestAdaptiveFallback:
    """A question over 1 MB retries at a lower breadth, keeps its pair, and is logged."""

    @pytest.fixture(autouse=True)
    def size_limiting_chain(self, monkeypatch):
        _SizeLimitingChain.instances = []
        monkeypatch.setattr(_SizeLimitingChain, "fits_at_or_below", 15)
        monkeypatch.setattr(_SizeLimitingChain, "always_overflow_q", None)
        monkeypatch.setattr(
            "shared.materialization_orchestrator.KnowledgeBaseRag", _SizeLimitingChain
        )
        return _SizeLimitingChain

    def test_overflowing_question_is_answered_at_reduced_breadth(self, orchestrator):
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(3),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", retriever_k=35
            ),
            phase="materialize_1",
        )
        # Every pair is kept despite the overflow at 35 (fallback 35 -> 25 -> 15 fits).
        assert len(results) == 3
        assert [r["question"] for r in results] == ["q0", "q1", "q2"]
        # The answer came back at the reduced breadth (15), not the full 35.
        assert all(len(r["retrieved_contexts"]) == 15 for r in results)
        # The per-call resilience summary records the reduction (35 -> 15) with no skip.
        assert _resilience["reduction_count"] >= 1
        assert _resilience["skip_count"] == 0
        reduction = _resilience["reductions"][0]
        assert reduction["original_number_of_results"] == 35
        assert reduction["reduced_to"] == 15

    def test_floor_exhausted_question_is_skipped_not_raised(
        self, orchestrator, monkeypatch
    ):
        # q1 overflows at every breadth (even the floor); q0 and q2 answer. The run must NOT raise:
        # q1 is skipped and the remaining pairs are returned — never a zeroed experiment.
        monkeypatch.setattr(_SizeLimitingChain, "always_overflow_q", "q1")
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(3),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(
                generator_model="claude-sonnet-v4.5", retriever_k=35
            ),
            phase="materialize_1",
        )
        assert [r["question"] for r in results] == ["q0", "q2"]
        assert all("_skipped" not in r for r in results)
        # The skipped q1 is recorded in the resilience summary (not lost).
        assert _resilience["skip_count"] == 1
        assert _resilience["skips"][0]["q_index"] == 1

    def test_all_questions_skipped_raises_distinctly(self, orchestrator, monkeypatch):
        # Nothing fits even at the floor: EVERY question is skipped, so there is nothing to score.
        # A composite of 0.0 there would be misleading, so the phase fails distinctly.
        monkeypatch.setattr(_SizeLimitingChain, "fits_at_or_below", 0)
        with pytest.raises(
            RuntimeError, match="overflowed 1 MB at the retrieval floor"
        ):
            orchestrator._run_qa_against_kb(
                questions=_questions(2),
                kb_id=KB_ID,
                experiment_config=ExperimentConfig(
                    generator_model="claude-sonnet-v4.5", retriever_k=35
                ),
                phase="materialize_1",
            )


class TestRagGenerationTokenRecord:
    """One rag_generation record per experiment, summed over every generation call."""

    def _observed(self, questions, usage):
        """Run the Q&A path with an enabled ledger and return its records."""
        from shared.config import DSConfig
        from shared.observability import Observability

        FakeChain.usage_per_call = usage
        obs = Observability("test-session")
        orchestrator = MaterializationOrchestrator(
            config=DSConfig(),
            session_id="test-session",
            observability=obs,
            experiment_id="exp-001",
        )
        orchestrator._run_qa_against_kb(
            questions=_questions(questions),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        self.payload = obs.rollup()
        return self.payload["records"], FakeChain.instances[0]

    def test_total_equals_the_sum_over_generation_calls(self):
        records, chain = self._observed(
            questions=10, usage={"inputTokens": 100, "outputTokens": 20}
        )
        # The warmup re-sends q0, so calls = questions + 1; the total must follow the
        # calls, not the question count, or the warmup's tokens go unbilled.
        calls = len(chain.questions)
        assert calls == 11
        rag = [r for r in records if r["role"] == "rag_generation"]
        assert len(rag) == 1, "one record per experiment, not one per question"
        assert rag[0]["input_tokens"] == 100 * calls
        assert rag[0]["output_tokens"] == 20 * calls
        assert rag[0]["experiment_id"] == "exp-001"
        assert rag[0]["exactness"] == "exact"

    def test_generation_is_booked_under_the_phase_it_ran_in(self):
        # The judge records for the same answers carry the materialize phase, so the
        # generation cost must too, or by_phase_usd splits one experiment in two.
        records, _chain = self._observed(
            questions=3, usage={"inputTokens": 10, "outputTokens": 2}
        )
        rag = [r for r in records if r["role"] == "rag_generation"]
        assert rag[0]["phase"] == "materialize_1"
        assert self.payload["rollup"]["by_phase_usd"].keys() == {"materialize_1"}

    def test_responses_without_usage_are_noted_as_a_gap(self):
        # No response carried a usage block. A cost-less record would merge into the
        # other split's priced record under the same key, so it is a degradation.
        records, _chain = self._observed(questions=5, usage={})
        assert [r for r in records if r["role"] == "rag_generation"] == []
        flagged = [
            d for d in self.payload["degradations"] if d["reason"] == "usage_missing"
        ]
        assert len(flagged) == 1
        assert flagged[0]["phase"] == "materialize_1"
        assert flagged[0]["role"] == "rag_generation"
        assert flagged[0]["count"] == 5

    def test_partly_missing_usage_books_the_rest_and_flags_the_gap(self):
        # Only some responses carried usage: the measured tokens are recorded, and the
        # rest are noted as a gap so the total is not read as complete.
        from shared.config import DSConfig
        from shared.observability import Observability

        FakeChain.usage_per_call = {"inputTokens": 10, "outputTokens": 2}
        obs = Observability("test-session")
        orchestrator = MaterializationOrchestrator(
            config=DSConfig(),
            session_id="test-session",
            observability=obs,
            experiment_id="exp-001",
        )
        original = FakeChain.invoke
        calls = {"n": 0}

        def every_other_without_usage(chain, question, number_of_results=None):
            out = original(chain, question, number_of_results)
            calls["n"] += 1
            if calls["n"] % 2 == 0:
                out["usage"] = {}
            return out

        FakeChain.invoke = every_other_without_usage
        try:
            orchestrator._run_qa_against_kb(
                questions=_questions(4),
                kb_id=KB_ID,
                experiment_config=ExperimentConfig(
                    generator_model="claude-sonnet-v4.5"
                ),
                phase="materialize_1",
            )
        finally:
            FakeChain.invoke = original
        payload = obs.rollup()
        rag = [r for r in payload["records"] if r["role"] == "rag_generation"]
        assert len(rag) == 1 and rag[0]["input_tokens"] > 0
        flagged = [d for d in payload["degradations"] if d["reason"] == "usage_missing"]
        assert len(flagged) == 1
        assert 0 < flagged[0]["count"] < 4
        assert flagged[0]["details"] == {"answered": 4}

    def test_no_questions_flags_nothing(self):
        records, _chain = self._observed(questions=0, usage={})
        assert records == []
        assert self.payload["degradations"] == []

    def test_usage_is_stripped_from_the_returned_answers(self):
        # "usage" is popped as it is summed, so it never travels into the answer
        # dicts that get persisted and fed to the judge.
        from shared.config import DSConfig

        FakeChain.usage_per_call = {"inputTokens": 7, "outputTokens": 3}
        orchestrator = MaterializationOrchestrator(
            config=DSConfig(), session_id="test-session"
        )
        results, _resilience = orchestrator._run_qa_against_kb(
            questions=_questions(3),
            kb_id=KB_ID,
            experiment_config=ExperimentConfig(generator_model="claude-sonnet-v4.5"),
            phase="materialize_1",
        )
        assert all("usage" not in r for r in results)
