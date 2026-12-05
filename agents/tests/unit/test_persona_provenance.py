"""Pin the persona's one source: the EDA Agent, carried on ExperimentConfig.

Before this, ExperimentConfig.persona documented itself as derived from Context.task_description
while no code derived it, the EDA Agent was never asked for one, and every recorded run therefore
fell back to config.json's generic value. These tests fail if the agent stops being asked, or if
the value stops reaching the chain.
"""

import json

import pytest

from shared.config import DSConfig
from shared.models import ExperimentConfig

TASK = "Answer employee questions about internal IT systems from the helpdesk runbooks"


@pytest.fixture
def eda_agent():
    """An initial_build EDA agent with a task description, built without touching Bedrock."""
    from ds_agent.agents.eda_agent import EDAAgent

    agent = object.__new__(EDAAgent)
    agent.mode = "initial_build"
    agent.ctx = type("Ctx", (), {"task_description": TASK, "split_results": {}})()
    return agent


class TestTheAgentIsAskedForIt:
    """A field the schema never names is a field the model never returns."""

    def test_the_initial_build_schema_names_persona(self, eda_agent):
        schema = eda_agent._output()
        assert "persona" in schema, (
            "the initial_build output schema no longer asks for a persona, so ExperimentConfig."
            "persona will arrive empty and every run falls back to config.json's generic value"
        )

    def test_the_schema_asks_for_a_role_not_a_task_sentence(self, eda_agent):
        """The reviewer's point: the useful form is the task expressed as a role."""
        schema = eda_agent._output().lower()
        assert "role" in schema
        assert "noun phrase" in schema

    def test_split_exploration_is_not_asked_for_a_persona(self, eda_agent):
        """It coerces into SplitRecommendation, which has no persona field."""
        eda_agent.mode = "split_exploration"
        assert "persona" not in eda_agent._output()

    def test_the_task_description_reaches_the_agent(self, eda_agent):
        """The persona is derived from this, so it has to be in the prompt."""
        assert TASK in eda_agent._user()


class TestItSurvivesTheModelBoundary:
    """ExperimentConfig is what crosses into pipeline_state.json."""

    def test_an_agent_supplied_persona_is_kept(self):
        config = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="IT support assistant")
        assert config.persona == "IT support assistant"

    def test_it_round_trips_through_the_serialised_state(self):
        """pipeline_state.json stores the dump, so the persona has to survive it."""
        config = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="financial analyst")
        restored = ExperimentConfig(**json.loads(json.dumps(config.model_dump())))
        assert restored.persona == "financial analyst"

    def test_it_is_not_an_ingestion_field(self):
        """Changing the persona must not trigger a knowledge base rebuild."""
        base = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="")
        with_persona = ExperimentConfig(
            generator_model="claude-sonnet-v4.5", persona="IT support assistant"
        )
        assert not with_persona.needs_new_kb(base)


class TestTheFallbackIsTheLastResort:
    """An empty persona still resolves, because a blank <persona> element is worse."""

    def test_config_json_supplies_a_non_empty_fallback(self):
        assert DSConfig().get_rag_config()["persona"], (
            "an empty fallback renders <persona></persona> into the system prompt"
        )

    def test_the_agent_value_wins_over_the_fallback(self):
        """Mirrors the resolution in MaterializationOrchestrator._run_qa_against_kb."""
        fallback = DSConfig().get_rag_config()["persona"]
        config = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="IT support assistant")
        assert (config.persona or fallback) == "IT support assistant"

    def test_an_empty_persona_falls_back(self):
        fallback = DSConfig().get_rag_config()["persona"]
        config = ExperimentConfig(generator_model="claude-sonnet-v4.5")
        assert (config.persona or fallback) == fallback
