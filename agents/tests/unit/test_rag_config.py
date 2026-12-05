"""Unit tests for the L2 additive config: the `rag` block, DSConfig.get_rag_config,
the ExperimentConfig.persona field, and the invariant that persona is not a swept
dimension. Every value under test is unread by the live pipeline in L2; these tests
pin its shape so the later chain landing can rely on it.
"""

from ds_agent.config.ds_config import get_agent_priors
from shared.config import DSConfig
from shared.models import ExperimentConfig

# The optimizing agent's search space is the `agent_priors` section of config.json's
# hyperparameters array (the former agent_priors.json was consolidated into
# config.json), NOT ExperimentConfig's field set. Persona must not appear here.


def _load_priors() -> dict:
    return get_agent_priors()


class TestRagConfig:
    """The rag block and its getter."""

    def test_get_rag_config_returns_persona(self):
        cfg = DSConfig.__new__(DSConfig)
        rag = cfg.get_rag_config()
        assert "persona" in rag
        assert isinstance(rag["persona"], str)
        assert rag["persona"], "persona default must be non-empty"

    def test_config_json_has_rag_block(self):
        data = DSConfig._load_config_file()
        assert "rag" in data
        assert data["rag"].get("persona")


class TestExperimentConfigPersona:
    """The persona field on the experiment record."""

    def test_persona_defaults_empty(self):
        exp = ExperimentConfig(generator_model="claude-sonnet-v4.5")
        assert exp.persona == ""

    def test_persona_accepts_value(self):
        exp = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="analyst")
        assert exp.persona == "analyst"

    def test_persona_does_not_trigger_kb_rebuild(self):
        base = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="a")
        other = ExperimentConfig(generator_model="claude-sonnet-v4.5", persona="b")
        assert other.needs_new_kb(base) is False


class TestPersonaNotSwept:
    """Persona is one value per run, never a dimension the optimizer varies."""

    def test_agent_priors_dimension_count_unchanged(self):
        priors = _load_priors()
        names = [h.get("name") for h in priors.get("hyperparameters", [])]
        assert "persona" not in names
        assert len(names) == 12, f"expected 12 dimensions, got {len(names)}: {names}"


class TestAgentPriorsConsolidation:
    """Guard: get_agent_priors() reads the config.json `agent_priors` section via the
    JSONC-aware loader. Proves it does not choke on config.json's `//`
    comments and silently fall back to an empty dict.
    """

    def test_get_agent_priors_returns_non_empty_hyperparameters(self):
        priors = get_agent_priors()
        assert priors, "agent_priors must load from config.json, not fall back to {}"
        hyperparameters = priors.get("hyperparameters", [])
        assert hyperparameters, "hyperparameters must be present (proves // comments were stripped)"
        retriever_k = next(h for h in hyperparameters if h["name"] == "retriever_k")
        assert retriever_k["range"] == [1, 50]
