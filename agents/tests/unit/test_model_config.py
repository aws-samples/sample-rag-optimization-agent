"""Lock ModelConfig as the one owner of a model's inference parameters.

config.json declares these per llm entry. Before ModelConfig they were also module constants in
kb_rag.py and a hand-listed tuple in the orchestrator, so a model entry that omitted one silently
got another module's value. These tests fail if a second source reappears.
"""

import pytest
from pydantic import ValidationError

from shared.config import DSConfig
from shared.models import ModelConfig

SONNET_ID = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


class TestDefaults:
    """What an entry that declares no parameters falls back to."""

    def test_defaults_match_the_recorded_baseline(self):
        model = ModelConfig(model_id=SONNET_ID)
        assert model.max_tokens == 32000
        assert model.thinking == {"type": "disabled"}
        assert model.temperature is None, (
            "a temperature default here would change the wire request: the recorded runs sent "
            "none and let Bedrock apply its own"
        )

    def test_thinking_default_is_not_shared_between_instances(self):
        """A mutable default must not be one dict handed to every model."""
        first, second = ModelConfig(model_id="a"), ModelConfig(model_id="b")
        first.thinking["type"] = "enabled"
        assert second.thinking == {"type": "disabled"}

    def test_model_id_is_required(self):
        with pytest.raises(ValidationError):
            ModelConfig()


class TestFromLlmEntry:
    """Resolving a DSConfig.get_llm_entry_for_model result."""

    def test_declared_parameters_win_over_the_defaults(self):
        model = ModelConfig.from_llm_entry(
            {
                "model_id": SONNET_ID,
                "model_name": "claude-sonnet-v4.5",
                "parameters": {"max_tokens": 4096, "temperature": 0.3, "thinking": {}},
            }
        )
        assert (model.max_tokens, model.temperature, model.thinking) == (4096, 0.3, {})

    def test_an_omitted_parameter_falls_back_rather_than_raising(self):
        model = ModelConfig.from_llm_entry({"model_id": SONNET_ID, "parameters": {}})
        assert model.max_tokens == 32000
        assert model.temperature is None

    def test_a_missing_parameters_block_is_treated_as_empty(self):
        assert ModelConfig.from_llm_entry({"model_id": SONNET_ID}).max_tokens == 32000

    def test_non_inference_keys_in_the_block_are_ignored(self):
        """config.json carries keys ModelConfig does not model; they must not reach the wire."""
        model = ModelConfig.from_llm_entry(
            {"model_id": SONNET_ID, "parameters": {"top_p": 0.95, "stop_sequences": []}}
        )
        assert "top_p" not in model.inference_config()
        assert not hasattr(model, "top_p")

    def test_every_live_config_entry_resolves(self):
        """The real config.json, so a new entry that breaks the contract fails here."""
        entries = DSConfig._load_config_file().get("llm", [])
        assert entries, "config.json parsed to no llm entries; the loader is returning {}"
        for entry in entries:
            model = ModelConfig.from_llm_entry(entry)
            assert model.model_id, f"{entry.get('model_name')} resolved to an empty model_id"
            assert model.max_tokens > 0


class TestRequestBlocks:
    """Converse splits these two apart, and they are not interchangeable."""

    def test_inference_config_carries_the_generation_limits(self):
        model = ModelConfig(model_id=SONNET_ID, max_tokens=100, temperature=0.5)
        assert model.inference_config() == {"maxTokens": 100, "temperature": 0.5}

    def test_inference_config_omits_an_unset_temperature(self):
        assert ModelConfig(model_id=SONNET_ID).inference_config() == {"maxTokens": 32000}

    def test_inference_config_never_carries_thinking(self):
        """thinking inside inferenceConfig is rejected by the Converse API."""
        assert "thinking" not in ModelConfig(model_id=SONNET_ID).inference_config()

    def test_model_request_fields_carries_thinking(self):
        model = ModelConfig(model_id=SONNET_ID, thinking={"type": "enabled", "budget_tokens": 1024})
        assert model.model_request_fields() == {
            "thinking": {"type": "enabled", "budget_tokens": 1024}
        }

    def test_empty_thinking_yields_no_block_at_all(self):
        """The caller omits additionalModelRequestFields entirely rather than sending an empty one."""
        assert ModelConfig(model_id=SONNET_ID, thinking={}).model_request_fields() == {}


class TestValidation:
    """Bounds that would otherwise surface as a Bedrock error mid-experiment."""

    @pytest.mark.parametrize("max_tokens", [0, -1])
    def test_max_tokens_must_be_positive(self, max_tokens):
        with pytest.raises(ValidationError):
            ModelConfig(model_id=SONNET_ID, max_tokens=max_tokens)

    @pytest.mark.parametrize("temperature", [-0.1, 1.1])
    def test_temperature_stays_in_range(self, temperature):
        with pytest.raises(ValidationError):
            ModelConfig(model_id=SONNET_ID, temperature=temperature)
