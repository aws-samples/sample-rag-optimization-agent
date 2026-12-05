"""The key contract between ExperimentConfig.to_ingestion_config() and the ingestion workflow.

The workflow used to read every ingestion parameter as ``config.get(key, <literal>)``, which put a
second copy of each default next to the one already declared on the ExperimentConfig field. Nothing
tested that the producer actually supplies those keys, so the two copies were free to drift and the
fallbacks were unreachable dead weight — except for two, which were the ONLY source of their value.

Those reads are now subscripts, so a producer that stops supplying a key raises instead of silently
substituting a stale default. These tests pin the contract that makes that safe: for every chunking
strategy, to_ingestion_config() emits exactly the keys the workflow subscripts.

The two survivors are pinned separately. hierarchical_overlap_tokens and semantic_buffer_size have
no ExperimentConfig field at all, so their literals are load-bearing and must NOT become subscripts.
"""

import pytest

from shared.ingestion_workflow import BedrockKBIngestionWorkflow
from shared.models import ExperimentConfig

# Keys each strategy's branch reads by subscript, in _compute_config_fingerprint and
# _build_chunking_api_config. A KeyError here means the producer and consumer disagree.
SUBSCRIPTED_KEYS = {
    "FIXED_SIZE": ["embedding_model", "chunking_strategy", "chunk_size_tokens", "chunk_overlap_pct"],
    "HIERARCHICAL": [
        "embedding_model",
        "chunking_strategy",
        "hierarchical_parent_tokens",
        "hierarchical_child_tokens",
    ],
    "SEMANTIC": [
        "embedding_model",
        "chunking_strategy",
        "semantic_max_tokens",
        "semantic_breakpoint_threshold",
    ],
}

# These have no ExperimentConfig field, so to_ingestion_config() cannot emit them and the
# workflow's literal is the only source of the value Bedrock receives.
UNOWNED_KEYS = ["hierarchical_overlap_tokens", "semantic_buffer_size"]


@pytest.fixture
def workflow():
    """A workflow instance used only for its two pure config functions."""
    return BedrockKBIngestionWorkflow.__new__(BedrockKBIngestionWorkflow)


def _config(strategy):
    """An ExperimentConfig set to one chunking strategy, with that strategy's fields populated."""
    extra = {
        "FIXED_SIZE": {"chunk_size_tokens": 1024, "chunk_overlap_pct": 15},
        "HIERARCHICAL": {"hierarchical_parent_tokens": 4096, "hierarchical_child_tokens": 256},
        "SEMANTIC": {"semantic_max_tokens": 300, "semantic_breakpoint_threshold": 80},
        "NONE": {},
    }[strategy]
    return ExperimentConfig(generator_model="claude-haiku-v4.5", chunking_strategy=strategy, **extra)


class TestTheProducerSuppliesEverySubscriptedKey:
    """This is the invariant that lets the consumer subscript instead of defaulting."""

    @pytest.mark.parametrize("strategy", sorted(SUBSCRIPTED_KEYS))
    def test_every_subscripted_key_is_present(self, strategy):
        emitted = _config(strategy).to_ingestion_config()
        missing = [k for k in SUBSCRIPTED_KEYS[strategy] if k not in emitted]
        assert not missing, f"{strategy}: to_ingestion_config() omits {missing}"

    @pytest.mark.parametrize("strategy", sorted(SUBSCRIPTED_KEYS))
    def test_no_subscripted_key_is_none(self, strategy):
        """A present-but-None value would reach the Bedrock API and be rejected there."""
        emitted = _config(strategy).to_ingestion_config()
        nones = [k for k in SUBSCRIPTED_KEYS[strategy] if emitted.get(k) is None]
        assert not nones, f"{strategy}: emits None for {nones}"

    @pytest.mark.parametrize("key", UNOWNED_KEYS)
    def test_the_two_unowned_keys_are_never_emitted(self, key):
        """The premise for keeping their fallbacks. If a field is added, make these subscripts too."""
        for strategy in ("FIXED_SIZE", "HIERARCHICAL", "SEMANTIC", "NONE"):
            assert key not in _config(strategy).to_ingestion_config()
        assert key not in ExperimentConfig.model_fields


class TestBothConsumersRunForEveryStrategy:
    """A KeyError from either function is the regression these tests exist to catch."""

    @pytest.mark.parametrize("strategy", ["FIXED_SIZE", "HIERARCHICAL", "SEMANTIC", "NONE"])
    def test_the_fingerprint_computes(self, workflow, strategy):
        workflow.kb_config = {"s3_prefix": "docs/"}
        fp = workflow._compute_config_fingerprint(config=_config(strategy).to_ingestion_config())
        assert fp.startswith("sha256:")

    @pytest.mark.parametrize("strategy", ["FIXED_SIZE", "HIERARCHICAL", "SEMANTIC", "NONE"])
    def test_the_api_config_builds(self, workflow, strategy):
        api = workflow._build_chunking_api_config(config=_config(strategy).to_ingestion_config())
        assert api["chunkingStrategy"] == strategy


class TestTheSurvivingLiteralsStillReachTheApi:
    """Deleting these two fallbacks would drop overlapTokens and bufferSize from the API call."""

    def test_hierarchical_overlap_tokens_is_supplied_by_the_literal(self, workflow):
        api = workflow._build_chunking_api_config(
            config=_config("HIERARCHICAL").to_ingestion_config()
        )
        assert api["hierarchicalChunkingConfiguration"]["overlapTokens"] == 50

    def test_semantic_buffer_size_is_supplied_by_the_literal(self, workflow):
        api = workflow._build_chunking_api_config(config=_config("SEMANTIC").to_ingestion_config())
        assert api["semanticChunkingConfiguration"]["bufferSize"] == 1

    def test_they_are_hashed_into_the_fingerprint(self, workflow):
        """So a future change to either literal must come with a registry reset."""
        workflow.kb_config = {"s3_prefix": "docs/"}
        base = _config("SEMANTIC").to_ingestion_config()
        before = workflow._compute_config_fingerprint(config=base)
        after = workflow._compute_config_fingerprint(config={**base, "semantic_buffer_size": 2})
        assert before != after


class TestTheApiConfigCarriesTheChosenValues:
    """Guards against a subscript silently reading the wrong key."""

    def test_fixed_size_passes_the_configured_values_through(self, workflow):
        api = workflow._build_chunking_api_config(config=_config("FIXED_SIZE").to_ingestion_config())
        assert api["fixedSizeChunkingConfiguration"] == {"maxTokens": 1024, "overlapPercentage": 15}

    def test_hierarchical_orders_parent_before_child(self, workflow):
        api = workflow._build_chunking_api_config(
            config=_config("HIERARCHICAL").to_ingestion_config()
        )
        levels = api["hierarchicalChunkingConfiguration"]["levelConfigurations"]
        assert [lvl["maxTokens"] for lvl in levels] == [4096, 256]

    def test_semantic_passes_the_configured_values_through(self, workflow):
        api = workflow._build_chunking_api_config(config=_config("SEMANTIC").to_ingestion_config())
        cfg = api["semanticChunkingConfiguration"]
        assert cfg["maxTokens"] == 300
        assert cfg["breakpointPercentileThreshold"] == 80


class TestAMissingKeyNowRaises:
    """The point of the change: a producer bug surfaces instead of substituting a default."""

    def test_a_dropped_key_raises_keyerror(self, workflow):
        broken = _config("FIXED_SIZE").to_ingestion_config()
        del broken["chunk_size_tokens"]
        with pytest.raises(KeyError):
            workflow._build_chunking_api_config(config=broken)
