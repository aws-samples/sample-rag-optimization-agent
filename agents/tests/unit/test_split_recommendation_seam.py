"""The boundary between the EDA agent's split recommendation and the data-splitting node.

Node 1 used to call ``model_dump()`` on the agent's structured output and hand a plain dict down,
so the twenty-one downstream reads were string keys with their own defaults — a second copy of what
SplitRecommendation already declares. One of those reads, a ``setdefault`` for stratification_field,
was provably dead: model_dump() always emits every field, so the key was never absent.

Node 1 now returns the model itself. These tests pin the three ways the agent's result can arrive,
the two path fields Node 1 fills in, and the attribute reads the splitting node depends on.
"""

import pytest

from shared.models import SplitRecommendation


class FakeAgentResult:
    """Stands in for the Strands AgentResult that wraps structured output."""

    def __init__(self, structured_output):
        self.structured_output = structured_output


@pytest.fixture
def orchestrator():
    """An orchestrator with only the fields Node 1 touches, so no AWS or factory is needed."""
    from shared.initialization_orchestrator import InitializationOrchestrator

    instance = InitializationOrchestrator.__new__(InitializationOrchestrator)
    instance.user_inputs = {
        "ground_truth_qa_dataset": "s3://amzn-s3-demo-bucket/fallback_qa.jsonl",
        "data_source": "s3://amzn-s3-demo-bucket/fallback_docs/",
    }
    instance.ctx = type("Ctx", (), {"log": [], "append_log": lambda self, *a: None})()
    return instance


def _node1(orchestrator, agent_result):
    """Drive Node 1 with a stubbed agent whose result is supplied by the caller."""
    orchestrator.factory = type(
        "Factory",
        (),
        {
            "eda_agent": lambda self, mode: type(
                "Agent", (), {"run_with_typed_output": lambda self: agent_result}
            )()
        },
    )()
    return orchestrator._eda_split_exploration_node()


class TestNodeOneReturnsTheModel:
    """The splitting node reads attributes, so a dict here would be an AttributeError there."""

    def test_a_wrapped_structured_output_is_unwrapped(self, orchestrator):
        rec = SplitRecommendation(split_strategy="stratified", stratification_field="doc_type")
        result = _node1(orchestrator, FakeAgentResult(rec))
        assert isinstance(result, SplitRecommendation)
        assert result.split_strategy == "stratified"
        assert result.stratification_field == "doc_type"

    def test_a_bare_model_passes_through(self, orchestrator):
        result = _node1(orchestrator, SplitRecommendation(train_ratio=0.7))
        assert isinstance(result, SplitRecommendation)
        assert result.train_ratio == 0.7

    def test_a_plain_dict_is_coerced(self, orchestrator):
        result = _node1(orchestrator, {"split_strategy": "random", "val_ratio": 0.25})
        assert isinstance(result, SplitRecommendation)
        assert result.val_ratio == 0.25

    def test_it_is_the_same_object_not_a_reparse(self, orchestrator):
        """A dump-and-reparse would silently drop any field the model gained but the dict lacked."""
        rec = SplitRecommendation()
        assert _node1(orchestrator, FakeAgentResult(rec)) is rec


class TestNodeOneRefusesWhatItCannotUse:
    def test_none_raises(self, orchestrator):
        with pytest.raises(RuntimeError, match="returned None"):
            _node1(orchestrator, None)

    def test_an_unexpected_type_raises(self, orchestrator):
        with pytest.raises(RuntimeError, match="unexpected type"):
            _node1(orchestrator, "a bare string")


class TestThePathFallbacks:
    """The agent may leave these empty; the user's own inputs are the only other source."""

    def test_empty_paths_fall_back_to_user_inputs(self, orchestrator):
        result = _node1(orchestrator, FakeAgentResult(SplitRecommendation()))
        assert result.qa_dataset_path == "s3://amzn-s3-demo-bucket/fallback_qa.jsonl"
        assert result.raw_data_source == "s3://amzn-s3-demo-bucket/fallback_docs/"

    def test_paths_the_agent_supplied_are_kept(self, orchestrator):
        rec = SplitRecommendation(
            qa_dataset_path="s3://amzn-s3-demo-agent/qa.jsonl", raw_data_source="s3://amzn-s3-demo-agent/docs/"
        )
        result = _node1(orchestrator, FakeAgentResult(rec))
        assert result.qa_dataset_path == "s3://amzn-s3-demo-agent/qa.jsonl"
        assert result.raw_data_source == "s3://amzn-s3-demo-agent/docs/"


class TestTheFieldsTheSplittingNodeReads:
    """Every attribute the splitting path touches must exist on the model with a usable default."""

    @pytest.mark.parametrize(
        "field",
        [
            "train_ratio",
            "val_ratio",
            "test_ratio",
            "split_strategy",
            "stratification_field",
            "qa_dataset_path",
            "raw_data_source",
        ],
    )
    def test_the_field_exists(self, field):
        assert field in SplitRecommendation.model_fields
        getattr(SplitRecommendation(), field)

    def test_stratification_field_defaults_to_none_without_a_setdefault(self):
        """The dead setdefault Node 1 used to call. The model already guarantees this."""
        assert SplitRecommendation().stratification_field is None

    def test_the_default_strategy_is_random(self):
        """The splitting node used to re-declare this default at three separate call sites."""
        assert SplitRecommendation().split_strategy == "random"
