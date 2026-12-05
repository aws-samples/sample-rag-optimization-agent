"""Unit tests for ds_agent.tools.eda_tools — mocked S3/BDA interactions."""

import json
import os
import tempfile
from io import BytesIO
from unittest.mock import MagicMock, patch, call

import pytest

from ds_agent.tools.eda_tools import (
    _parse_s3_uri,
    _get_extension,
    _error_result,
    _aggregate_results,
    _bda_output_to_metadata,
    _extract_document_uris_from_qa,
    _random_sample,
    _diverse_sample,
    _classify_questions_regex,
    _assess_stratification_feasibility,
    _calculate_classification_confidence,
    _analyze_answer_complexity,
    _analyze_question_length_distribution,
    _analyze_answer_length_distribution,
    _calculate_length_statistics,
    _generate_overall_summary,
    _generate_complexity_recommendations,
    _extract_domain_terminology,
    _generate_hyperparameter_ranges,
    _create_optimization_strategy,
    _extract_document_complexity,
    _extract_qa_complexity,
    _extract_answer_length_characteristics,
    _extract_question_type_distribution,
    _extract_structured_content_characteristics,
    _recommend_chunk_size_range,
    _recommend_chunk_overlap_range,
    _recommend_embedding_models,
    _recommend_distance_metrics,
    _recommend_retriever_k_range,
    _recommend_generator_models,
    _recommend_temperature_range,
    _recommend_max_tokens_range,
    _recommend_mmr_lambda_range,
    _recommend_metadata_filters,
    _calculate_recommendation_confidence,
    _get_bda_config,
    _analyze_single_document,
    _poll_bda_job,
    _sampling_load_qa_data,
    _qa_load_data,
    _list_documents_from_s3_prefix,
    _classify_question_types,
    _get_representative_question_details,
    build_eda_tools,
    SUPPORTED_EXTENSIONS,
    BDA_EXTENSIONS,
    EXCEL_EXTENSIONS,
    CSV_EXTENSIONS,
    TEXT_EXTENSIONS,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level helper tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestParseS3Uri:
    def test_basic_uri(self):
        bucket, key = _parse_s3_uri("s3://amzn-s3-demo-bucket/path/to/file.pdf")
        assert bucket == "amzn-s3-demo-bucket"
        assert key == "path/to/file.pdf"

    def test_no_key(self):
        bucket, key = _parse_s3_uri("s3://amzn-s3-demo-bucket-only")
        assert bucket == "amzn-s3-demo-bucket-only"
        assert key == ""

    def test_deeply_nested(self):
        bucket, key = _parse_s3_uri("s3://amzn-s3-demo-bucket/a/b/c/d.txt")
        assert bucket == "amzn-s3-demo-bucket"
        assert key == "a/b/c/d.txt"


class TestGetExtension:
    def test_pdf(self):
        assert _get_extension("s3://amzn-s3-demo-bucket/file.PDF") == ".pdf"

    def test_no_extension(self):
        assert _get_extension("s3://amzn-s3-demo-bucket/noext") == ""

    def test_query_string(self):
        assert _get_extension("s3://amzn-s3-demo-bucket/file.csv?version=1") == ".csv"


class TestErrorResult:
    def test_structure(self):
        result = _error_result("s3://amzn-s3-demo-bucket/f.pdf", "Something broke")
        assert result["s3_uri"] == "s3://amzn-s3-demo-bucket/f.pdf"
        assert result["status"] == "error"
        assert result["error"] == "Something broke"
        assert result["page_count"] == 0


class TestAggregateResults:
    def test_mixed_results(self):
        results = [
            {"status": "success", "page_count": 5, "element_count": 50, "table_count": 2, "document_type": ".pdf"},
            {"status": "success", "page_count": 3, "element_count": 30, "table_count": 1, "document_type": ".csv"},
            {"status": "error", "page_count": 0, "element_count": 0, "table_count": 0, "document_type": "unknown"},
        ]
        agg = _aggregate_results(results)
        assert agg["total_pages"] == 8
        assert agg["total_elements"] == 80
        assert agg["total_tables"] == 3
        assert agg["success_count"] == 2
        assert agg["error_count"] == 1
        assert agg["document_type_counts"][".pdf"] == 1


class TestBdaOutputToMetadata:
    def test_with_pages_markdown(self):
        bda_output = {
            "document": {"statistics": {"page_count": 10, "element_count": 100, "table_count": 5, "figure_count": 2}},
            "pages": [{"representation": {"markdown": "# Title\nContent here" * 50}}],
        }
        meta = _bda_output_to_metadata("s3://amzn-s3-demo-bucket/doc.pdf", bda_output)
        assert meta["page_count"] == 10
        assert meta["element_count"] == 100
        assert meta["table_count"] == 5
        assert meta["status"] == "success"
        assert len(meta["content_preview"]) <= 500

    def test_with_elements_fallback(self):
        bda_output = {
            "document": {"statistics": {}},
            "pages": [{"elements": [
                {"representation": {"markdown": "Element 1"}},
                {"representation": {"markdown": "Element 2"}},
            ]}],
        }
        meta = _bda_output_to_metadata("s3://amzn-s3-demo-bucket/doc.pdf", bda_output)
        assert "Element 1" in meta["content_preview"]
        assert meta["status"] == "success"


class TestExtractDocumentUrisFromQa:
    def test_extracts_s3_uris(self):
        qa_data = [
            {"question": "Q1", "answer": "A1", "s3_uri": "s3://amzn-s3-demo-bucket/doc.pdf"},
            {"question": "Q2", "answer": "A2", "source_document": "s3://amzn-s3-demo-bucket/doc2.csv"},
            {"question": "Q3", "answer": "A3", "source": "s3://amzn-s3-demo-bucket/unsupported.xyz"},
        ]
        uris = _extract_document_uris_from_qa(qa_data)
        assert "s3://amzn-s3-demo-bucket/doc.pdf" in uris
        assert "s3://amzn-s3-demo-bucket/doc2.csv" in uris
        assert "s3://amzn-s3-demo-bucket/unsupported.xyz" not in uris

    def test_metadata_field(self):
        qa_data = [{"question": "Q", "answer": "A", "metadata": {"file": "s3://amzn-s3-demo-bucket/doc.txt"}}]
        uris = _extract_document_uris_from_qa(qa_data)
        assert "s3://amzn-s3-demo-bucket/doc.txt" in uris


class TestRandomSample:
    def test_returns_all_if_n_exceeds_total(self):
        uris = ["s3://amzn-s3-demo-bucket/a.pdf", "s3://amzn-s3-demo-bucket/b.pdf"]
        result = _random_sample(uris, 10)
        assert len(result) == 2

    def test_returns_n_documents(self):
        uris = [f"s3://amzn-s3-demo-bucket/doc{i}.pdf" for i in range(20)]
        result = _random_sample(uris, 5)
        assert len(result) == 5


class TestDiverseSample:
    def test_samples_from_different_extensions(self):
        uris = [
            "s3://amzn-s3-demo-bucket/a.pdf", "s3://amzn-s3-demo-bucket/b.pdf", "s3://amzn-s3-demo-bucket/c.pdf",
            "s3://amzn-s3-demo-bucket/d.csv", "s3://amzn-s3-demo-bucket/e.csv",
            "s3://amzn-s3-demo-bucket/f.txt",
        ]
        result = _diverse_sample(uris, 4)
        assert len(result) == 4
        extensions = {u.split(".")[-1] for u in result}
        assert len(extensions) > 1

    def test_returns_all_if_n_exceeds_total(self):
        uris = ["s3://amzn-s3-demo-bucket/a.pdf", "s3://amzn-s3-demo-bucket/b.csv"]
        result = _diverse_sample(uris, 10)
        assert len(result) == 2


# ═══════════════════════════════════════════════════════════════════════════════
# QA Analysis helper tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestClassifyQuestionsRegex:
    def test_financial_temporal(self):
        # Financial keyword + time reference → temporal_factual
        result = _classify_questions_regex(["What is the revenue for Q2 2024?"])
        assert result[0] == "temporal_factual"

    def test_procedural(self):
        # "How to" without financial/business keywords → procedural
        result = _classify_questions_regex(["How to sign up for the newsletter?"])
        assert result[0] == "procedural"

    def test_definitional(self):
        # "What is" without financial/business keywords → definitional
        result = _classify_questions_regex(["What is the meaning of lorem ipsum?"])
        assert result[0] == "definitional"

    def test_comparative(self):
        # "Compare" without financial/business keywords → comparative
        result = _classify_questions_regex(["Compare dogs versus cats as pets"])
        assert result[0] == "comparative"

    def test_analytical(self):
        # "Why" without financial/business keywords → analytical
        result = _classify_questions_regex(["Why did the team decide to pivot?"])
        assert result[0] == "analytical"

    def test_business_factual(self):
        # Business keyword without financial keyword → business_factual
        result = _classify_questions_regex(["How many AWS customers are there?"])
        assert result[0] == "business_factual"

    def test_factual(self):
        # "What" without financial/business/definitional triggers → factual
        result = _classify_questions_regex(["How many people are in the room?"])
        assert result[0] == "factual"

    def test_financial_without_time(self):
        # Financial keyword without time → financial_factual
        result = _classify_questions_regex(["What is the revenue?"])
        assert result[0] == "financial_factual"

    def test_other(self):
        result = _classify_questions_regex(["Hello there"])
        assert result[0] == "other"

    def test_conceptual(self):
        # "strategy" without financial/business keywords and without "what is" → conceptual
        result = _classify_questions_regex(["Tell me about the strategy for improving employee morale"])
        assert result[0] == "conceptual"


class TestAssessStratificationFeasibility:
    def test_feasible(self):
        pcts = {"factual": 30, "procedural": 25, "definitional": 20, "other": 25}
        assert _assess_stratification_feasibility(pcts) is True

    def test_not_feasible_dominated(self):
        pcts = {"factual": 85, "procedural": 5, "definitional": 5, "other": 5}
        assert _assess_stratification_feasibility(pcts) is False


class TestCalculateClassificationConfidence:
    def test_high(self):
        assert _calculate_classification_confidence({"other": 10, "factual": 90}) == "high"

    def test_medium(self):
        assert _calculate_classification_confidence({"other": 30, "factual": 70}) == "medium"

    def test_low(self):
        assert _calculate_classification_confidence({"other": 50, "factual": 50}) == "low"


class TestAnalyzeAnswerComplexity:
    def test_simple_answers(self):
        qa_pairs = [
            {"question": "Q1", "answer": "Short answer."},
            {"question": "Q2", "answer": "Also brief."},
        ]
        result = _analyze_answer_complexity(qa_pairs)
        assert result["status"] == "success"
        assert result["complexity_distribution"]["simple"] == 2
        assert result["overall_complexity"] == "simple"

    def test_complex_answers(self):
        long_answer = "This is a complex answer. " * 20
        qa_pairs = [
            {"question": "Q1", "answer": long_answer},
            {"question": "Q2", "answer": long_answer},
        ]
        result = _analyze_answer_complexity(qa_pairs)
        assert result["overall_complexity"] == "complex"


class TestGenerateComplexityRecommendations:
    def test_complex(self):
        recs = _generate_complexity_recommendations("complex", 150)
        assert any("larger chunk" in r.lower() for r in recs)
        assert any("answer length" in r.lower() for r in recs)

    def test_simple(self):
        recs = _generate_complexity_recommendations("simple", 20)
        assert any("smaller chunk" in r.lower() for r in recs)

    def test_moderate(self):
        recs = _generate_complexity_recommendations("moderate", 60)
        assert any("standard chunk" in r.lower() for r in recs)


class TestLengthDistributions:
    def test_question_length(self):
        qa_pairs = [
            {"question": "Short question?", "answer": "A"},
            {"question": "This is a longer question about something specific", "answer": "B"},
        ]
        result = _analyze_question_length_distribution(qa_pairs)
        assert result["status"] == "success"
        assert result["content_type"] == "question"
        assert result["total_items"] == 2

    def test_answer_length(self):
        qa_pairs = [
            {"question": "Q", "answer": "A short answer."},
            {"question": "Q", "answer": "A much longer answer with more words in it for testing purposes."},
        ]
        result = _analyze_answer_length_distribution(qa_pairs)
        assert result["status"] == "success"
        assert result["content_type"] == "answer"

    def test_empty_data(self):
        result = _calculate_length_statistics([], [], "question")
        assert result["status"] == "failed"


class TestExtractDomainTerminology:
    def test_business_domain(self):
        qa_pairs = [
            {"question": "What is the revenue strategy?", "answer": "The revenue from customer segments is growing."},
            {"question": "Market analysis report", "answer": "The profit margins are improving."},
        ]
        result = _extract_domain_terminology(qa_pairs)
        assert result["status"] == "success"
        assert result["dominant_domain"] in ("business", "financial")

    def test_technical_domain(self):
        qa_pairs = [
            {"question": "What API should I use?", "answer": "Use the HTTP JSON API with SDK."},
            {"question": "Database query", "answer": "Run SQL on the server client protocol."},
        ]
        result = _extract_domain_terminology(qa_pairs)
        assert result["status"] == "success"


class TestClassifyQuestionTypes:
    def test_full_classification(self):
        qa_pairs = [
            {"question": "What is the revenue?"},
            {"question": "How to sign up?"},
            {"question": "Compare A vs B"},
        ]
        result = _classify_question_types(qa_pairs)
        assert result["status"] == "success"
        assert sum(result["question_type_counts"].values()) == 3
        assert "question_type_percentages" in result


class TestGenerateOverallSummary:
    def test_with_successful_analyses(self):
        analysis_results = {
            "question_type_classification": {
                "status": "success",
                "dominant_types": ["factual"],
                "stratification_feasible": True,
            },
            "domain_terminology_extraction": {
                "status": "success",
                "dominant_domain": "financial",
            },
            "answer_complexity_analysis": {
                "status": "success",
                "overall_complexity": "moderate",
                "recommendations": ["Use standard chunk sizes"],
            },
        }
        qa_pairs = [{"question": "Q", "answer": "A"}] * 10
        summary = _generate_overall_summary(analysis_results, qa_pairs)
        assert summary["total_qa_pairs"] == 10
        assert summary["analyses_completed"] == 3
        assert len(summary["key_findings"]) > 0
        assert len(summary["recommendations"]) > 0


# ═══════════════════════════════════════════════════════════════════════════════
# Hyperparameter recommendation tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestHyperparameterHelpers:
    def test_extract_document_complexity(self):
        doc = {"aggregated_results": {"complexity_distribution": {"complex": 5, "simple": 2, "moderate": 3}}}
        assert _extract_document_complexity(doc) == "complex"

    def test_extract_document_complexity_simple(self):
        doc = {"aggregated_results": {"complexity_distribution": {"complex": 1, "simple": 8, "moderate": 1}}}
        assert _extract_document_complexity(doc) == "simple"

    def test_extract_document_complexity_default(self):
        assert _extract_document_complexity({}) == "moderate"

    def test_extract_qa_complexity(self):
        qa = {"answer_complexity_analysis": {"status": "success", "overall_complexity": "complex"}}
        assert _extract_qa_complexity(qa) == "complex"

    def test_extract_qa_complexity_default(self):
        assert _extract_qa_complexity({}) == "moderate"

    def test_extract_answer_length_long(self):
        qa = {"answer_length_distribution": {"status": "success", "word_statistics": {"average": 150}}}
        assert _extract_answer_length_characteristics(qa) == "long"

    def test_extract_answer_length_short(self):
        qa = {"answer_length_distribution": {"status": "success", "word_statistics": {"average": 20}}}
        assert _extract_answer_length_characteristics(qa) == "short"

    def test_extract_answer_length_default(self):
        assert _extract_answer_length_characteristics({}) == "medium"

    def test_extract_question_type_distribution(self):
        qa = {"question_type_classification": {"status": "success", "question_type_percentages": {"factual": 60}}}
        assert _extract_question_type_distribution(qa) == {"factual": 60}

    def test_extract_structured_content(self):
        doc = {"aggregated_results": {"structured_content_summary": {"docs_with_tables": 3}}}
        result = _extract_structured_content_characteristics(doc)
        assert result["docs_with_tables"] == 3

    def test_recommend_chunk_size_simple_short(self):
        result = _recommend_chunk_size_range("simple", "short")
        # Reshaped to a clamped [lo, hi] band, not a candidate list.
        assert len(result) == 2
        assert all(isinstance(x, int) for x in result)
        lo, hi = result
        assert lo <= hi
        # Within the chunk_size_tokens agent_priors range [128, 2048].
        assert lo >= 128 and hi <= 2048

    def test_recommend_chunk_size_complex_long(self):
        result = _recommend_chunk_size_range("complex", "long")
        # The former [2048, 3072, 4096] overshoot is clamped to the source-config ceiling.
        assert len(result) == 2
        lo, hi = result
        assert hi == 2048, "long-answer band must clamp to the 2048 ceiling, not overshoot"
        assert lo <= hi

    def test_recommend_chunk_overlap(self):
        assert 0.3 in _recommend_chunk_overlap_range("complex", "complex")
        assert 0.0 in _recommend_chunk_overlap_range("simple", "simple")

    def test_recommend_embedding_models(self):
        models = _recommend_embedding_models("complex", ["accuracy"])
        assert "amazon.titan-embed-text-v2:0" in models
        assert len(models) > 1

    def test_recommend_distance_metrics(self):
        assert "cosine" in _recommend_distance_metrics("simple")
        assert "euclidean" in _recommend_distance_metrics("complex")

    def test_recommend_retriever_k(self):
        simple_k = _recommend_retriever_k_range("simple", "short")
        complex_k = _recommend_retriever_k_range("complex", "long")
        # Reshaped to a clamped [lo, hi] band, not a candidate list.
        assert len(simple_k) == 2 and len(complex_k) == 2
        # Per-corpus narrowing preserved: complex/long band reaches higher than simple/short.
        assert max(complex_k) > max(simple_k)
        # Both within the retriever_k agent_priors range [1, 50].
        for lo, hi in (simple_k, complex_k):
            assert lo <= hi
            assert lo >= 1 and hi <= 50

    def test_recommend_generator_models(self):
        models = _recommend_generator_models("complex", ["accuracy"])
        assert len(models) >= 2

    def test_recommend_temperature_factual(self):
        temps = _recommend_temperature_range("simple", {"factual": 60}, None)
        assert 0.0 in temps

    def test_recommend_temperature_code(self):
        sc = {"any_code_is_primary_content": True}
        temps = _recommend_temperature_range("simple", {}, sc)
        assert max(temps) <= 0.1

    def test_recommend_max_tokens(self):
        assert _recommend_max_tokens_range("short") == [256, 512]
        assert _recommend_max_tokens_range("long") == [1024, 2048]

    def test_recommend_mmr_lambda(self):
        assert 0.3 in _recommend_mmr_lambda_range("complex")
        assert 0.5 in _recommend_mmr_lambda_range("simple")

    def test_recommend_metadata_filters(self):
        doc = {"aggregated_results": {"document_types": {".pdf": 5, ".csv": 3}}}
        filters = _recommend_metadata_filters(doc)
        assert None in filters
        assert len(filters) == 2

    def test_calculate_recommendation_confidence_high(self):
        doc = {"successful_analyses": 3}
        qa = {"analysis_results": {"a": {"status": "success"}, "b": {"status": "success"}, "c": {"status": "success"}}}
        assert _calculate_recommendation_confidence(doc, qa) == "high"

    def test_calculate_recommendation_confidence_low(self):
        assert _calculate_recommendation_confidence({}, {"analysis_results": {}}) == "low"


class TestGenerateHyperparameterRanges:
    def test_produces_expected_keys(self):
        doc_analysis = {"aggregated_results": {"complexity_distribution": {"moderate": 5}}}
        qa_analysis = {
            "answer_complexity_analysis": {"status": "success", "overall_complexity": "moderate"},
            "answer_length_distribution": {"status": "success", "word_statistics": {"average": 60}},
            "question_type_classification": {"status": "success", "question_type_percentages": {"factual": 40}},
        }
        result = _generate_hyperparameter_ranges(doc_analysis, qa_analysis, ["accuracy"])
        assert "chunk_size" in result
        assert "chunk_overlap" in result
        assert "embedding_model" in result
        assert "retriever_k" in result
        assert "parameter_categories" in result


class TestCreateOptimizationStrategy:
    def test_strategy_structure(self):
        ranges = {"parameter_categories": {
            "ingestion_dependent": ["chunk_size"],
            "runtime_only": ["retriever_k"],
            "generation_focused": ["temperature"],
            "advanced_tuning": ["metadata_filters"],
        }}
        strategy = _create_optimization_strategy(ranges, 0.9)
        assert strategy["optimization_approach"] == "bayesian_optimization"
        assert "phase_1" in strategy["parameter_sequencing"]
        assert strategy["early_stopping"]["accuracy_threshold"] == 0.9


# ═══════════════════════════════════════════════════════════════════════════════
# BDA config and document analysis tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestGetBdaConfig:
    def test_from_config_object(self):
        config = MagicMock()
        config.get_bda_config.return_value = {"project_arn": "arn:test", "s3_bucket": "amzn-s3-demo-bucket"}
        result = _get_bda_config(config)
        assert result["project_arn"] == "arn:test"

    @patch.dict(os.environ, {"BDA_PROJECT_ARN": "arn:env", "DS_S3_BUCKET": "env-bucket"})
    @patch("ds_agent.utils.aws.get_aws_region_name", return_value="us-east-1")
    def test_from_environment(self, mock_region):
        config = MagicMock(spec=[])  # no get_bda_config
        result = _get_bda_config(config)
        assert result["project_arn"] == "arn:env"
        assert result["s3_bucket"] == "env-bucket"


class TestPollBdaJob:
    def test_success(self):
        client = MagicMock()
        client.get_data_automation_status.return_value = {"status": "Success"}
        config = {"max_wait_seconds": 10, "poll_interval_seconds": 0.01, "success_statuses": ["Success"], "failure_statuses": ["Failed"]}
        result = _poll_bda_job(client, config, "arn:invocation")
        assert result["status"] == "Success"

    def test_failure_raises(self):
        client = MagicMock()
        client.get_data_automation_status.return_value = {"status": "Failed"}
        config = {"max_wait_seconds": 10, "poll_interval_seconds": 0.01, "success_statuses": ["Success"], "failure_statuses": ["Failed"]}
        with pytest.raises(RuntimeError, match="BDA job failed"):
            _poll_bda_job(client, config, "arn:invocation")

    def test_timeout_raises(self):
        client = MagicMock()
        client.get_data_automation_status.return_value = {"status": "InProgress"}
        config = {"max_wait_seconds": 0.01, "poll_interval_seconds": 0.001, "success_statuses": ["Success"], "failure_statuses": ["Failed"]}
        with pytest.raises(TimeoutError):
            _poll_bda_job(client, config, "arn:invocation")


class TestAnalyzeSingleDocument:
    def test_unsupported_extension(self):
        result = _analyze_single_document(
            s3_client=MagicMock(), bda_client=MagicMock(), sts_client=MagicMock(),
            bda_config={}, s3_uri="s3://amzn-s3-demo-bucket/file.xyz", staging_bucket="amzn-s3-demo-bucket", staging_prefix="p/",
        )
        assert result["status"] == "error"
        assert "Unsupported" in result["error"]

    @patch("ds_agent.tools.eda_tools._analyze_csv")
    def test_csv_routing(self, mock_csv):
        mock_csv.return_value = {"status": "success"}
        result = _analyze_single_document(
            s3_client=MagicMock(), bda_client=MagicMock(), sts_client=MagicMock(),
            bda_config={}, s3_uri="s3://amzn-s3-demo-bucket/data.csv", staging_bucket="amzn-s3-demo-bucket", staging_prefix="p/",
        )
        mock_csv.assert_called_once()

    @patch("ds_agent.tools.eda_tools._analyze_text")
    def test_text_routing(self, mock_text):
        mock_text.return_value = {"status": "success"}
        _analyze_single_document(
            s3_client=MagicMock(), bda_client=MagicMock(), sts_client=MagicMock(),
            bda_config={}, s3_uri="s3://amzn-s3-demo-bucket/readme.txt", staging_bucket="amzn-s3-demo-bucket", staging_prefix="p/",
        )
        mock_text.assert_called_once()


# ═══════════════════════════════════════════════════════════════════════════════
# Sampling data loading tests
# ═══════════════════════════════════════════════════════════════════════════════


class TestSamplingLoadQaData:
    def test_load_from_s3_jsonl(self):
        s3_client = MagicMock()
        body = b'{"question":"Q1","answer":"A1"}\n{"question":"Q2","answer":"A2"}\n'
        s3_client.get_object.return_value = {"Body": BytesIO(body)}
        result = _sampling_load_qa_data(s3_client, "s3://amzn-s3-demo-bucket/data.jsonl")
        assert len(result) == 2
        assert result[0]["question"] == "Q1"

    def test_load_from_s3_json(self):
        s3_client = MagicMock()
        data = [{"question": "Q1", "answer": "A1"}]
        s3_client.get_object.return_value = {"Body": BytesIO(json.dumps(data).encode())}
        result = _sampling_load_qa_data(s3_client, "s3://amzn-s3-demo-bucket/data.json")
        assert len(result) == 1

    def test_load_from_local_jsonl(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write('{"question":"Q","answer":"A"}\n')
            f.flush()
            result = _sampling_load_qa_data(MagicMock(), f.name)
        assert len(result) == 1
        os.unlink(f.name)

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            _sampling_load_qa_data(MagicMock(), "/nonexistent/path.jsonl")


class TestQaLoadData:
    def test_from_s3_jsonl(self):
        s3_client = MagicMock()
        body = b'{"question":"Q1","answer":"A1"}\n{"question":"Q2","answer":"A2"}\n'
        s3_client.get_object.return_value = {"Body": BytesIO(body)}
        result = _qa_load_data(s3_client, "s3://amzn-s3-demo-bucket/qa.jsonl", 100)
        assert len(result) == 2

    def test_from_json_string(self):
        data = json.dumps([{"question": "Q1", "answer": "A1"}])
        result = _qa_load_data(MagicMock(), data, 100)
        assert len(result) == 1

    def test_ground_truth_answer_normalized(self):
        data = json.dumps([{"question": "Q1", "ground_truth_answer": "A1"}])
        result = _qa_load_data(MagicMock(), data, 100)
        assert result[0]["answer"] == "A1"

    def test_invalid_format_raises(self):
        with pytest.raises(ValueError, match="Invalid Q&A data format"):
            _qa_load_data(MagicMock(), "not_a_json_and_not_a_path", 100)

    def test_sample_size_limit(self):
        s3_client = MagicMock()
        lines = "\n".join(json.dumps({"question": f"Q{i}", "answer": f"A{i}"}) for i in range(50))
        s3_client.get_object.return_value = {"Body": BytesIO(lines.encode())}
        result = _qa_load_data(s3_client, "s3://amzn-s3-demo-bucket/qa.jsonl", 5)
        assert len(result) == 5


class TestListDocumentsFromS3Prefix:
    def test_lists_supported_files(self):
        s3_client = MagicMock()
        paginator = MagicMock()
        s3_client.get_paginator.return_value = paginator
        paginator.paginate.return_value = [
            {"Contents": [
                {"Key": "docs/file1.pdf"},
                {"Key": "docs/file2.csv"},
                {"Key": "docs/file3.exe"},
            ]}
        ]
        result = _list_documents_from_s3_prefix(s3_client, "s3://amzn-s3-demo-bucket/docs/")
        assert len(result) == 2
        assert "s3://amzn-s3-demo-bucket/docs/file1.pdf" in result
        assert "s3://amzn-s3-demo-bucket/docs/file2.csv" in result

    def test_invalid_prefix_raises(self):
        with pytest.raises(ValueError, match="Invalid S3 prefix"):
            _list_documents_from_s3_prefix(MagicMock(), "/local/path")


# ═══════════════════════════════════════════════════════════════════════════════
# Build tools integration test (mocked)
# ═══════════════════════════════════════════════════════════════════════════════


class TestBuildEdaTools:
    def setup_method(self):
        self.ctx = MagicMock()
        self.session = MagicMock()
        self.config = MagicMock(spec=[])  # no get_bda_config
        self.s3_client = MagicMock()
        self.session.client.return_value = self.s3_client

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_returns_four_tools(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        assert len(tools) == 4
        names = [getattr(t, "__name__", str(t)) for t in tools]
        assert "sampling_tool" in names
        assert "bda_document_analyzer_tool" in names
        assert "qa_analyzer_tool" in names
        assert "hyperparameter_recommender_tool" in names

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_sampling_tool_random(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        sampling = tools[0]

        # Mock S3 paginator for source_prefix listing
        paginator = MagicMock()
        self.s3_client.get_paginator.return_value = paginator
        paginator.paginate.return_value = [
            {"Contents": [{"Key": f"docs/doc{i}.pdf"} for i in range(10)]}
        ]

        result_json = sampling(n_documents=3, source_prefix="s3://amzn-s3-demo-bucket/docs/", sampling_method="random")
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert len(result["sampled_documents"]) == 3

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_sampling_tool_validation_errors(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        sampling = tools[0]

        with pytest.raises(ValueError, match="n_documents must be positive"):
            sampling(n_documents=0)

        with pytest.raises(ValueError, match="sampling_method"):
            sampling(n_documents=5, sampling_method="invalid")

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_qa_analyzer_tool(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        qa_tool = tools[2]

        qa_data = json.dumps([
            {"question": "What is the revenue?", "answer": "Revenue is $10B."},
            {"question": "How to apply for a job?", "answer": "Visit the careers page and submit your application."},
            {"question": "Compare AWS and Azure", "answer": "AWS leads in market share while Azure integrates with MS."},
        ])

        result_json = qa_tool(
            qa_data=qa_data,
            analysis_types=["question_type_classification", "answer_complexity_analysis"],
            sample_size=100,
        )
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert result["qa_pairs_analyzed"] == 3
        assert "question_type_classification" in result["analysis_results"]

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_qa_analyzer_tool_validation(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        qa_tool = tools[2]

        with pytest.raises(ValueError, match="qa_data cannot be empty"):
            qa_tool(qa_data="", analysis_types=["question_type_classification"])

        with pytest.raises(ValueError, match="analysis_types cannot be empty"):
            qa_tool(qa_data="[]", analysis_types=[])

        with pytest.raises(ValueError, match="Invalid analysis type"):
            qa_tool(qa_data="[]", analysis_types=["invalid_type"])

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_hyperparameter_recommender_tool(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        hp_tool = tools[3]

        doc_analysis = {"aggregated_results": {"complexity_distribution": {"moderate": 5}}}
        qa_analysis = {
            "analysis_results": {"a": {"status": "success"}, "b": {"status": "success"}, "c": {"status": "success"}},
            "answer_complexity_analysis": {"status": "success", "overall_complexity": "moderate"},
            "answer_length_distribution": {"status": "success", "word_statistics": {"average": 60}},
            "question_type_classification": {"status": "success", "question_type_percentages": {"factual": 40}},
        }

        result_json = hp_tool(
            document_analysis=doc_analysis,
            qa_analysis=qa_analysis,
            optimization_objectives=["accuracy"],
            target_accuracy=0.85,
        )
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert "hyperparameter_ranges" in result
        assert "optimization_strategy" in result

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_hyperparameter_recommender_validation(self, mock_config):
        mock_config.return_value = MagicMock()
        tools = build_eda_tools(self.ctx, self.session, self.config)
        hp_tool = tools[3]

        with pytest.raises(ValueError, match="document_analysis cannot be empty"):
            hp_tool(document_analysis={}, qa_analysis={"a": 1}, optimization_objectives=["accuracy"])

        with pytest.raises(ValueError, match="Invalid objective"):
            hp_tool(document_analysis={"a": 1}, qa_analysis={"a": 1}, optimization_objectives=["speed"])

        with pytest.raises(ValueError, match="target_accuracy must be"):
            hp_tool(document_analysis={"a": 1}, qa_analysis={"a": 1}, optimization_objectives=["accuracy"], target_accuracy=1.5)


# ═══════════════════════════════════════════════════════════════════════════════
# Additional coverage: file analysis helpers, download_to_temp, cleanup_temp
# ═══════════════════════════════════════════════════════════════════════════════


class TestDownloadToTempAndCleanup:
    def test_download_creates_temp_file(self):
        from ds_agent.tools.eda_tools import _download_to_temp, _cleanup_temp
        s3_client = MagicMock()
        s3_client.download_file = MagicMock()

        path = _download_to_temp(s3_client, "s3://amzn-s3-demo-bucket/file.pdf")
        assert path.endswith(".pdf")
        s3_client.download_file.assert_called_once_with(Bucket="amzn-s3-demo-bucket", Key="file.pdf", Filename=path)
        _cleanup_temp(path)
        assert not os.path.exists(path)

    def test_cleanup_nonexistent_file(self):
        from ds_agent.tools.eda_tools import _cleanup_temp
        # Should not raise
        _cleanup_temp("/nonexistent/path/file.pdf")


class TestAnalyzeCsv:
    def test_csv_analysis(self):
        from ds_agent.tools.eda_tools import _analyze_csv

        # Create a temp CSV file and mock S3 download
        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as f:
            f.write("name,age,city\n")
            f.write("Alice,30,NYC\n")
            f.write("Bob,25,LA\n")
            f.write("Charlie,35,SF\n")
            csv_path = f.name

        s3_client = MagicMock()
        # Patch _download_to_temp to return our file
        with patch("ds_agent.tools.eda_tools._download_to_temp", return_value=csv_path):
            result = _analyze_csv(s3_client, "s3://amzn-s3-demo-bucket/data.csv")

        assert result["status"] == "success"
        assert result["row_count"] == 3
        assert result["column_count"] == 3
        assert "name" in result["headers"]
        os.unlink(csv_path) if os.path.exists(csv_path) else None


class TestAnalyzeText:
    def test_text_analysis(self):
        from ds_agent.tools.eda_tools import _analyze_text

        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("Line one of the document.\nLine two.\nLine three with more words.\n")
            txt_path = f.name

        s3_client = MagicMock()
        with patch("ds_agent.tools.eda_tools._download_to_temp", return_value=txt_path):
            result = _analyze_text(s3_client, "s3://amzn-s3-demo-bucket/readme.txt")

        assert result["status"] == "success"
        assert result["line_count"] >= 3
        assert result["word_count"] > 0
        assert "Line one" in result["content_preview"]
        os.unlink(txt_path) if os.path.exists(txt_path) else None


class TestAnalyzeExcel:
    def test_excel_analysis_no_openpyxl(self):
        """When openpyxl is not available, returns error."""
        from ds_agent.tools.eda_tools import _analyze_excel

        s3_client = MagicMock()
        with patch.dict("sys.modules", {"openpyxl": None}):
            with patch("builtins.__import__", side_effect=ImportError("no openpyxl")):
                # The function catches ImportError internally
                result = _analyze_excel(s3_client, "s3://amzn-s3-demo-bucket/data.xlsx")
                assert result["status"] == "error"
                assert "openpyxl" in result["error"].lower()


class TestAnalyzeViaBda:
    def test_full_bda_flow(self):
        from ds_agent.tools.eda_tools import _analyze_via_bda

        s3_client = MagicMock()
        bda_client = MagicMock()
        sts_client = MagicMock()
        sts_client.get_caller_identity.return_value = {"Account": "123456789012"}

        bda_client.invoke_data_automation_async.return_value = {"invocationArn": "arn:aws:bda:us-west-2:123:job/abc"}
        bda_client.get_data_automation_status.return_value = {
            "status": "Success",
            "outputConfiguration": {"s3Uri": "s3://amzn-s3-demo-staging/bda_output/123/job_metadata.json"},
        }

        # Mock the S3 reads for results extraction
        job_metadata = {
            "output_metadata": [{
                "segment_metadata": [{
                    "standard_output_path": "s3://amzn-s3-demo-staging/bda_output/123/standard_output.json"
                }]
            }]
        }
        std_output = {
            "document": {"statistics": {"page_count": 5, "element_count": 50, "table_count": 2, "figure_count": 1}},
            "pages": [{"representation": {"markdown": "# Title\nContent"}}],
        }

        def mock_get_object(Bucket, Key):
            if "job_metadata" in Key or Key.endswith("123"):
                return {"Body": BytesIO(json.dumps(job_metadata).encode())}
            return {"Body": BytesIO(json.dumps(std_output).encode())}

        s3_client.get_object.side_effect = mock_get_object

        bda_config = {
            "project_arn": "arn:aws:bedrock:us-west-2:123:data-automation-project/test",
            "data_automation_profile": "test-profile",
            "project_stage": "LIVE",
            "max_wait_seconds": 10,
            "poll_interval_seconds": 0.01,
            "success_statuses": ["Success"],
            "failure_statuses": ["Failed"],
            "region": "us-west-2",
        }

        result = _analyze_via_bda(s3_client, bda_client, sts_client, bda_config, "s3://amzn-s3-demo-bucket/doc.pdf", "staging", "bda_output/")
        assert result["page_count"] == 5
        assert result["status"] == "success"


class TestBdaDocumentAnalyzerToolFullFlow:
    """Test the bda_document_analyzer_tool closure with mixed file types."""

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_mixed_file_types(self, mock_config):
        mock_config.return_value = MagicMock()
        ctx = MagicMock()
        session = MagicMock()
        config = MagicMock(spec=[])  # no get_bda_config

        s3_client = MagicMock()
        session.client.return_value = s3_client

        tools = build_eda_tools(ctx, session, config)
        bda_tool = tools[1]

        # Patch internal functions to avoid real AWS calls
        with patch("ds_agent.tools.eda_tools._analyze_single_document") as mock_analyze, \
             patch("ds_agent.tools.eda_tools._get_bda_config", return_value={"s3_bucket": "amzn-s3-demo-bucket", "region": "us-east-1"}), \
             patch("ds_agent.utils.aws.get_aws_region_name", return_value="us-east-1"):
            mock_analyze.return_value = {"status": "success", "page_count": 3, "element_count": 20, "table_count": 1, "document_type": ".pdf"}

            result_json = bda_tool(s3_uris=["s3://amzn-s3-demo-bucket/doc1.pdf", "s3://amzn-s3-demo-bucket/doc2.pdf"])

        result = json.loads(result_json)
        assert result["total_documents"] == 2
        assert result["aggregate"]["success_count"] == 2


class TestSamplingToolDiverse:
    """Test diverse sampling through the tool closure."""

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_diverse_sampling_with_qa_data(self, mock_config):
        mock_config.return_value = MagicMock()
        ctx = MagicMock()
        session = MagicMock()
        config = MagicMock(spec=[])
        s3_client = MagicMock()
        session.client.return_value = s3_client

        # Mock S3 get_object to return QA data with document URIs
        qa_data = [
            {"question": "Q1", "answer": "A1", "s3_uri": "s3://amzn-s3-demo-bucket/doc1.pdf"},
            {"question": "Q2", "answer": "A2", "s3_uri": "s3://amzn-s3-demo-bucket/doc2.pdf"},
            {"question": "Q3", "answer": "A3", "s3_uri": "s3://amzn-s3-demo-bucket/doc3.csv"},
            {"question": "Q4", "answer": "A4", "s3_uri": "s3://amzn-s3-demo-bucket/doc4.csv"},
            {"question": "Q5", "answer": "A5", "s3_uri": "s3://amzn-s3-demo-bucket/doc5.txt"},
        ]
        s3_client.get_object.return_value = {"Body": BytesIO(json.dumps(qa_data).encode())}

        tools = build_eda_tools(ctx, session, config)
        sampling = tools[0]

        result_json = sampling(
            n_documents=3,
            train_qa_data="s3://amzn-s3-demo-bucket/qa.json",
            sampling_method="diverse",
        )
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert len(result["sampled_documents"]) == 3


class TestQaAnalyzerToolAllTypes:
    """Test all qa analysis types through the tool closure."""

    @patch("ds_agent.tools.eda_tools.get_boto3_client_config")
    def test_all_analysis_types(self, mock_config):
        mock_config.return_value = MagicMock()
        ctx = MagicMock()
        session = MagicMock()
        config = MagicMock(spec=[])
        session.client.return_value = MagicMock()

        tools = build_eda_tools(ctx, session, config)
        qa_tool = tools[2]

        qa_data = json.dumps([
            {"question": "What is the revenue for Q2?", "answer": "Revenue was $10B in Q2 2024, showing growth."},
            {"question": "How to apply for a job at AWS?", "answer": "Visit the careers page."},
            {"question": "Compare profit vs revenue", "answer": "Profit is revenue minus expenses. Revenue is total income from sales, while profit accounts for costs."},
            {"question": "Why did costs increase?", "answer": "Due to expansion into new markets."},
            {"question": "What is EBITDA?", "answer": "Earnings Before Interest, Taxes, Depreciation, and Amortization is a financial metric."},
        ])

        result_json = qa_tool(
            qa_data=qa_data,
            analysis_types=[
                "question_type_classification",
                "domain_terminology_extraction",
                "answer_complexity_analysis",
                "question_length_distribution",
                "answer_length_distribution",
            ],
            sample_size=100,
        )
        result = json.loads(result_json)
        assert result["status"] == "success"
        assert result["qa_pairs_analyzed"] == 5
        assert "question_type_classification" in result["analysis_results"]
        assert "domain_terminology_extraction" in result["analysis_results"]
        assert "answer_complexity_analysis" in result["analysis_results"]
        assert "question_length_distribution" in result["analysis_results"]
        assert "answer_length_distribution" in result["analysis_results"]


class TestGetRepresentativeQuestionDetails:
    def test_limits_to_50(self):
        question_details = [{"question": f"Q{i}", "type": "factual", "length": 20} for i in range(100)]
        question_types = {"factual": 100}
        result = _get_representative_question_details(question_details, question_types)
        assert len(result) <= 50
