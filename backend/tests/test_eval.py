"""Unit & Integration Tests for AuditPulse AI Ragas Evaluation Pipeline.

Covers:
- Benchmark dataset schema validation.
- Mock evaluation runner execution and metric scoring logic.
- Threshold pass/fail behaviour.
- AuditEvaluator per-sample scoring.
- EvaluationResult summary table formatting.
"""

from __future__ import annotations

import pandas as pd
import pytest

from eval.dataset import (
    BENCHMARK_ITEMS,
    BenchmarkItem,
    get_benchmark_dataset,
    get_ragas_dataset,
    validate_dataset,
)
from eval.eval_pipeline import (
    AuditEvaluator,
    EvaluationResult,
    _compute_mock_scores,
    run_evaluation,
)


# ──────────────────────────────────────────────────────────────
# 1. Benchmark Dataset Schema Tests
# ──────────────────────────────────────────────────────────────


class TestDatasetSchema:
    """Validate benchmark dataset structure and content."""

    def test_benchmark_items_count(self) -> None:
        """There should be 15 diverse security benchmark items."""
        assert len(BENCHMARK_ITEMS) == 15

    def test_benchmark_items_are_dataclass(self) -> None:
        """Each item is a BenchmarkItem dataclass instance."""
        for item in BENCHMARK_ITEMS:
            assert isinstance(item, BenchmarkItem)

    def test_benchmark_items_schema(self) -> None:
        """All benchmark items have required fields with valid content."""
        required_keys = {"question", "contexts", "ground_truth", "answer"}
        for item in BENCHMARK_ITEMS:
            d = item.to_dict()
            assert required_keys.issubset(d.keys()), f"Missing keys in {d.keys()}"
            assert isinstance(d["question"], str) and d["question"].strip()
            assert isinstance(d["contexts"], list) and len(d["contexts"]) > 0
            for ctx in d["contexts"]:
                assert isinstance(ctx, str) and ctx.strip()
            assert isinstance(d["ground_truth"], str) and d["ground_truth"].strip()
            assert isinstance(d["answer"], str) and d["answer"].strip()

    def test_benchmark_items_have_category(self) -> None:
        """Each item carries a non-empty category tag."""
        for item in BENCHMARK_ITEMS:
            assert isinstance(item.category, str)
            assert item.category.strip()

    def test_validate_dataset_valid(self) -> None:
        """validate_dataset returns True for the standard benchmark dataset."""
        assert validate_dataset(get_benchmark_dataset()) is True

    def test_validate_dataset_empty_list(self) -> None:
        """Empty list must fail validation."""
        assert validate_dataset([]) is False

    def test_validate_dataset_missing_key(self) -> None:
        """Missing a required key must fail validation."""
        bad_sample = {"question": "q", "contexts": ["c"], "ground_truth": "gt"}
        assert validate_dataset([bad_sample]) is False

    def test_validate_dataset_empty_contexts(self) -> None:
        """An item with an empty contexts list must fail validation."""
        bad_sample = {
            "question": "q",
            "contexts": [],
            "ground_truth": "gt",
            "answer": "a",
        }
        assert validate_dataset([bad_sample]) is False

    def test_validate_dataset_empty_question(self) -> None:
        """Whitespace-only question must fail validation."""
        bad_sample = {
            "question": "   ",
            "contexts": ["ctx"],
            "ground_truth": "gt",
            "answer": "a",
        }
        assert validate_dataset([bad_sample]) is False

    def test_get_ragas_dataset_format(self) -> None:
        """get_ragas_dataset returns a HuggingFace Dataset with expected columns."""
        ds = get_ragas_dataset()
        assert "question" in ds.column_names
        assert "contexts" in ds.column_names
        assert "ground_truth" in ds.column_names
        assert "answer" in ds.column_names
        assert len(ds) == 15


# ──────────────────────────────────────────────────────────────
# 2. Mock Evaluation Runner Tests
# ──────────────────────────────────────────────────────────────


class TestRunEvaluation:
    """Integration tests for run_evaluation in mock mode."""

    @pytest.fixture()
    def eval_result(self) -> EvaluationResult:
        """Run the evaluation pipeline once in mock mode and cache the result."""
        return run_evaluation(use_mock=True)

    def test_run_evaluation_returns_result(self, eval_result: EvaluationResult) -> None:
        """run_evaluation returns an EvaluationResult instance."""
        assert isinstance(eval_result, EvaluationResult)

    def test_run_evaluation_metrics_present(self, eval_result: EvaluationResult) -> None:
        """Result metrics dict contains all 4 core metrics plus overall_score."""
        expected_keys = {
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevance",
            "overall_score",
        }
        assert expected_keys.issubset(eval_result.metrics.keys())

    def test_run_evaluation_scores_in_range(self, eval_result: EvaluationResult) -> None:
        """All metric scores fall in [0.0, 1.0]."""
        for key, score in eval_result.metrics.items():
            assert 0.0 <= score <= 1.0, f"{key} out of range: {score}"

    def test_run_evaluation_scores_above_threshold(self, eval_result: EvaluationResult) -> None:
        """Mock heuristic scores are calibrated ≥ 0.80."""
        for key, score in eval_result.metrics.items():
            assert score >= 0.80, f"{key} below 0.80: {score}"

    def test_run_evaluation_passes(self, eval_result: EvaluationResult) -> None:
        """Default threshold (0.80) should pass on the calibrated benchmark."""
        assert eval_result.passed is True

    def test_run_evaluation_threshold_value(self, eval_result: EvaluationResult) -> None:
        """EvaluationResult stores the threshold it was validated against."""
        assert eval_result.threshold == 0.80

    def test_run_evaluation_dataframe(self, eval_result: EvaluationResult) -> None:
        """Result DataFrame has 15 rows and required metric columns."""
        df = eval_result.df
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 15
        for col in ("context_precision", "context_recall", "faithfulness", "answer_relevance"):
            assert col in df.columns

    def test_run_evaluation_details_list(self, eval_result: EvaluationResult) -> None:
        """Details is a list of dicts, one per sample."""
        assert isinstance(eval_result.details, list)
        assert len(eval_result.details) == 15
        for record in eval_result.details:
            assert isinstance(record, dict)


# ──────────────────────────────────────────────────────────────
# 3. Threshold Validation Tests
# ──────────────────────────────────────────────────────────────


class TestThresholdBehaviour:
    """Verify pass/fail logic at different threshold levels."""

    def test_threshold_pass_at_default(self) -> None:
        """threshold=0.80 should pass."""
        result = run_evaluation(threshold=0.80, use_mock=True)
        assert result.passed is True

    def test_threshold_fail_at_too_high(self) -> None:
        """threshold=0.99 should fail (mock scores top out ~0.95)."""
        result = run_evaluation(threshold=0.99, use_mock=True)
        assert result.passed is False

    def test_per_metric_status_structure(self) -> None:
        """per_metric_status is a dict with bool values for all 5 keys."""
        result = run_evaluation(use_mock=True)
        expected_keys = {
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevance",
            "overall_score",
        }
        assert expected_keys.issubset(result.per_metric_status.keys())
        for key in expected_keys:
            assert isinstance(result.per_metric_status[key], bool)

    def test_per_metric_status_all_true_at_default(self) -> None:
        """At threshold=0.80, every per-metric status should be True."""
        result = run_evaluation(threshold=0.80, use_mock=True)
        assert all(result.per_metric_status.values())

    def test_per_metric_status_has_false_at_high_threshold(self) -> None:
        """At threshold=0.99, at least one metric should be False."""
        result = run_evaluation(threshold=0.99, use_mock=True)
        assert not all(result.per_metric_status.values())


# ──────────────────────────────────────────────────────────────
# 4. AuditEvaluator Unit Tests
# ──────────────────────────────────────────────────────────────


class TestAuditEvaluator:
    """Unit tests for the AuditEvaluator class."""

    def test_evaluator_creation_mock(self) -> None:
        """AuditEvaluator can be created in forced mock mode."""
        evaluator = AuditEvaluator(use_mock=True)
        assert evaluator.use_mock is True

    def test_evaluate_sample_returns_scores(self) -> None:
        """evaluate_sample returns a dict with all 4 metric keys."""
        evaluator = AuditEvaluator(use_mock=True)
        sample = get_benchmark_dataset()[0]
        scores = evaluator.evaluate_sample(sample)
        expected_keys = {
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevance",
        }
        assert expected_keys == set(scores.keys())

    def test_evaluate_sample_scores_in_range(self) -> None:
        """Each per-sample score is a float in [0.0, 1.0]."""
        evaluator = AuditEvaluator(use_mock=True)
        for sample in get_benchmark_dataset():
            scores = evaluator.evaluate_sample(sample)
            for key, val in scores.items():
                assert isinstance(val, float)
                assert 0.0 <= val <= 1.0, f"{key} out of range: {val}"

    def test_evaluate_full_dataset_mock(self) -> None:
        """evaluate() over the full dataset returns a DataFrame in mock mode."""
        evaluator = AuditEvaluator(use_mock=True)
        df = evaluator.evaluate(get_benchmark_dataset(), use_mock=True)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 15

    def test_evaluate_empty_dataset(self) -> None:
        """evaluate() on an empty list returns an empty DataFrame."""
        evaluator = AuditEvaluator(use_mock=True)
        df = evaluator.evaluate([], use_mock=True)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


# ──────────────────────────────────────────────────────────────
# 5. _compute_mock_scores Unit Tests
# ──────────────────────────────────────────────────────────────


class TestComputeMockScores:
    """Direct tests for the deterministic heuristic scoring function."""

    def test_scores_have_four_keys(self) -> None:
        sample = get_benchmark_dataset()[0]
        scores = _compute_mock_scores(sample)
        assert len(scores) == 4

    def test_scores_range(self) -> None:
        """All scores across all benchmark items are in [0.0, 1.0]."""
        for sample in get_benchmark_dataset():
            for key, val in _compute_mock_scores(sample).items():
                assert 0.0 <= val <= 1.0, f"{key}={val}"

    def test_scores_above_floor(self) -> None:
        """Calibrated heuristic should always exceed the 0.70 floor."""
        for sample in get_benchmark_dataset():
            for key, val in _compute_mock_scores(sample).items():
                assert val >= 0.70, f"{key}={val}"

    def test_degenerate_empty_sample(self) -> None:
        """An empty sample should still produce valid (defaulted) scores."""
        scores = _compute_mock_scores({})
        for key, val in scores.items():
            assert 0.0 <= val <= 1.0


# ──────────────────────────────────────────────────────────────
# 6. Summary Table Formatting Tests
# ──────────────────────────────────────────────────────────────


class TestSummaryTable:
    """Verify EvaluationResult.summary_table() output."""

    def test_summary_table_is_string(self) -> None:
        result = run_evaluation(use_mock=True)
        table = result.summary_table()
        assert isinstance(table, str)

    def test_summary_table_contains_metric_labels(self) -> None:
        result = run_evaluation(use_mock=True)
        table = result.summary_table()
        for label in ("Context Precision", "Context Recall", "Faithfulness", "Answer Relevance", "Overall Average"):
            assert label in table

    def test_summary_table_contains_pass(self) -> None:
        result = run_evaluation(threshold=0.80, use_mock=True)
        table = result.summary_table()
        assert "PASS" in table

    def test_summary_table_contains_threshold(self) -> None:
        result = run_evaluation(use_mock=True)
        table = result.summary_table()
        assert "Threshold" in table

    def test_summary_table_verdict_passed(self) -> None:
        result = run_evaluation(threshold=0.80, use_mock=True)
        table = result.summary_table()
        assert "PASSED" in table

    def test_summary_table_verdict_failed(self) -> None:
        result = run_evaluation(threshold=0.99, use_mock=True)
        table = result.summary_table()
        assert "FAILED" in table

