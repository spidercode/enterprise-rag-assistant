from pathlib import Path
from unittest.mock import MagicMock

import pytest

from app.evaluation import answer_quality_evaluator
from app.evaluation.answer_quality_evaluator import (
    calculate_answerability_correctness,
    calculate_context_precision,
)
from app.services.rag_service import NO_ANSWER_MESSAGE


def test_context_precision_returns_expected_score():
    retrieved = [169, 170, 171, 172, 173]
    relevant = [169, 171]

    result = calculate_context_precision(retrieved, relevant)

    assert result == pytest.approx(0.4)


def test_context_precision_returns_zero_when_no_chunks_retrieved():
    assert calculate_context_precision([], [169, 171]) == 0.0


def test_context_precision_returns_zero_when_no_relevant_chunks():
    assert calculate_context_precision([169, 170], []) == 0.0




@pytest.mark.parametrize(
    ("should_answer", "answer_status", "expected"),
    [
        (True, "answered", 1.0),
        (True, "abstained", 0.0),
        (False, "answered", 0.0),
        (False, "abstained", 1.0),
    ],
)
def test_calculate_answerability_correctness(
    should_answer,
    answer_status,
    expected,
):
    result = calculate_answerability_correctness(
        should_answer,
        answer_status,
    )

    assert result == expected


def test_evaluate_single_question_returns_expected_metrics(monkeypatch):
    mock_rag = MagicMock(
        return_value={
            "answer": "The report discusses ESG technology.",
            "status": "answered",
            "sources": [
                {"chunk_id": 169},
                {"chunk_id": 170},
                {"chunk_id": 171},
            ],
            "retrieved_context": [],
        }
    )

    monkeypatch.setattr(
        answer_quality_evaluator,
        "generate_rag_answer",
        mock_rag,
    )

    question_data = {
        "id": "ET01",
        "should_answer": True,
        "question": "What is the report about?",
        "expected_answer": "The report examines ESG and technology.",
        "relevant_chunk_ids": [169, 171],
    }

    result = answer_quality_evaluator.evaluate_single_question(
        db=MagicMock(),
        question_data=question_data,
    )

    assert result["question_id"] == "ET01"
    assert result["retrieved_chunk_ids"] == [169, 170, 171]
    assert result["context_precision"] == pytest.approx(2 / 3)
    assert result["answerability_correctness"] == 1.0
    assert result["generated_answer"] == "The report discusses ESG technology."
    assert result["answer_status"] == "answered"
    mock_rag.assert_called_once()


def test_evaluate_single_question_handles_unanswerable_question(monkeypatch):
    mock_rag = MagicMock(
        return_value={
            "status": "abstained",
            "answer": NO_ANSWER_MESSAGE,
            "sources": [],
            "retrieved_context": [],
        }
    )

    monkeypatch.setattr(
        answer_quality_evaluator,
        "generate_rag_answer",
        mock_rag,
    )

    question_data = {
        "id": "ET29",
        "should_answer": False,
        "question": "What was the exact global reduction in emissions?",
        "expected_answer": None,
        "relevant_chunk_ids": [],
    }

    result = answer_quality_evaluator.evaluate_single_question(
        db=MagicMock(),
        question_data=question_data,
    )

    assert result["context_precision"] == 0.0
    assert result["answerability_correctness"] == 1.0
    assert result["retrieved_chunk_ids"] == []
    assert result["answer_status"] == "abstained"

def test_evaluate_answer_quality_processes_all_questions(monkeypatch):
    questions = [
        {
            "id": "ET01",
            "question": "Question 1",
            "should_answer": True,
            "expected_answer": "Answer 1",
            "relevant_chunk_ids": [169],
        },
        {
            "id": "ET29",
            "question": "Question 2",
            "should_answer": False,
            "expected_answer": None,
            "relevant_chunk_ids": [],
        },
    ]

    monkeypatch.setattr(
        answer_quality_evaluator,
        "load_evaluation_dataset",
        lambda dataset_path: {
            "dataset_name": "Test Dataset",
            "questions": questions,
        },
    )

    monkeypatch.setattr(
        answer_quality_evaluator,
        "SessionLocal",
        lambda: MagicMock(),
    )

    evaluated_questions = []

    def mock_evaluate_single_question(db, question_data, top_k):
        evaluated_questions.append(question_data["id"])
        return {
            "question_id": question_data["id"],
            "expected_answer": question_data["expected_answer"],
            "context_precision": 1.0,
            "answerability_correctness": 1.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        }

    monkeypatch.setattr(
        answer_quality_evaluator,
        "evaluate_single_question",
        mock_evaluate_single_question,
    )

    result = answer_quality_evaluator.evaluate_answer_quality(
        dataset_path=Path("test.json"),
        top_k=5,
    )

    assert result["dataset_name"] == "Test Dataset"
    assert result["summary"]["total_questions"] == 2
    assert len(result["results"]) == 2
    assert evaluated_questions == ["ET01", "ET29"]


def test_evaluate_answer_quality_handles_empty_results(monkeypatch):
    monkeypatch.setattr(
        answer_quality_evaluator,
        "load_evaluation_dataset",
        lambda dataset_path: {
            "dataset_name": "Empty Dataset",
            "questions": [],
        },
    )

    monkeypatch.setattr(
        answer_quality_evaluator,
        "SessionLocal",
        lambda: MagicMock(),
    )

    result = answer_quality_evaluator.evaluate_answer_quality(
        dataset_path=Path("test.json"),
    )

    assert result["summary"]["total_questions"] == 0
    assert result["results"] == []


def test_calculate_answer_quality_summary():
    results = [
        {
            "expected_answer": "Answer 1",
            "context_precision": 0.8,
            "answerability_correctness": 1.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        },
        {
            "expected_answer": "Answer 2",
            "context_precision": 0.6,
            "answerability_correctness": 0.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        },
        {
            "expected_answer": None,
            "context_precision": 0.0,
            "answerability_correctness": 1.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        },
    ]

    summary = answer_quality_evaluator.calculate_answer_quality_summary(
        results
    )

    assert summary["total_questions"] == 3
    assert summary["answerable_questions"] == 2
    assert summary["unanswerable_questions"] == 1
    assert summary["average_context_precision"] == 0.7
    assert summary["answerability_correctness_rate"] == 0.6667

def test_calculate_answer_quality_summary_handles_empty_results():
    summary = answer_quality_evaluator.calculate_answer_quality_summary([])

    assert summary == {
        'total_questions': 0,
        'answerable_questions': 0,
        'unanswerable_questions': 0,
        'average_context_precision': 0.0,
        'answerability_correctness_rate': 0.0,
        'average_answer_correctness': 0.0,
        'average_faithfulness': 0.0,
        'average_evidence_attribution': 0.0
    }


def test_calculate_answer_quality_summary_with_only_unanswerable_questions():
    results = [
        {
            "expected_answer": None,
            "context_precision": 0.0,
            "answerability_correctness": 1.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        },
        {
            "expected_answer": None,
            "context_precision": 0.0,
            "answerability_correctness": 0.0,
            "answer_correctness": {
                "score": 3,
                "reason": "The answer matches the expected answer.",
            },
            "faithfulness": {
                "score": 3,
                "reason": "The answer is supported by retrieved context.",
            },
            "evidence_attribution": {
                "score": 3,
                "reason": "The claims have traceable evidence.",
            },
        },
    ]

    summary = answer_quality_evaluator.calculate_answer_quality_summary(
        results
    )

    assert summary["total_questions"] == 2
    assert summary["answerable_questions"] == 0
    assert summary["unanswerable_questions"] == 2
    assert summary["average_context_precision"] == 0.0
    assert summary["answerability_correctness_rate"] == 0.5


def test_answerability_correctness_when_chunks_retrieved_but_llm_abstains(
    monkeypatch,
):
    mock_rag = MagicMock(
        return_value={
            "status": "abstained",
            "answer": NO_ANSWER_MESSAGE,
            "sources": [
                {"chunk_id": 221},
                {"chunk_id": 185},
                {"chunk_id": 220},
                {"chunk_id": 285},
                {"chunk_id": 287},
            ],
            "retrieved_context": [],
        }
    )

    monkeypatch.setattr(
        answer_quality_evaluator,
        "generate_rag_answer",
        mock_rag,
    )

    question_data = {
        "id": "ET29",
        "should_answer": False,
        "question": "What was the exact global reduction in emissions?",
        "expected_answer": None,
        "relevant_chunk_ids": [],
    }

    result = answer_quality_evaluator.evaluate_single_question(
        db=MagicMock(),
        question_data=question_data,
    )

    assert len(result["retrieved_chunk_ids"]) == 5
    assert result["answer_status"] == "abstained"
    assert result["answerability_correctness"] == 1.0