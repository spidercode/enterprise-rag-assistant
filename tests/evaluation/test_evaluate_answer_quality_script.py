import json

from scripts import evaluate_answer_quality


def test_main_displays_evaluation_summary(capsys, tmp_path, monkeypatch):
    mock_results = {
        "dataset_name": "Test Dataset",
        "summary": {
            "total_questions": 2,
            "answerable_questions": 1,
            "unanswerable_questions": 1,
            "average_context_precision": 0.75,
            "answerability_correctness_rate": 1.0,
            "average_answer_correctness": 1.0,
            "average_faithfulness": 1.0,
            "average_evidence_attribution": 1.0
        },
        "results": [
            {
                "question_id": "ET01",
                "question": "Test question?",
                "context_precision": 0.75,
                "no_answer_correctness": 1.0,
                "generated_answer": "Test answer.",
                "retrieved_chunk_ids": [169, 170],
                "answer_status": "answered",
                "answerability_correctness": 1.0,
                "answer_correctness": 1.0,
                "faithfulness": 1.0,
                "evidence_attribution": 1.0
            }
        ],
    }

    monkeypatch.setattr(
        evaluate_answer_quality,
        "OUTPUT_PATH",
        tmp_path / "answer-quality-results.json",
    )

    monkeypatch.setattr(
        evaluate_answer_quality,
        "evaluate_answer_quality",
        lambda: mock_results,
    )

    evaluate_answer_quality.main()

    captured = capsys.readouterr()

    assert "Test Dataset" in captured.out
    assert "Total questions: 2" in captured.out
    assert "Average context precision: 0.7500" in captured.out
    assert "Question ID: ET01" in captured.out

    assert (tmp_path / "answer-quality-results.json").exists()

    saved_results = json.loads(
        (tmp_path / "answer-quality-results.json").read_text(
            encoding="utf-8"
        )
    )

    assert saved_results["dataset_name"] == "Test Dataset"
    assert saved_results["summary"]["total_questions"] == 2
    assert len(saved_results["results"]) == 1