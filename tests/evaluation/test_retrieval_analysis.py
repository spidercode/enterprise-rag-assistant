
from app.evaluation.retrieval_analysis import analyze_retrieval_results


def test_analyze_retrieval_results_classifies_questions():
    evaluation_results = {
        "results": [
            {
                "question_id": "Q01",
                "metrics": {"recall_at_5": 1.0},
            },
            {
                "question_id": "Q02",
                "metrics": {"recall_at_5": 0.5},
            },
            {
                "question_id": "Q03",
                "metrics": {"recall_at_5": 0.0},
            },
        ]
    }

    result = analyze_retrieval_results(evaluation_results)

    assert result["total_evaluated_questions"] == 3

    categories = result["categories"]

    assert categories["excellent"]["question_ids"] == ["Q01"]
    assert categories["partial"]["question_ids"] == ["Q02"]
    assert categories["failed"]["question_ids"] == ["Q03"]

    assert categories["excellent"]["percentage"] == 33.33
    assert categories["partial"]["percentage"] == 33.33
    assert categories["failed"]["percentage"] == 33.33


def test_analyze_retrieval_results_handles_empty_results():
    result = analyze_retrieval_results({"results": []})

    assert result["total_evaluated_questions"] == 0

    for category in result["categories"].values():
        assert category["count"] == 0
        assert category["percentage"] == 0.0
        assert category["question_ids"] == []
