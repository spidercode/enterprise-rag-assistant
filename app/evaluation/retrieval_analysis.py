
def analyze_retrieval_results(evaluation_results: dict) -> dict:
    """
    Classify answerable questions based on their Recall@5.

    Excellent: Recall@5 == 1.0
    Partial:   0.0 < Recall@5 < 1.0
    Failed:    Recall@5 == 0.0
    """

    categories = {
        "excellent": [],
        "partial": [],
        "failed": [],
    }

    for result in evaluation_results["results"]:
        recall = result["metrics"]["recall_at_5"]
        question_id = result["question_id"]

        if recall == 1.0:
            categories["excellent"].append(question_id)
        elif recall > 0.0:
            categories["partial"].append(question_id)
        else:
            categories["failed"].append(question_id)

    total = sum(len(items) for items in categories.values())

    summary = {
        category: {
            "count": len(question_ids),
            "percentage": round(
                len(question_ids) / total * 100, 2
            ) if total else 0.0,
            "question_ids": question_ids,
        }
        for category, question_ids in categories.items()
    }

    return {
        "total_evaluated_questions": total,
        "categories": summary,
    }
