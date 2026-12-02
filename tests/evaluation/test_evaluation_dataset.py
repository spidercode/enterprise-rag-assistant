
import json
from pathlib import Path

import pytest


DATASET_DIR = Path(__file__).parent / "datasets"


@pytest.mark.parametrize(
    "dataset_name",
    [
        "esg_evaluation.json",
        "esg_technology_evaluation_30.json",
    ],
)
def test_evaluation_dataset_has_valid_ground_truth(
    dataset_name: str,
) -> None:
    dataset_path = DATASET_DIR / dataset_name

    with dataset_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    questions = (
        dataset["questions"] if isinstance(dataset, dict) else dataset
    )

    assert questions

    question_ids = [question["id"] for question in questions]
    assert len(question_ids) == len(set(question_ids))

    for question in questions:
        relevant_ids = question["relevant_chunk_ids"]

        assert isinstance(relevant_ids, list)

        if question["should_answer"]:
            assert relevant_ids, (
                f"{question['id']} is answerable but has no relevant chunks"
            )
            assert question["expected_answer"]
        else:
            assert not relevant_ids, (
                f"{question['id']} is unanswerable but has relevant chunks"
            )
            assert question["expected_answer"] is None
