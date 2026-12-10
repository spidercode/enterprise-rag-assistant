
import json
from unittest.mock import MagicMock, patch

import pytest
from openai import OpenAIError

from app.evaluation.answer_quality_judge import (
    AnswerQualityJudgeError,
    evaluate_answer_with_judge,
)


def test_evaluate_answer_with_judge_returns_valid_scores() -> None:
    expected_result = {
        "correctness": {
            "score": 3,
            "reason": "The answer matches the expected answer.",
        },
        "faithfulness": {
            "score": 3,
            "reason": "All claims are supported by retrieved context.",
        },
        "evidence_attribution": {
            "score": 3,
            "reason": "All claims have traceable source evidence.",
        },
    }

    mock_response = MagicMock()
    mock_response.output_text = json.dumps(expected_result)

    mock_client = MagicMock()
    mock_client.responses.create.return_value = mock_response

    retrieved_context = [
        {
            "source_label": "Source 1",
            "chunk_id": 123,
            "content": "Cloud computing can improve resource utilization.",
        }
    ]

    with (
        patch(
            "app.evaluation.answer_quality_judge.get_openai_client",
            return_value=mock_client,
        ),
        patch(
            "app.evaluation.answer_quality_judge.get_settings"
        ) as mock_settings,
    ):
        mock_settings.return_value.openai_model = "test-model"

        result = evaluate_answer_with_judge(
            question="How can cloud computing improve sustainability?",
            expected_answer="It can improve resource utilization.",
            generated_answer="Cloud computing can improve resource utilization.",
            answer_status="answered",
            retrieved_context=retrieved_context,
        )

    assert result == expected_result

    mock_client.responses.create.assert_called_once()

    request_args = mock_client.responses.create.call_args.kwargs

    assert request_args["model"] == "test-model"
    assert request_args["text"]["format"]["name"] == (
        "answer_quality_evaluation"
    )

    submitted_input = json.loads(request_args["input"])

    assert submitted_input["question"] == (
        "How can cloud computing improve sustainability?"
    )
    assert "Cloud computing can improve resource utilization." in (
        submitted_input["retrieved_context"]
    )


def test_evaluate_answer_with_judge_rejects_invalid_json() -> None:
    mock_response = MagicMock()
    mock_response.output_text = "This is not valid JSON"

    mock_client = MagicMock()
    mock_client.responses.create.return_value = mock_response

    with (
        patch(
            "app.evaluation.answer_quality_judge.get_openai_client",
            return_value=mock_client,
        ),
        patch(
            "app.evaluation.answer_quality_judge.get_settings"
        ) as mock_settings,
    ):
        mock_settings.return_value.openai_model = "test-model"

        with pytest.raises(
            AnswerQualityJudgeError,
            match="invalid structured output",
        ):
            evaluate_answer_with_judge(
                question="Test question?",
                expected_answer="Expected answer",
                generated_answer="Generated answer",
                answer_status="answered",
                retrieved_context=[],
            )


def test_evaluate_answer_with_judge_rejects_invalid_score() -> None:
    invalid_result = {
        "correctness": {
            "score": 5,
            "reason": "Invalid score.",
        },
        "faithfulness": {
            "score": 3,
            "reason": "Supported.",
        },
        "evidence_attribution": {
            "score": 3,
            "reason": "Traceable.",
        },
    }

    mock_response = MagicMock()
    mock_response.output_text = json.dumps(invalid_result)

    mock_client = MagicMock()
    mock_client.responses.create.return_value = mock_response

    with (
        patch(
            "app.evaluation.answer_quality_judge.get_openai_client",
            return_value=mock_client,
        ),
        patch(
            "app.evaluation.answer_quality_judge.get_settings"
        ) as mock_settings,
    ):
        mock_settings.return_value.openai_model = "test-model"

        with pytest.raises(
            AnswerQualityJudgeError,
            match="invalid correctness score",
        ):
            evaluate_answer_with_judge(
                question="Test question?",
                expected_answer="Expected answer",
                generated_answer="Generated answer",
                answer_status="answered",
                retrieved_context=[],
            )


def test_evaluate_answer_with_judge_handles_openai_error() -> None:
    mock_client = MagicMock()
    mock_client.responses.create.side_effect = OpenAIError(
        "API request failed"
    )

    with (
        patch(
            "app.evaluation.answer_quality_judge.get_openai_client",
            return_value=mock_client,
        ),
        patch(
            "app.evaluation.answer_quality_judge.get_settings"
        ) as mock_settings,
    ):
        mock_settings.return_value.openai_model = "test-model"

        with pytest.raises(
            AnswerQualityJudgeError,
            match="OpenAI answer quality evaluation failed",
        ):
            evaluate_answer_with_judge(
                question="Test question?",
                expected_answer="Expected answer",
                generated_answer="Generated answer",
                answer_status="answered",
                retrieved_context=[],
            )


@pytest.mark.parametrize(
    ("overrides", "expected_error"),
    [
        ({"question": ""}, "question must be a non-empty string"),
        ({"generated_answer": ""}, "generated_answer must be a non-empty string"),
        ({"answer_status": "unknown"},
         "answer_status must be 'answered' or 'abstained'"),
        ({"retrieved_context": "invalid"}, "retrieved_context must be a list"),
        ({"expected_answer": 123}, "expected_answer must be a string or None"),
        ({"max_output_tokens": True}, "max_output_tokens must be a positive integer"),
    ],
)
def test_evaluate_answer_with_judge_validates_inputs(
    overrides: dict,
    expected_error: str,
) -> None:
    arguments = {
        "question": "Test question?",
        "expected_answer": "Expected answer",
        "generated_answer": "Generated answer",
        "answer_status": "answered",
        "retrieved_context": [],
        "max_output_tokens": 800,
    }

    arguments.update(overrides)

    with pytest.raises(ValueError, match=expected_error):
        evaluate_answer_with_judge(**arguments)
