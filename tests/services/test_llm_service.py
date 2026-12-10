from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAIError

from app.services import llm_service
from app.services.llm_service import (
    LLMServiceError,
    generate_answer,
)


@pytest.fixture
def mock_openai(monkeypatch):
    client = MagicMock()

    client.responses.create.return_value = SimpleNamespace(
        output_text=(
            '{"status": "answered", '
            '"answer": "Employees must change their passwords every 90 days."}'
        )
    )

    monkeypatch.setattr(
        llm_service,
        "get_openai_client",
        lambda: client,
    )

    monkeypatch.setattr(
        llm_service,
        "get_settings",
        lambda: SimpleNamespace(openai_model="gpt-6-luna"),
    )

    return client


def test_generate_answer_returns_structured_response(mock_openai):
    result = generate_answer(
        question="What is the password policy?",
        context="Employees must change their passwords every 90 days.",
    )

    assert result == {
        "status": "answered",
        "answer": "Employees must change their passwords every 90 days.",
    }


def test_generate_answer_calls_responses_api(mock_openai):
    generate_answer(
        question="What is the password policy?",
        context="Employees must change their passwords every 90 days.",
    )

    mock_openai.responses.create.assert_called_once()

    call_args = mock_openai.responses.create.call_args.kwargs

    assert call_args["model"] == "gpt-6-luna"
    assert call_args["max_output_tokens"] == 500
    assert "password policy" in call_args["input"]


def test_generate_answer_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        generate_answer("", "Some document context")


def test_generate_answer_rejects_empty_context():
    with pytest.raises(ValueError, match="context"):
        generate_answer("What is the policy?", "  ")


@pytest.mark.parametrize("invalid_limit", [0, -1, True, "500"])
def test_generate_answer_rejects_invalid_output_limit(invalid_limit):
    with pytest.raises(ValueError, match="max_output_tokens"):
        generate_answer(
            question="What is the policy?",
            context="Some document context",
            max_output_tokens=invalid_limit,
        )


def test_generate_answer_rejects_empty_llm_response(mock_openai):
    mock_openai.responses.create.return_value = SimpleNamespace(output_text="")

    with pytest.raises(LLMServiceError, match="empty response"):
        generate_answer(
            question="What is the policy?",
            context="Some document context",
        )


def test_generate_answer_handles_openai_api_error(mock_openai):
    mock_openai.responses.create.side_effect = OpenAIError("Simulated API failure")

    with pytest.raises(LLMServiceError, match="OpenAI request failed"):
        generate_answer(
            question="What is the password policy?",
            context="Employees must change their passwords every 90 days.",
        )

def test_generate_answer_returns_abstained_response(mock_openai):
    mock_openai.responses.create.return_value = SimpleNamespace(
        output_text=(
            '{"status": "abstained", '
            '"answer": "The information was not found in the documents."}'
        )
    )

    result = generate_answer(
        question="What is the company's office location on Mars?",
        context="The company operates offices in New York and London.",
    )

    assert result["status"] == "abstained"
    assert "not found" in result["answer"]


def test_generate_answer_rejects_invalid_json(mock_openai):
    mock_openai.responses.create.return_value = SimpleNamespace(
        output_text="This is not valid JSON"
    )

    with pytest.raises(LLMServiceError, match="invalid structured output"):
        generate_answer(
            question="What is the policy?",
            context="Some document context",
        )