import json
from functools import lru_cache

from openai import OpenAI, OpenAIError

from app.core.config import get_settings


class LLMServiceError(RuntimeError):
    """Raised when the LLM service cannot generate an answer."""


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """Create and reuse the OpenAI client."""
    settings = get_settings()

    if not settings.openai_api_key.strip():
        raise LLMServiceError("OPENAI_API_KEY is not configured.")

    return OpenAI(api_key=settings.openai_api_key)


def generate_answer(
    question: str,
    context: str,
    max_output_tokens: int = 500,
) -> dict[str, str]:
    """Generate an answer grounded in the supplied document context."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    if not isinstance(context, str) or not context.strip():
        raise ValueError("context must be a non-empty string")

    if (
        isinstance(max_output_tokens, bool)
        or not isinstance(max_output_tokens, int)
        or max_output_tokens <= 0
    ):
        raise ValueError("max_output_tokens must be a positive integer")

    settings = get_settings()

    instructions = (
        """Determine whether the provided context contains sufficient information
        to answer the user's question.

        If sufficient information exists:
        - status must be "answered".
        - answer must contain the answer based only on the context.

        If insufficient information exists:
        - status must be "abstained".
        - answer must clearly state that the information could not be found
        in the provided documents.

        Never mark a question as answered merely because related information
        exists in the context."""
    )

    user_input = (
        f"Question:\n{question.strip()}\n\n"
        f"Document context:\n"
        f"<document_context>\n{context.strip()}\n</document_context>"
    )

    try:
        client = get_openai_client()

        response = client.responses.create(
            model=settings.openai_model,
            instructions=instructions,
            input=user_input,
            max_output_tokens=max_output_tokens,
            text={
                "format": {
                    "type": "json_schema",
                    "name": "rag_answer",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "status": {
                                "type": "string",
                                "enum": ["answered", "abstained"],
                            },
                            "answer": {
                                "type": "string",
                            },
                        },
                        "required": ["status", "answer"],
                        "additionalProperties": False,
                    },
                }
            },
        )

    except OpenAIError as exc:
        raise LLMServiceError("OpenAI request failed.") from exc

    output_text = response.output_text

    if not output_text or not output_text.strip():
        raise LLMServiceError("The LLM returned an empty response.")

    try:
        result = json.loads(output_text)
    except json.JSONDecodeError as exc:
        raise LLMServiceError("The LLM returned invalid structured output.") from exc

    if not isinstance(result, dict):
        raise LLMServiceError("The LLM returned an invalid response.")

    if result.get("status") not in {"answered", "abstained"}:
        raise LLMServiceError("The LLM returned an invalid answer status.")

    answer = result.get("answer")

    if not isinstance(answer, str) or not answer.strip():
        raise LLMServiceError("The LLM returned an empty or invalid answer.")

    return result
