import pytest

from app.services.search_query_utils import extract_search_keywords


def test_extract_search_keywords_removes_stop_words():
    query = "How can IoT location and status data help reduce environmental harm?"

    result = extract_search_keywords(query)

    assert result == [
        "iot",
        "location",
        "status",
        "data",
        "help",
        "reduce",
        "environmental",
        "harm",
    ]


def test_extract_search_keywords_removes_duplicates():
    result = extract_search_keywords("vehicle emissions and vehicle location")

    assert result == ["vehicle", "emissions", "location"]


def test_extract_search_keywords_removes_punctuation():
    result = extract_search_keywords("Supply-chain transparency: IoT, vehicles!")

    assert result == ["supply", "chain", "transparency", "iot", "vehicles"]


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_extract_search_keywords_rejects_invalid_query(query):
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        extract_search_keywords(query)