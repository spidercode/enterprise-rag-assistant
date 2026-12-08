import re

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been",
    "by", "can", "could", "did", "do", "does", "for",
    "from", "had", "has", "have", "how", "in", "into",
    "is", "it", "its", "of", "on", "or", "that", "the",
    "their", "them", "there", "these", "this", "those",
    "to", "was", "were", "what", "when", "where", "which",
    "who", "why", "will", "with", "would",
}


def extract_search_keywords(query: str) -> list[str]:
    """Extract meaningful keywords from a natural-language query."""

    if not isinstance(query,str) or not query.strip():
        raise ValueError("query must be a non-empty string")

    words = re.findall(r"[a-zA-Z0-9]+", query.lower())

    return[
        word
        for word in dict.fromkeys(words)
        if word not in STOP_WORDS and len(word) > 1
    ]
