
from app.core.config import Settings


def test_reranker_settings_use_expected_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.reranker_enabled is True
    assert(settings.reranker_model == "cross-encoder/ms-marco-MiniLM-L-6-v2")