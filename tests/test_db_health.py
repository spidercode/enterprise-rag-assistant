from unittest.mock import MagicMock, patch

from app.db.health import check_database_connection


def test_database_connection_returns_true_when_query_succeeds() -> None:
    with patch("app.db.health.SessionLocal") as mock_session_local:
        mock_session = MagicMock()
        mock_session_local.return_value.__enter__.return_value = mock_session

        assert check_database_connection() is True
        mock_session.execute.assert_called_once()


def test_database_connection_returns_false_when_query_fails() -> None:
    with patch("app.db.health.SessionLocal") as mock_session_local:
        mock_session_local.return_value.__enter__.side_effect = Exception(
            "Database unavailable"
        )

        assert check_database_connection() is False
