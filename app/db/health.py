from sqlalchemy import text

from app.db.session import SessionLocal


def check_database_connection() -> bool: 
    try: 
        with SessionLocal() as session: 
            session.execute(text("SELECT 1"))

        return True
    except Exception: 
        return False

    