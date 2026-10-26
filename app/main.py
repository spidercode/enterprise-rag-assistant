import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.core.config import get_settings
from app.core.logging_config import configure_logging
from app.db.health import check_database_connection

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI): 
    logger.info("Starting %s in %s environment",
                settings.app_name,
                settings.app_environment)
    yield
    logger.info("Application shutdown complete")
    


app = FastAPI(title="Enterprise RAG Assistant",
              description="An Enterprise knowledge Assistant powered by RAG.",
              version="0.1.0")

@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Returns the application's basic health status."""
    return {"status": "healthy"}

@app.get("/health/db", tags=["health"])
def database_health_check() -> dict[str, str]: 
    if not check_database_connection(): 
        raise HTTPException(status_code=503, detail="Database Unavailable")

    return {"database": "connected"}