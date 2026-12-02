
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.chat_router import router as chat_router


# ============================================================
# LOGGING CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Institute360 Chatbot Backend",
    description=(
        "REST API for Institute360 "
        "Intelligent Question-Answering System"
    ),
    version="1.0.0"
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# CHAT ROUTER REGISTRATION
# ============================================================

# IMPORTANT:
# chat_router.py already defines prefix="/api".
# Do not add another prefix here.

app.include_router(chat_router)


# ============================================================
# HOME ENDPOINT
# ============================================================

@app.get("/")
async def home():

    return {
        "application": "Institute360 Chatbot Backend",
        "version": "1.0.0",
        "status": "running",
        "message": "Welcome to Institute360 REST API"
    }


# ============================================================
# HEALTH CHECK ENDPOINT
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "application": "Institute360",
        "version": "1.0.0"
    }


# ============================================================
# STARTUP EVENT
# ============================================================

@app.on_event("startup")
async def startup_event():

    logger.info(
        "Institute360 backend started successfully."
    )

    logger.info(
        "Chat endpoint: /api/chat"
    )

    logger.info(
        "Swagger documentation: /docs"
    )


# ============================================================
# SHUTDOWN EVENT
# ============================================================

@app.on_event("shutdown")
async def shutdown_event():

    logger.info(
        "Institute360 backend shutting down."
    )
