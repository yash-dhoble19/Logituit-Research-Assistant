"""Run with python -m uvicorn app:app."""
import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints
from typing_extensions import Annotated

from rag import ROOT, ProviderError, answer, get_index


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.index = get_index()
    yield


app = FastAPI(title="Logituit Research Assistant", lifespan=lifespan)
Mode = Literal["groq", "offline"]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
WEB = ROOT / "web"


class Ask(BaseModel):
    question: Question
    mode: Mode | None = None


def default_mode() -> Mode:
    configured = os.getenv("RAG_MODE")
    if configured in ("groq", "offline"):
        return configured
    return "groq" if os.getenv("GROQ_API_KEY", "").strip() else "offline"


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB / "index.html")


@app.get("/styles.css", include_in_schema=False)
def styles():
    return FileResponse(WEB / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def script():
    return FileResponse(WEB / "app.js", media_type="text/javascript")


@app.get("/api/info")
def info():
    return {**app.state.index.info(), "default_mode": default_mode(),
            "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip())}


@app.get("/api/evaluation")
def evaluation():
    return FileResponse(ROOT / "evaluation" / "offline.json", media_type="application/json")


@app.post("/api/ask")
def ask(request: Ask):
    try:
        return answer(app.state.index, request.question, request.mode or default_mode())
    except ProviderError as error:
        raise HTTPException(502, str(error)) from error
