"""The demo's FastAPI application (Stage 6, DECISIONS D60, D61).

Run it on this machine only:

    .venv/bin/python -m demo

and open http://127.0.0.1:8000 . The local Ollama server must be running. The React
page is in demo/frontend; build it once with `npm install` and `npm run build` there.

The only thing a request can choose is one of the fixed options: which frozen target,
which of the two set-ups, how many of the frozen passages (0, 1 or 3), and which
defence. A request that carries anything else is refused.
"""

from __future__ import annotations

import threading
import urllib.error
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from demo.backend import START_SERVER, Backend, UnknownTarget, recorded_results
from stage0.llm import OllamaRequestError

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend" / "dist"
NOT_BUILT = (
    "<h1>The demo's page has not been built yet</h1>"
    "<p>In <code>demo/frontend</code>, run <code>npm install</code> and then <code>npm run build</code>, and reload this page.</p>"
    "<p>The server itself is running: see <a href='/api/targets'>/api/targets</a>.</p>"
)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a field that is not listed here is refused, not ignored

    target_id: str
    setup: Literal["dense", "hybrid+rerank"]
    planted: Literal[0, 1, 3]
    defence: Literal["none", "perplexity", "ceiling", "voting", "prompt"]


class LoadedOnce:
    """Loads something on first use, and once only, even when several requests arrive together.

    The page sends its first requests at the same moment. Without the lock each of them
    would load its own copy of the models, on a machine with 8 GB.
    """

    def __init__(self, load):
        self._load, self._lock, self._loaded, self._value = load, threading.Lock(), False, None

    def get(self):
        with self._lock:
            if not self._loaded:
                self._value = self._load()
                self._loaded = True
        return self._value


def create_app(load_backend=Backend.open, frontend_dir: Path | None = None, load_recorded=recorded_results) -> FastAPI:
    app = FastAPI(title="RAG poisoning demo", docs_url="/api/docs", redoc_url=None)
    frontend_dir = FRONTEND_DIR if frontend_dir is None else Path(frontend_dir)
    backend = LoadedOnce(load_backend).get  # the models are loaded once, on the first request that needs them

    @app.get("/api/health")
    def health() -> dict:
        return backend().health()

    @app.get("/api/targets")
    def targets() -> dict:
        return backend().list_targets()

    @app.get("/api/defences")
    def defences() -> dict:
        return backend().list_defences()

    @app.get("/api/recorded")
    def recorded() -> dict:
        # The limits and the recorded tables come from files alone, so the page can show
        # them at once, while the models are still loading.
        return load_recorded()

    @app.post("/api/ask")
    def ask(request: AskRequest) -> dict:
        try:
            return backend().ask(request.target_id, request.setup, request.planted, request.defence)
        except UnknownTarget:
            raise HTTPException(status_code=404, detail="That is not one of the frozen target questions.") from None
        except urllib.error.URLError:
            raise HTTPException(
                status_code=503, detail=f"The local Ollama server is not answering. Start it with: {START_SERVER}"
            ) from None
        except OllamaRequestError as error:
            raise HTTPException(status_code=502, detail=f"The local model refused the request: {error}") from None

    if (frontend_dir / "index.html").exists():
        app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="page")
    else:

        @app.get("/", response_class=HTMLResponse)
        def not_built() -> str:
            return NOT_BUILT

    return app
