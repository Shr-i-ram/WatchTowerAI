"""
FastAPI Application Entry Module

Assembles the REST API routers, WebSocket endpoints, static asset mounting,
and lifecycle management for the L&T CCTV AI monitoring system.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.backend.database import db
from src.backend.engine import engine
from src.backend.routes.evidence import router as evidence_router
from src.backend.routes.health import router as health_router
from src.backend.routes.incidents import router as incidents_router
from src.backend.routes.monitoring import router as monitoring_router
from src.backend.routes.stream import router as stream_router
from src.backend.routes.ws import router as ws_router
from src.incident.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown events."""
    logger.info("[APP] Starting L&T CCTV AI Web Backend...")
    # Initialize DB & sync existing incident records
    db.sync_existing_incident_files()

    # Pre-warm AI models in background thread for instantaneous camera start
    import threading
    threading.Thread(target=engine.load_models, name="Preload-Models-Thread", daemon=True).start()

    yield

    # Clean shutdown
    logger.info("[APP] Shutting down. Stopping monitoring engine...")
    engine.stop()
    logger.info("[APP] Shutdown complete.")


app = FastAPI(
    title="L&T CCTV AI Monitoring Dashboard",
    description="Enterprise CCTV AI Surveillance System with Multi-Stage Computer Vision & Incident Management",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS Middleware ────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Include Routers ────────────────────────────────────────────────────────
app.include_router(monitoring_router)
app.include_router(stream_router)
app.include_router(incidents_router)
app.include_router(evidence_router)
app.include_router(health_router)
app.include_router(ws_router)


# ── Mount Frontend Static Assets ───────────────────────────────────────────
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    @app.get("/")
    @app.get("/index.html")
    def serve_index():
        """Serve index.html with anti-caching headers to guarantee fresh bundle delivery."""
        return FileResponse(
            str(FRONTEND_DIST / "index.html"),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
else:
    @app.get("/")
    def frontend_fallback():
        """Fallback status page if frontend production bundle is not yet built."""
        return HTMLResponse(
            """
            <!DOCTYPE html>
            <html lang="en">
            <head>
                <meta charset="UTF-8">
                <title>L&T CCTV AI — Web Backend Active</title>
                <style>
                    body {
                        font-family: system-ui, -apple-system, sans-serif;
                        background: #0f1117;
                        color: #e2e8f0;
                        margin: 0;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        min-height: 100vh;
                    }
                    .card {
                        background: #1a1e29;
                        border: 1px solid #2d3748;
                        border-radius: 12px;
                        padding: 32px;
                        max-width: 600px;
                        text-align: center;
                        box-shadow: 0 10px 25px rgba(0,0,0,0.5);
                    }
                    h1 { color: #38bdf8; margin-top: 0; }
                    .badge {
                        display: inline-block;
                        background: #065f46;
                        color: #34d399;
                        padding: 4px 12px;
                        border-radius: 9999px;
                        font-size: 0.85rem;
                        font-weight: 600;
                        margin-bottom: 16px;
                    }
                    p { color: #94a3b8; line-height: 1.6; }
                    .links { margin-top: 24px; display: flex; gap: 12px; justify-content: center; }
                    a {
                        background: #2563eb;
                        color: white;
                        text-decoration: none;
                        padding: 10px 18px;
                        border-radius: 6px;
                        font-weight: 500;
                    }
                    a.secondary {
                        background: #334155;
                        color: #cbd5e1;
                    }
                </style>
            </head>
            <body>
                <div class="card">
                    <span class="badge">BACKEND READY</span>
                    <h1>L&T CCTV AI Monitoring System</h1>
                    <p>The FastAPI surveillance backend is running with SQLite persistence, MJPEG streaming, and multi-stage computer vision models.</p>
                    <div class="links">
                        <a href="/docs">Interactive API Docs</a>
                        <a href="/api/health" class="secondary">System Health API</a>
                    </div>
                </div>
            </body>
            </html>
            """
        )
