#!/usr/bin/env python3
"""
L&T CCTV AI — Web Monitoring Dashboard Launcher

Starts the FastAPI surveillance backend and serves the web dashboard.
Access the web dashboard at: http://localhost:8000

Usage:
    python app.py
    python app.py --port 8080 --host 0.0.0.0
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

# Setup CUDA DLLs for onnxruntime/PyTorch if running on Windows
def _setup_cuda_path():
    try:
        import torch
        torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        if os.path.isdir(torch_lib) and torch_lib not in os.environ.get("PATH", ""):
            os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(torch_lib)
    except Exception:
        pass

_setup_cuda_path()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cctv_app")


def main():
    parser = argparse.ArgumentParser(description="L&T CCTV AI Monitoring Web Dashboard")
    parser.add_argument("--host", default="0.0.0.0", help="Host address to bind (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on (default: 8000)")
    parser.add_argument("--auto-start", action="store_true", help="Automatically start camera monitoring on boot")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code changes")
    args = parser.parse_args()

    print("=" * 65)
    print("  L&T CCTV AI — Enterprise Monitoring System")
    print(f"  Web Dashboard:  http://localhost:{args.port}")
    print(f"  API Docs:       http://localhost:{args.port}/docs")
    print(f"  System Health:  http://localhost:{args.port}/api/health")
    print("=" * 65)
    print()

    if args.auto_start:
        from src.backend.engine import engine
        logger.info("[STARTUP] Auto-starting camera monitoring...")
        engine.start()

    import uvicorn
    uvicorn.run(
        "src.backend.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
