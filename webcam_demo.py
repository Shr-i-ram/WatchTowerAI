#!/usr/bin/env python3
"""
L&T CCTV AI — Standalone OpenCV Monitoring Prototype

Runs the original standalone OpenCV camera and monitoring application.
Preserves complete legacy functionality.

Usage:
    python webcam_demo.py
    python scripts/webcam_demo.py
"""

import sys
from pathlib import Path

# Add project root and scripts directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from scripts.webcam_demo import main

if __name__ == "__main__":
    main()
