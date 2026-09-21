"""
WebSocket Live Telemetry Route Module

Broadcasts real-time detection telemetry, active alert updates, scene action
predictions, spatial measurements, and engine stats to connected frontend clients.
"""

import asyncio
import json
import logging
from typing import Set

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.backend.engine import engine

logger = logging.getLogger(__name__)

router = APIRouter(tags=["WebSocket Telemetry"])


class ConnectionManager:
    """Manages active WebSocket connections."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"[WS] Client connected. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"[WS] Client disconnected. Remaining: {len(self.active_connections)}")

    async def broadcast(self, data: dict):
        if not self.active_connections:
            return

        text = json.dumps(data)
        disconnected = []
        for connection in list(self.active_connections):
            try:
                await connection.send_text(text)
            except Exception:
                disconnected.append(connection)

        for conn in disconnected:
            self.disconnect(conn)


ws_manager = ConnectionManager()


@router.websocket("/ws/live")
async def websocket_live_telemetry(websocket: WebSocket):
    """
    WebSocket endpoint streaming live detection telemetry at ~20 Hz.
    Sends persons, objects, spatial info, current action, active alerts, and stats.
    """
    await ws_manager.connect(websocket)

    queue = asyncio.Queue(maxsize=10)
    engine.register_ws_listener(queue)

    try:
        # Loop reading from queue or sending current telemetry periodically
        while True:
            try:
                # Wait for next pushed telemetry with a timeout of 100ms
                telemetry = await asyncio.wait_for(queue.get(), timeout=0.1)
                await websocket.send_text(json.dumps(telemetry))
            except asyncio.TimeoutError:
                # If engine is paused or hasn't pushed, send latest known state
                latest = engine.get_latest_telemetry()
                await websocket.send_text(json.dumps(latest))
            except (WebSocketDisconnect, ConnectionResetError):
                break
            except Exception as e:
                logger.warning(f"[WS] Send error: {e}")
                break

    except WebSocketDisconnect:
        pass
    finally:
        engine.unregister_ws_listener(queue)
        ws_manager.disconnect(websocket)
