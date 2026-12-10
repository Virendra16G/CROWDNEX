import asyncio
import json
from typing import List, Set, Dict, Any
from fastapi import WebSocket, WebSocketDisconnect
from src.utils.logger import logger


class LiveSocketManager:
    """
    Manages active WebSocket client connections and broadcasts real-time telemetry state.
    A single broadcaster task (see backend.main lifespan) calls ``broadcast`` once per
    tick; client handlers only register/unregister their socket.
    """

    SEND_TIMEOUT_SEC = 2.0

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self.last_state: Dict[str, Any] = {}

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.add(websocket)
        logger.info(f"WebSocket client connected. Total clients: {len(self.active_connections)}")
        # Send immediately current state if available
        if self.last_state:
            try:
                await websocket.send_text(json.dumps(self.last_state, default=str))
            except Exception:
                self.active_connections.discard(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"WebSocket client disconnected. Total clients: {len(self.active_connections)}")

    async def _send(self, connection: WebSocket, payload: str) -> bool:
        try:
            await asyncio.wait_for(connection.send_text(payload), timeout=self.SEND_TIMEOUT_SEC)
            return True
        except WebSocketDisconnect:
            return False
        except Exception as e:  # includes timeouts, closed sockets, RuntimeError
            logger.debug(f"Error sending to WebSocket client: {e}")
            return False

    async def broadcast(self, state: Dict[str, Any]):
        self.last_state = state
        connections = list(self.active_connections)  # snapshot: set may change while awaiting
        if not connections:
            return

        try:
            payload = json.dumps(state, default=str)
        except Exception as e:
            logger.error(f"Cannot serialise telemetry state: {e}")
            return

        results = await asyncio.gather(*(self._send(c, payload) for c in connections))
        for conn, ok in zip(connections, results):
            if not ok:
                self.active_connections.discard(conn)
