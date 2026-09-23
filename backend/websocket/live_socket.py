import asyncio
import json
from typing import List, Set, Dict, Any
from fastapi import WebSocket, WebSocketDisconnect
from src.utils.logger import logger

class LiveSocketManager:
    """
    Manages active WebSocket client connections and broadcasts real-time telemetry state.
    """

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
                await websocket.send_text(json.dumps(self.last_state))
            except Exception:
                pass

    def disconnect(self, websocket: WebSocket):
        self.active_connections.discard(websocket)
        logger.info(f"WebSocket client disconnected. Total clients: {len(self.active_connections)}")

    async def broadcast(self, state: Dict[str, Any]):
        self.last_state = state
        if not self.active_connections:
            return

        payload = json.dumps(state)
        dead_connections = []
        for connection in list(self.active_connections):
            try:
                await connection.send_text(payload)
            except WebSocketDisconnect:
                dead_connections.append(connection)
            except Exception as e:
                logger.debug(f"Error sending to WebSocket client: {e}")
                dead_connections.append(connection)

        for dc in dead_connections:
            self.active_connections.discard(dc)
