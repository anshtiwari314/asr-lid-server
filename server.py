"""
Vitt Overlay backend server.

- POST /login-post          hardcoded login for the overlay client
- WS   /ws                  WebSocket for client-init, PCM audio, chat, etc.
- Audio chunks arrive as binary WebSocket frames (200 ms PCM s16le @ 16 kHz)
- VAD + faster-whisper: transcribe when silence is detected (see audio_pipeline.py)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from audio_pipeline import SessionAudioPipeline
from asr_registry import DEFAULT_ASR_MODEL_ID, list_asr_models, normalize_asr_model_id
from lid_registry import DEFAULT_LID_MODEL_ID, list_lid_models, normalize_lid_model_id

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("vitt-overlay-server")

HOST = os.getenv("VITT_SERVER_HOST", "0.0.0.0")
PORT = int(os.getenv("VITT_SERVER_PORT", "5000"))
CHUNK_SAVE_DIR = Path(os.getenv("VITT_CHUNK_DIR", "received_chunks"))
PCM_SAMPLE_RATE = int(os.getenv("VITT_PCM_SAMPLE_RATE", "16000"))

HARDCODED_USERS = {
    "demo@vitt.com": {
        "password": "demo123",
        "name": "Demo User",
        "client_id": "client-demo-001",
        "source": "overlay",
    },
    "admin": {
        "password": "admin123",
        "name": "Admin User",
        "client_id": "client-admin-001",
        "source": "overlay",
    },
}


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


class LoginRequest(BaseModel):
    email: str
    password: str


app = FastAPI(title="Vitt Overlay Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@dataclass
class SessionState:
    userid: str = ""
    sessionid: str = ""
    source: str = ""
    room_id: str = ""
    chunk_count: int = 0
    chunk_bytes: int = 0
    connected_at: str = field(default_factory=utc_timestamp)
    audio_pipeline: SessionAudioPipeline | None = None
    asr_model: str = DEFAULT_ASR_MODEL_ID
    lid_model: str = DEFAULT_LID_MODEL_ID


class ConnectionManager:
    def __init__(self) -> None:
        self.active: dict[str, WebSocket] = {}
        self.sessions: dict[str, SessionState] = {}

    async def connect(self, ws: WebSocket, conn_id: str) -> None:
        await ws.accept()
        self.sessions[conn_id] = SessionState()
        self.active[conn_id] = ws

        async def send_json(payload: dict[str, Any]) -> None:
            await self.send_json(conn_id, payload)

        self.sessions[conn_id].audio_pipeline = SessionAudioPipeline(
            conn_id=conn_id,
            send_json=send_json,
        )
        log.info("WebSocket connected: %s", conn_id)

    async def disconnect(self, conn_id: str) -> None:
        session = self.sessions.get(conn_id)
        if session and session.audio_pipeline:
            await session.audio_pipeline.flush()

        self.active.pop(conn_id, None)
        session = self.sessions.pop(conn_id, None)
        if session:
            log.info(
                "WebSocket disconnected: %s (userid=%s sessionid=%s chunks=%s bytes=%s)",
                conn_id,
                session.userid,
                session.sessionid,
                session.chunk_count,
                session.chunk_bytes,
            )

    async def send_json(self, conn_id: str, payload: dict[str, Any]) -> None:
        ws = self.active.get(conn_id)
        if ws is None:
            return
        await ws.send_text(json.dumps(payload))


manager = ConnectionManager()


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "timestamp": utc_timestamp()}


@app.post("/login-post")
async def login_post(body: LoginRequest) -> dict[str, Any]:
    email = body.email.strip().lower()
    user = HARDCODED_USERS.get(email) or HARDCODED_USERS.get(body.email.strip())

    if user is None or user["password"] != body.password:
        return {
            "success": False,
            "message": "Invalid email or password",
        }

    log.info("Login success for %s", body.email.strip())
    return {
        "success": True,
        "message": "Login successful",
        "clientId": user["client_id"],
        "name": user["name"],
        "email": body.email.strip(),
        "meetingId": str(uuid.uuid4()),
        "source": user["source"],
    }


def save_pcm_chunk(session: SessionState, raw: bytes) -> None:
    CHUNK_SAVE_DIR.mkdir(parents=True, exist_ok=True)
    filename = CHUNK_SAVE_DIR / f"{session.sessionid or 'unknown'}_{session.chunk_count:06d}.pcm"
    filename.write_bytes(raw)


async def apply_asr_model(conn_id: str, model_id: str) -> None:
    session = manager.sessions[conn_id]
    session.asr_model = normalize_asr_model_id(model_id)
    if session.audio_pipeline:
        session.audio_pipeline.set_asr_model(session.asr_model)
    log.info("ASR model set conn=%s model=%s", conn_id, session.asr_model)


async def apply_lid_model(conn_id: str, model_id: str) -> None:
    session = manager.sessions[conn_id]
    session.lid_model = normalize_lid_model_id(model_id)
    if session.audio_pipeline:
        session.audio_pipeline.set_lid_model(session.lid_model)
    log.info("LID model set conn=%s model=%s", conn_id, session.lid_model)


async def handle_client_init(conn_id: str, msg: dict[str, Any]) -> None:
    session = manager.sessions[conn_id]
    session.userid = str(msg.get("userid") or "")
    session.sessionid = str(msg.get("sessionid") or "")
    session.source = str(msg.get("source") or "")
    session.room_id = str(msg.get("roomId") or msg.get("roomid") or "")

    asr_model = str(msg.get("asrModel") or msg.get("asr_model") or session.asr_model)
    await apply_asr_model(conn_id, asr_model)

    lid_model = str(msg.get("lidModel") or msg.get("lid_model") or session.lid_model)
    await apply_lid_model(conn_id, lid_model)

    if session.audio_pipeline:
        session.audio_pipeline.update_session(
            sessionid=session.sessionid,
            userid=session.userid,
        )

    log.info(
        "client-init userid=%s sessionid=%s source=%s roomId=%s asrModel=%s lidModel=%s",
        session.userid,
        session.sessionid,
        session.source,
        session.room_id,
        session.asr_model,
        session.lid_model,
    )

    await manager.send_json(
        conn_id,
        {
            "type": "server-init",
            "success": True,
            "message": "Connected to Vitt overlay server",
            "userid": session.userid,
            "sessionid": session.sessionid,
            "asrModel": session.asr_model,
            "asrModels": list_asr_models(),
            "lidModel": session.lid_model,
            "lidModels": list_lid_models(),
            "timestamp": utc_timestamp(),
        },
    )

    if session.audio_pipeline:
        asyncio.create_task(session.audio_pipeline.ensure_models_ready())


async def handle_asr_config(conn_id: str, msg: dict[str, Any]) -> None:
    session = manager.sessions[conn_id]
    asr_model = str(msg.get("asrModel") or msg.get("asr_model") or "")
    if not asr_model:
        return

    await apply_asr_model(conn_id, asr_model)

    if session.audio_pipeline:
        session.audio_pipeline.update_session(
            sessionid=str(msg.get("sessionid") or session.sessionid),
            userid=str(msg.get("userid") or session.userid),
        )

    await manager.send_json(
        conn_id,
        {
            "type": "asr-config-ack",
            "success": True,
            "asrModel": session.asr_model,
            "timestamp": utc_timestamp(),
        },
    )

    if session.audio_pipeline:
        asyncio.create_task(session.audio_pipeline.ensure_models_ready())


async def handle_lid_config(conn_id: str, msg: dict[str, Any]) -> None:
    session = manager.sessions[conn_id]
    lid_model = str(msg.get("lidModel") or msg.get("lid_model") or "")
    if not lid_model:
        return

    await apply_lid_model(conn_id, lid_model)

    if session.audio_pipeline:
        session.audio_pipeline.update_session(
            sessionid=str(msg.get("sessionid") or session.sessionid),
            userid=str(msg.get("userid") or session.userid),
        )

    await manager.send_json(
        conn_id,
        {
            "type": "lid-config-ack",
            "success": True,
            "lidModel": session.lid_model,
            "timestamp": utc_timestamp(),
        },
    )

    if session.audio_pipeline:
        asyncio.create_task(session.audio_pipeline.ensure_lid_model_ready())


async def ingest_pcm_bytes(conn_id: str, raw: bytes) -> None:
    """Push raw PCM s16le mono bytes into the session VAD/ASR pipeline."""
    session = manager.sessions[conn_id]

    if len(raw) % 2 != 0:
        log.warning("Odd PCM byte length from %s: %s", conn_id, len(raw))
        return

    session.chunk_count += 1
    session.chunk_bytes += len(raw)

    if session.audio_pipeline:
        session.audio_pipeline.update_session(
            sessionid=session.sessionid,
            userid=session.userid,
        )
        await session.audio_pipeline.push_pcm(raw)

    save_pcm_chunk(session, raw)


async def handle_pcm_binary(conn_id: str, raw: bytes) -> None:
    """Primary audio path: binary WebSocket frame = PCM chunk (no base64)."""
    await ingest_pcm_bytes(conn_id, raw)


async def handle_pcm_chunk(conn_id: str, msg: dict[str, Any]) -> None:
    """Legacy JSON + base64 PCM path for older clients."""
    import base64

    session = manager.sessions[conn_id]
    buffer_b64 = msg.get("buffer")
    if not isinstance(buffer_b64, str) or not buffer_b64:
        return

    sample_rate = int(msg.get("sampleRate") or msg.get("sample_rate") or PCM_SAMPLE_RATE)
    if sample_rate != PCM_SAMPLE_RATE:
        log.warning(
            "Unexpected sample rate %s from %s (expected %s)",
            sample_rate,
            conn_id,
            PCM_SAMPLE_RATE,
        )

    try:
        raw = base64.b64decode(buffer_b64, validate=False)
    except Exception:
        log.warning("Invalid base64 PCM chunk from %s", conn_id)
        return

    if msg.get("userid"):
        session.userid = str(msg["userid"])
    if msg.get("sessionid"):
        session.sessionid = str(msg["sessionid"])

    await ingest_pcm_bytes(conn_id, raw)


async def handle_media_chunk(conn_id: str, msg: dict[str, Any]) -> None:
    """Legacy webm path — kept for older clients."""
    log.warning(
        "Received legacy mediarecorder-buffer from %s; client should send pcm-buffer",
        conn_id,
    )
    session = manager.sessions[conn_id]
    session.chunk_count += 1


async def handle_chat_with_ai(conn_id: str, msg: dict[str, Any]) -> None:
    query = str(msg.get("query") or "").strip()
    log.info("chat-with-ai query=%r session=%s", query, msg.get("sessionid"))

    await asyncio.sleep(0.4)
    await manager.send_json(
        conn_id,
        {
            "type": "chat-with-ai-response",
            "content": [f"Echo: {query}" if query else "Hello from the overlay server."],
            "ai_chat": f"You asked: **{query}**" if query else "How can I help?",
            "res_timestamp": utc_timestamp(),
        },
    )


async def handle_generate_filler(conn_id: str, msg: dict[str, Any]) -> None:
    session = manager.sessions.get(conn_id, SessionState())
    log.info("generate-filler session=%s", msg.get("sessionid"))

    await asyncio.sleep(0.5)
    await manager.send_json(
        conn_id,
        {
            "type": "chat-with-ai-response",
            "transcript": "Customer mentioned billing concerns and asked about plan options.",
            "ai_prompt": (
                "**Suggested response:**\n"
                "- Acknowledge the billing question\n"
                "- Offer to review their current plan\n"
                "- Confirm next steps before ending the call"
            ),
            "res_timestamp": utc_timestamp(),
            "sessionid": session.sessionid,
        },
    )


async def handle_room_update(conn_id: str, msg: dict[str, Any]) -> None:
    session = manager.sessions[conn_id]
    session.room_id = str(msg.get("roomid") or msg.get("roomId") or "")
    log.info("room-update roomid=%s session=%s", session.room_id, session.sessionid)


async def handle_data_info_update(conn_id: str, msg: dict[str, Any]) -> None:
    data_info = msg.get("data_info")
    log.info("data-info-update-req session=%s fields=%s", msg.get("sessionid"), len(data_info or []))


async def handle_recall_buffer(conn_id: str, msg: dict[str, Any]) -> None:
    log.info("recall-buffer session=%s", msg.get("sessionid"))


async def dispatch_message(conn_id: str, msg: dict[str, Any]) -> None:
    msg_type = str(msg.get("type") or "").strip().lower()

    handlers = {
        "client-init": handle_client_init,
        "asr-config": handle_asr_config,
        "lid-config": handle_lid_config,
        "pcm-buffer": handle_pcm_chunk,
        "mediarecorder-buffer": handle_media_chunk,
        "chat-with-ai": handle_chat_with_ai,
        "generate-filler": handle_generate_filler,
        "room-update": handle_room_update,
        "data-info-update-req": handle_data_info_update,
        "recall-buffer": handle_recall_buffer,
    }

    handler = handlers.get(msg_type)
    if handler:
        await handler(conn_id, msg)
    else:
        log.debug("Unhandled message type %r from %s", msg_type, conn_id)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    conn_id = str(uuid.uuid4())
    await manager.connect(ws, conn_id)

    try:
        while True:
            message = await ws.receive()

            if message.get("type") == "websocket.disconnect":
                break

            pcm_bytes = message.get("bytes")
            if pcm_bytes:
                await handle_pcm_binary(conn_id, pcm_bytes)
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue

            try:
                msg = json.loads(raw_text)
            except json.JSONDecodeError:
                log.warning("Non-JSON WebSocket text message from %s", conn_id)
                continue

            if not isinstance(msg, dict):
                continue

            await dispatch_message(conn_id, msg)
    except WebSocketDisconnect:
        await manager.disconnect(conn_id)
    except Exception:
        log.exception("WebSocket error for %s", conn_id)
        await manager.disconnect(conn_id)


def main() -> None:
    import sys
    import uvicorn

    log.info("Python executable: %s", sys.executable)
    log.info("Starting Vitt overlay server on http://%s:%s", HOST, PORT)
    log.info("WebSocket endpoint: ws://localhost:%s/ws", PORT)
    log.info("PCM audio: %s Hz s16le mono, binary WebSocket frames (~200 ms/chunk)", PCM_SAMPLE_RATE)
    log.info("Hardcoded logins: demo@vitt.com/demo123, admin/admin123")
    uvicorn.run("server:app", host=HOST, port=PORT, reload=False)


if __name__ == "__main__":
    main()
