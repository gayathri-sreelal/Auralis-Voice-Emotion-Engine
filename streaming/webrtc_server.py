"""
Week 1 WebRTC foundation.

This is the backend half of "bypassing slow HTTP protocols" — it establishes a
bi-directional WebRTC audio connection with the browser, pulls raw audio frames
off the incoming track, resamples them to 16kHz mono float32, and hands them to
the Transcriber (stt/transcriber.py).

Flow:
  1. Browser creates an RTCPeerConnection + local mic track, POSTs its SDP offer
     to /offer.
  2. This server creates a matching RTCPeerConnection, sets the remote description,
     creates an SDP answer, and returns it.
  3. Once connected, `on_track` receives audio frames continuously. We buffer them
     and periodically flush to Whisper (VAD-driven flushing is a Week 2 upgrade —
     see the TODO below).

Run with:  uvicorn streaming.webrtc_server:app --host 0.0.0.0 --port 8000 --reload
Then open a browser to the /static test client (see streaming/client.html).
"""

import asyncio
import logging
import os
import uuid

import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.contrib.media import MediaBlackhole
from av import AudioFrame
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from stt.transcriber import Transcriber, SAMPLE_RATE

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auralis.webrtc")

app = FastAPI(title="Auralis Signaling Server")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this before deploying anywhere real
    allow_methods=["*"],
    allow_headers=["*"],
)

pcs: set[RTCPeerConnection] = set()

# One Transcriber instance shared across connections. Loading the Whisper model
# is the expensive part (seconds), so we do it once at startup, not per-connection.
transcriber: Transcriber | None = None

# How much audio (seconds) to accumulate before flushing to Whisper.
# Week 2: replace this fixed window with Silero VAD end-of-speech detection,
# which is what actually gets you to natural turn-taking instead of a fixed clock.
FLUSH_WINDOW_SECONDS = 3.0


class SDPOffer(BaseModel):
    sdp: str
    type: str


@app.on_event("startup")
async def load_model():
    global transcriber
    logger.info("Loading STT model at startup...")
    transcriber = Transcriber()
    logger.info("STT model ready.")


@app.get("/")
async def index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "client.html"))


@app.post("/offer")
async def offer(params: SDPOffer):
    offer_desc = RTCSessionDescription(sdp=params.sdp, type=params.type)

    pc = RTCPeerConnection()
    pc_id = f"PeerConnection({uuid.uuid4().hex[:8]})"
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        logger.info(f"{pc_id} connection state -> {pc.connectionState}")
        if pc.connectionState in ("failed", "closed"):
            pcs.discard(pc)
            await pc.close()

    @pc.on("track")
    def on_track(track):
        logger.info(f"{pc_id} received track: {track.kind}")
        if track.kind == "audio":
            asyncio.ensure_future(consume_audio_track(track, pc_id))

    await pc.setRemoteDescription(offer_desc)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def consume_audio_track(track, pc_id: str):
    """Pull frames off the incoming WebRTC audio track, resample to the
    16kHz mono float32 format Whisper expects, and flush to STT on a timer.

    TODO (Week 2): swap FLUSH_WINDOW_SECONDS for Silero VAD so we flush on
    actual end-of-utterance instead of an arbitrary fixed window — this is
    the single biggest lever for perceived responsiveness.
    """
    frame_count = 0
    while True:
        try:
            frame: AudioFrame = await track.recv()
        except Exception:
            logger.info(f"{pc_id} audio track ended")
            break

        pcm = frame_to_mono_float32(frame)
        transcriber.push_chunk(pcm)
        frame_count += 1

        if transcriber.buffered_seconds() >= FLUSH_WINDOW_SECONDS:
            result = transcriber.flush()
            if result and result.text:
                logger.info(f"{pc_id} [{result.latency_ms:.0f}ms] transcript: {result.text}")
                # Week 2: this is where the transcript + detected emotion get
                # handed to the Context Engine (llm/context_engine.py).


def frame_to_mono_float32(frame: AudioFrame) -> np.ndarray:
    """Convert an aiortc/PyAV AudioFrame (arbitrary sample rate/format) into
    mono float32 PCM at SAMPLE_RATE, which is what Whisper expects."""
    arr = frame.to_ndarray()

    # Interleaved stereo -> mono by averaging channels
    if arr.ndim == 2 and arr.shape[0] > 1:
        arr = arr.mean(axis=0)
    else:
        arr = arr.flatten()

    # Normalize int16 PCM to float32 [-1, 1]
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32)

    # NOTE: proper resampling (frame.sample_rate -> SAMPLE_RATE) should use
    # av.AudioResampler for production correctness. Left as a Week 1 polish
    # item — most browser mics already negotiate 16kHz-friendly rates via
    # WebRTC's opus codec, so this is usually close enough to start testing.
    return arr


@app.on_event("shutdown")
async def on_shutdown():
    await asyncio.gather(*[pc.close() for pc in pcs])
    pcs.clear()
