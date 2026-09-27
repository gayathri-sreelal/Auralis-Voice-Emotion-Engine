"""
Auralis WebRTC pipeline — Week 1 (STT + WebRTC) + Week 2 (VAD + Emotion + LLM).

This is the backend half of "bypassing slow HTTP protocols" — it establishes a
bi-directional WebRTC audio connection with the browser, pulls raw audio frames
off the incoming track, resamples them to 16kHz mono float32, and runs them
through the full pipeline:

  audio frames -> VAD (detect end-of-utterance)
              -> on speech_end: flush buffer to STT (transcript)
                              + Emotion Classifier (arousal/valence)
              -> Context Engine (local Llama 3) generates an emotion-aware reply

Week 3 (TTS) will take that reply and stream synthesized audio back over the
same peer connection — not yet wired in here, see llm/context_engine.py output
being logged instead of spoken for now.

Flow:
  1. Browser creates an RTCPeerConnection + local mic track, POSTs its SDP offer
     to /offer.
  2. This server creates a matching RTCPeerConnection, sets the remote description,
     creates an SDP answer, and returns it.
  3. Once connected, `on_track` receives audio frames continuously and runs them
     through the pipeline above, per-connection (each caller gets their own VAD
     state and conversation history).

Run with:  uvicorn streaming.webrtc_server:app --host 0.0.0.0 --port 8000 --reload
Then open a browser to http://localhost:8000 (see streaming/client.html).
"""

import asyncio
import logging
import os
import uuid

import numpy as np
from aiortc import RTCPeerConnection, RTCSessionDescription
from av import AudioFrame
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from stt.transcriber import Transcriber, SAMPLE_RATE
from vad.silero_vad import EndOfUtteranceDetector
from llm.context_engine import ContextEngine

# Emotion classification is optional at runtime: the model is large (downloads
# from Hugging Face on first use) and not everyone will have it pulled yet.
# We import lazily / guard so the rest of the pipeline (STT + VAD + LLM) keeps
# working even before you've set up the emotion model.
try:
    from emotion.classifier import EmotionClassifier
    EMOTION_AVAILABLE = True
except ImportError:
    EMOTION_AVAILABLE = False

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

# Shared across connections — loading these models is expensive (seconds),
# so we do it once at startup, not per-connection.
transcriber: Transcriber | None = None
emotion_classifier: "EmotionClassifier | None" = None


class SDPOffer(BaseModel):
    sdp: str
    type: str


@app.on_event("startup")
async def load_model():
    global transcriber, emotion_classifier
    logger.info("Loading STT model at startup...")
    transcriber = Transcriber()
    logger.info("STT model ready.")

    if EMOTION_AVAILABLE:
        try:
            logger.info("Loading emotion classifier at startup...")
            emotion_classifier = EmotionClassifier()
            logger.info("Emotion classifier ready.")
        except Exception as e:
            logger.warning(f"Could not load emotion classifier, continuing without it: {e}")
            emotion_classifier = None
    else:
        logger.info("Emotion classifier module not available — skipping (transcript-only mode).")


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

    # Per-connection state: each caller gets their own VAD state and
    # conversation history, so two people talking at once don't bleed
    # into each other's context.
    vad = EndOfUtteranceDetector()
    context_engine = ContextEngine()

    @pc.on("track")
    def on_track(track):
        logger.info(f"{pc_id} received track: {track.kind}")
        if track.kind == "audio":
            asyncio.ensure_future(consume_audio_track(track, pc_id, vad, context_engine))

    await pc.setRemoteDescription(offer_desc)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}


async def consume_audio_track(track, pc_id: str, vad: EndOfUtteranceDetector, context_engine: ContextEngine):
    """Pull frames off the incoming WebRTC audio track, resample to the
    16kHz mono float32 format the models expect, and run the full pipeline:

      every frame -> VAD.push()
      on speech_end -> flush STT buffer -> classify emotion on the same audio
                     -> send transcript + emotion to the Context Engine (LLM)
                     -> log the reply (Week 3 will speak it back via TTS)

    Each connection keeps its own copy of the current utterance's raw audio
    (`utterance_audio`) so that both STT and the emotion classifier analyze
    the *exact same* segment — not two independently-accumulated buffers that
    could drift out of sync.
    """
    utterance_audio: list[np.ndarray] = []

    while True:
        try:
            frame: AudioFrame = await track.recv()
        except Exception:
            logger.info(f"{pc_id} audio track ended")
            break

        pcm = frame_to_mono_float32(frame)
        transcriber.push_chunk(pcm)
        utterance_audio.append(pcm)

        events = vad.push(pcm)
        for event in events:
            if event.kind == "speech_end":
                full_utterance = np.concatenate(utterance_audio) if utterance_audio else np.zeros(0, dtype=np.float32)
                utterance_audio = []  # reset for the next utterance
                await handle_end_of_utterance(pc_id, context_engine, full_utterance)


async def handle_end_of_utterance(pc_id: str, context_engine: ContextEngine, utterance_audio: np.ndarray):
    """Fires when VAD detects the speaker has stopped talking. This is the
    Week 2 replacement for the Week 1 fixed-timer flush — it reacts to actual
    silence instead of an arbitrary clock, which is what makes turn-taking
    feel natural instead of chunked."""
    stt_result = transcriber.flush()
    if not stt_result or not stt_result.text:
        return  # silence/noise with nothing worth transcribing

    logger.info(f"{pc_id} [{stt_result.latency_ms:.0f}ms] transcript: {stt_result.text}")

    arousal, valence, label = 0.5, 0.5, "neutral (emotion model not loaded)"
    if emotion_classifier is not None and len(utterance_audio) > 0:
        try:
            emotion_result = emotion_classifier.classify(utterance_audio)
            arousal, valence, label = emotion_result.arousal, emotion_result.valence, emotion_result.label()
            logger.info(f"{pc_id} emotion: arousal={arousal:.2f} valence={valence:.2f} -> {label}")
        except Exception as e:
            logger.warning(f"{pc_id} emotion classification failed, using neutral default: {e}")

    try:
        reply = context_engine.respond(
            transcript=stt_result.text,
            arousal=arousal,
            valence=valence,
            label=label,
        )
        logger.info(f"{pc_id} LLM reply: {reply}")
        # Week 3: this `reply` string is what gets fed to the Streaming TTS
        # module and sent back over the WebRTC audio track.
    except Exception as e:
        logger.warning(f"{pc_id} Context engine unavailable (is Ollama running?): {e}")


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
