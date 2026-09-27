"""
Real-time-friendly STT wrapper around faster-whisper.

Design notes (per the Week 1 goal — transcribe mic input in under ~200ms per chunk):
- We use CTranslate2-backed faster-whisper instead of vanilla openai-whisper because
  it's 4x faster on CPU and supports int8 quantization.
- Audio arrives as raw PCM float32 chunks (from WebRTC) rather than a full file, so
  this module is built around `transcribe_chunk`, not just `transcribe_file`.
- A rolling buffer accumulates audio until either (a) enough audio has built up, or
  (b) an external VAD (Week 2) signals end-of-utterance, then flushes to Whisper.
  For now (Week 1) we flush on a fixed duration window — VAD-driven flushing is a
  Week 2 upgrade (see vad/silero_vad.py once you build it).
"""

import os
import time
import logging
from dataclasses import dataclass, field

import numpy as np
from faster_whisper import WhisperModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auralis.stt")

SAMPLE_RATE = 16000  # Whisper expects 16kHz mono


@dataclass
class TranscriptionResult:
    text: str
    language: str
    latency_ms: float
    is_final: bool = True


class Transcriber:
    def __init__(
        self,
        model_size: str | None = None,
        device: str | None = None,
        compute_type: str | None = None,
    ):
        model_size = model_size or os.getenv("WHISPER_MODEL", "base")
        device = device or os.getenv("WHISPER_DEVICE", "cpu")
        compute_type = compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")

        logger.info(f"Loading faster-whisper model='{model_size}' device={device} compute={compute_type}")
        t0 = time.time()
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
        logger.info(f"Model loaded in {time.time() - t0:.2f}s")

        # Rolling PCM buffer for streaming chunks
        self._buffer = np.zeros(0, dtype=np.float32)

    def transcribe_file(self, path: str, language: str | None = None) -> TranscriptionResult:
        """One-shot transcription of a full audio file. Useful for testing the
        pipeline before wiring up live WebRTC audio."""
        t0 = time.time()
        segments, info = self.model.transcribe(path, language=language, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments)
        latency_ms = (time.time() - t0) * 1000
        return TranscriptionResult(text=text.strip(), language=info.language, latency_ms=latency_ms)

    def push_chunk(self, pcm_chunk: np.ndarray):
        """Append a chunk of float32 PCM audio (mono, 16kHz) coming from the
        WebRTC audio track into the rolling buffer."""
        self._buffer = np.concatenate([self._buffer, pcm_chunk])

    def buffered_seconds(self) -> float:
        return len(self._buffer) / SAMPLE_RATE

    def flush(self, language: str | None = None) -> TranscriptionResult | None:
        """Transcribe whatever is currently in the buffer and clear it.
        Call this when VAD detects silence (Week 2) or a max window is hit."""
        if len(self._buffer) == 0:
            return None

        t0 = time.time()
        segments, info = self.model.transcribe(
            self._buffer, language=language, beam_size=1, vad_filter=True
        )
        text = " ".join(seg.text.strip() for seg in segments)
        latency_ms = (time.time() - t0) * 1000

        self._buffer = np.zeros(0, dtype=np.float32)

        return TranscriptionResult(text=text.strip(), language=info.language, latency_ms=latency_ms)


if __name__ == "__main__":
    # Quick smoke test: python -m stt.transcriber path/to/audio.wav
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m stt.transcriber <audio_file.wav>")
        sys.exit(1)

    t = Transcriber()
    result = t.transcribe_file(sys.argv[1])
    print(f"[{result.language}] ({result.latency_ms:.0f}ms) {result.text}")
