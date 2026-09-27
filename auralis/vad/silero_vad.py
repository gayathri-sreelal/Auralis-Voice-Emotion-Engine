"""
Voice Activity Detection using Silero VAD.

Week 1 flushed the STT buffer on a fixed timer (every 3 seconds), which is crude —
it can cut a sentence in half or wait too long after the person's already done
talking. This module replaces that with real end-of-utterance detection: we feed
it small audio frames continuously, and it tells us the moment speech actually
stops, so the pipeline can react immediately instead of waiting on a clock.

The silero-vad pip package ships its ONNX model bundled in the package itself,
so no model download / internet access is needed at runtime (unlike Whisper).
"""

import logging
from dataclasses import dataclass

import numpy as np
from silero_vad import load_silero_vad, VADIterator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auralis.vad")

SAMPLE_RATE = 16000

# Silero VAD expects fixed-size frames: 512 samples at 16kHz (~32ms)
FRAME_SAMPLES = 512


@dataclass
class VADEvent:
    kind: str          # "speech_start" | "speech_end"
    timestamp_s: float


class EndOfUtteranceDetector:
    """Wraps Silero VAD's streaming iterator to emit speech_start / speech_end
    events as audio frames are pushed in. `speech_end` is the signal the
    pipeline should use to flush the STT buffer and move on to the LLM,
    instead of the fixed timer used in Week 1.
    """

    def __init__(self, threshold: float = 0.5, min_silence_duration_ms: int = 500):
        logger.info("Loading Silero VAD model (bundled, no download needed)...")
        self.model = load_silero_vad()
        self.iterator = VADIterator(
            self.model,
            sampling_rate=SAMPLE_RATE,
            threshold=threshold,
            min_silence_duration_ms=min_silence_duration_ms,
        )
        self._frame_buffer = np.zeros(0, dtype=np.float32)
        self._sample_count = 0
        self.is_speaking = False

    def push(self, pcm_chunk: np.ndarray) -> list[VADEvent]:
        """Feed an arbitrary-length float32 PCM chunk in. Internally this is
        sliced into Silero's required fixed frame size. Returns any VAD events
        that occurred while processing this chunk (usually 0 or 1)."""
        events: list[VADEvent] = []
        self._frame_buffer = np.concatenate([self._frame_buffer, pcm_chunk])

        while len(self._frame_buffer) >= FRAME_SAMPLES:
            frame = self._frame_buffer[:FRAME_SAMPLES]
            self._frame_buffer = self._frame_buffer[FRAME_SAMPLES:]
            self._sample_count += FRAME_SAMPLES

            result = self.iterator(frame, return_seconds=True)
            if result:
                if "start" in result and not self.is_speaking:
                    self.is_speaking = True
                    events.append(VADEvent(kind="speech_start", timestamp_s=result["start"]))
                    logger.info("Speech started")
                if "end" in result and self.is_speaking:
                    self.is_speaking = False
                    events.append(VADEvent(kind="speech_end", timestamp_s=result["end"]))
                    logger.info("Speech ended -> flush STT buffer now")

        return events

    def reset(self):
        self.iterator.reset_states()
        self.is_speaking = False


if __name__ == "__main__":
    # Smoke test with synthetic audio: silence -> tone -> silence
    detector = EndOfUtteranceDetector()

    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    t = np.linspace(0, 1, SAMPLE_RATE, dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)  # not real speech,
    # just enough signal to exercise the pipeline end-to-end without a mic.

    all_events = []
    for chunk in [silence, tone, tone, silence, silence]:
        all_events.extend(detector.push(chunk))

    print(f"Events detected: {all_events}")
    print("(Note: a synthetic tone won't reliably trigger real speech detection —")
    print(" this just confirms the module loads and runs without crashing.")
    print(" Test properly with real mic audio via the WebRTC pipeline.)")
