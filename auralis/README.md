# Auralis — Real-Time Voice-to-Voice Emotion Engine

**Domain:** Generative Audio & Low-Latency Streaming
**Infotact Solutions — Project 2 (Month 2)**

Most conversational AI relies on a slow, three-step pipeline (Speech-to-Text →
LLM → Text-to-Speech) that introduces 3–5 seconds of latency and strips away
the emotional tone of the speaker's voice. Auralis extracts *both* the words
and the acoustic emotion from a live audio stream, feeds an emotion-aware LLM,
and streams back emotionally-matched synthesized speech in near real-time.

## Architecture

| Module | Status | Tech |
|---|---|---|
| `stt/` — Speech-to-text + streaming buffer | ✅ Week 1 | faster-whisper |
| `streaming/` — WebRTC signaling + audio ingestion | ✅ Week 1 | FastAPI, aiortc |
| `vad/` — End-of-utterance detection (replaces fixed-timer flush) | ✅ Week 2 | Silero VAD |
| `emotion/` — Acoustic emotion classifier (arousal/valence) | ✅ Week 2 | Wav2Vec2 |
| `llm/` — Emotion-aware context engine | ✅ Week 2 | Llama 3 via Ollama |
| `tts/` — Streaming, emotion-conditioned speech synthesis | ⏳ Week 3 | XTTSv2 / Bark |
| Interruption handling (full-duplex) | ⏳ Week 4 | — |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Running (Week 1 + 2 milestone)

**Optional but recommended — start Ollama for the LLM reply step:**
```bash
ollama serve          # in its own terminal
ollama pull llama3    # one-time, ~4.7GB download
```
If Ollama isn't running, the pipeline still works end-to-end (STT + VAD +
emotion) — you'll just see a warning in the logs when it tries to reach the
Context Engine, instead of a generated reply.

**Start the signaling server:**
```bash
uvicorn streaming.webrtc_server:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in a browser, click **Start Mic**, grant
microphone permission, and talk. Instead of flushing on a fixed timer like
Week 1, the server now waits for Silero VAD to detect that you've actually
stopped talking, then in one go it:
1. Prints your transcript
2. Prints the detected arousal/valence/label (if the emotion model loaded)
3. Sends both to Llama 3 and prints its emotion-aware reply

> First run downloads the Whisper model + (if enabled) the emotion model from
> Hugging Face — needs normal internet access, may take a few minutes.

### Testing modules standalone (no mic needed)

```bash
python -m stt.transcriber path/to/any_audio.wav
python -m vad.silero_vad                          # synthetic smoke test
python -m emotion.classifier path/to/any_audio.wav  # needs a 16kHz wav
python -m llm.context_engine                      # needs Ollama running
```

## Design decisions worth knowing

- **faster-whisper over openai-whisper**: CTranslate2 backend, ~4x faster on
  CPU, supports int8 quantization — matters a lot when "under 200ms" is the
  target.
- **Fixed-window flushing (Week 1) → VAD-driven flushing (Week 2)**: right now
  `streaming/webrtc_server.py` flushes the STT buffer every `FLUSH_WINDOW_SECONDS`
  (3s). This is a placeholder. Once Silero VAD is wired in, we flush on actual
  end-of-utterance instead, which is what makes the conversation feel natural
  instead of chunked.
- **Audio resampling**: `frame_to_mono_float32()` currently does a naive
  int16→float32 conversion without proper resampling. Works for a first pass;
  swap in `av.AudioResampler` before this goes anywhere near production, since
  browser mic sample rates vary.

## Next steps (Week 3)

1. Build `tts/` using XTTSv2 or Bark — condition generation on the arousal/
   valence values already coming out of `emotion/classifier.py` so the
   synthesized reply's tone actually matches the situation.
2. Stream the TTS output back over the same WebRTC audio track in byte-chunks
   (don't wait for the whole reply to finish generating before playing it).
3. Measure Time-to-First-Token (TTFT) and end-to-end latency from
   end-of-utterance to first audio byte back — the project's target is
   sub-800ms total.

## Known limitations to fix as you go

- `frame_to_mono_float32()` does a naive conversion without proper resampling —
  swap in `av.AudioResampler` if you see garbled transcripts on some mics/browsers.
- Emotion classification currently reloads its own model separately from
  Whisper; both run on CPU by default — set `device="cuda"` in
  `emotion/classifier.py` and `WHISPER_DEVICE=cuda` in `.env` if you have a GPU.
- No interruption handling yet (Week 4) — if the LLM/TTS were mid-reply and the
  user started talking again, nothing stops it. That's the last big piece.
