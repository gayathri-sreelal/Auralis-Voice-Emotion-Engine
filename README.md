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
| `vad/` — Voice activity detection | ⏳ Week 2 | Silero VAD |
| `llm/` — Emotion-aware context engine | ⏳ Week 2 | Llama 3 via Ollama |
| `emotion/` — Acoustic emotion classifier | ⏳ Week 2 | Wav2Vec2 |
| `tts/` — Streaming, emotion-conditioned speech synthesis | ⏳ Week 3 | XTTSv2 / Bark |
| Interruption handling (full-duplex) | ⏳ Week 4 | — |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Running (Week 1 milestone)

Start the signaling server:

```bash
uvicorn streaming.webrtc_server:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in a browser, click **Start Mic**, and grant
microphone permission. Watch the server console — every ~3 seconds it will
print a live transcript of what you said.

> First run downloads the Whisper model (from Hugging Face) — this needs
> normal internet access and may take a minute depending on `WHISPER_MODEL` size.

### Testing the STT module standalone (no mic needed)

```bash
python -m stt.transcriber path/to/any_audio.wav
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

## Next steps (Week 2)

1. Wire Silero VAD into `consume_audio_track()` to replace the fixed flush window.
2. Build `emotion/classifier.py` using a Wav2Vec2 model fine-tuned for
   arousal/valence, run on the same buffered audio as STT.
3. Build `llm/context_engine.py` — a local Llama 3 (via Ollama) prompted with
   a persona, taking the transcript + detected emotion as injected context.
4. Measure Time-to-First-Token (TTFT) from end-of-utterance to first LLM token.
