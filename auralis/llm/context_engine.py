"""
Emotion-aware conversational engine, powered by a local Llama 3 via Ollama.

This is where the "de-escalation" behavior from the project brief actually
happens: the detected arousal/valence from emotion/classifier.py gets injected
into the prompt as explicit context, so the model's response tone adapts to
how the person sounds — not just what they said.

Requires Ollama running locally (https://ollama.com) with a model pulled:
    ollama pull llama3
"""

import logging
import os
from dataclasses import dataclass, field

import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auralis.llm")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# This is the "specific persona" the project brief calls for — a crisis
# negotiation trainer. Swap this per use case; the important part is that
# {emotion_context} gets threaded into every turn, not just the system prompt,
# since Llama 3 tends to lose earlier system-prompt instructions over a long
# conversation otherwise.
SYSTEM_PROMPT = """You are a calm, experienced crisis negotiation trainer AI. \
You are role-playing as the de-escalation counterpart to a trainee who is \
practicing handling a tense situation. Keep responses short (2-3 sentences), \
speak naturally as if talking out loud, and always acknowledge the emotional \
state you're told the speaker is in before responding to the content of what \
they said."""


@dataclass
class ConversationTurn:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class ContextEngine:
    history: list[ConversationTurn] = field(default_factory=list)
    model: str = OLLAMA_MODEL
    host: str = OLLAMA_HOST

    def _emotion_context_line(self, arousal: float, valence: float, label: str) -> str:
        return (
            f"[Detected voice emotion — arousal: {arousal:.2f}, valence: {valence:.2f} "
            f"({label}). Respond in a way that matches or appropriately counters this "
            f"emotional state.]"
        )

    def respond(self, transcript: str, arousal: float, valence: float, label: str) -> str:
        """Takes the STT transcript plus the emotion classifier's output and
        gets a response from the local LLM. This is the "Context Engine" module
        from the project spec — the LLM never sees raw audio, only text + the
        emotion metadata we've already extracted."""
        emotion_line = self._emotion_context_line(arousal, valence, label)
        user_message = f"{emotion_line}\nUser said: \"{transcript}\""

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for turn in self.history:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_message})

        logger.info(f"Sending to {self.model}: emotion={label} transcript='{transcript}'")

        response = requests.post(
            f"{self.host}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=30,
        )
        response.raise_for_status()
        reply = response.json()["message"]["content"]

        self.history.append(ConversationTurn(role="user", content=user_message))
        self.history.append(ConversationTurn(role="assistant", content=reply))

        return reply

    def reset(self):
        self.history.clear()


if __name__ == "__main__":
    # Smoke test — requires Ollama running locally with llama3 pulled.
    # python -m llm.context_engine
    engine = ContextEngine()
    try:
        reply = engine.respond(
            transcript="I don't know what to do, everything is falling apart!",
            arousal=0.85,
            valence=0.15,
            label="panicked/distressed",
        )
        print(f"LLM reply: {reply}")
    except requests.exceptions.ConnectionError:
        print("Could not reach Ollama. Make sure it's running: `ollama serve`")
        print("And that the model is pulled: `ollama pull llama3`")
