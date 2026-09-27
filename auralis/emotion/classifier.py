"""
Acoustic emotion classification using a Wav2Vec2 model fine-tuned for
speech emotion recognition.

Unlike the STT module (which cares about *words*), this module never looks at
the transcript — it classifies emotion purely from the audio waveform itself
(pitch, tone, pace), which is the whole point per the project brief: "the LLM
reads the text but doesn't hear the tone."

Model: we use a public Wav2Vec2 checkpoint fine-tuned on emotional speech
(e.g. `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`, which outputs
continuous arousal/valence/dominance rather than fixed categories — dimensional
emotion is a better fit here than 6 fixed labels, since "panicked" is really
"high arousal + negative valence", not its own hardcoded class).

Swap MODEL_ID below for a categorical model (e.g. one trained on RAVDESS) if
you'd rather work with discrete labels like "angry"/"calm"/"fearful".
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("auralis.emotion")

SAMPLE_RATE = 16000
MODEL_ID = "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"


@dataclass
class EmotionResult:
    arousal: float   # 0 (calm) -> 1 (highly activated/excited/panicked)
    valence: float   # 0 (negative) -> 1 (positive)
    dominance: float  # 0 (submissive) -> 1 (in control)

    def label(self) -> str:
        """A rough human-readable label derived from the arousal/valence
        quadrant. This is a simple heuristic, not a model output — refine
        the thresholds once you've tested against real voice samples."""
        if self.arousal > 0.6 and self.valence < 0.4:
            return "panicked/distressed"
        if self.arousal > 0.6 and self.valence >= 0.4:
            return "excited/energetic"
        if self.arousal <= 0.6 and self.valence < 0.4:
            return "sad/low"
        return "calm/content"


class EmotionClassifier:
    def __init__(self, model_id: str = MODEL_ID, device: str = "cpu"):
        logger.info(f"Loading emotion model '{model_id}' (downloads from Hugging Face on first run)...")
        self.device = device
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def classify(self, pcm: np.ndarray) -> EmotionResult:
        """pcm: mono float32 audio at SAMPLE_RATE, same format the STT module uses —
        so this can run on the exact same buffered audio, no separate capture needed."""
        inputs = self.processor(pcm, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        logits = self.model(**inputs).logits.squeeze().cpu().numpy()

        # This checkpoint outputs [arousal, dominance, valence] in that order —
        # double-check against the model card if you swap MODEL_ID.
        arousal, dominance, valence = float(logits[0]), float(logits[1]), float(logits[2])
        return EmotionResult(arousal=arousal, valence=valence, dominance=dominance)


if __name__ == "__main__":
    import sys
    from stt.transcriber import Transcriber  # reuse for file loading convenience

    if len(sys.argv) < 2:
        print("Usage: python -m emotion.classifier <audio_file.wav>")
        sys.exit(1)

    import soundfile as sf
    audio, sr = sf.read(sys.argv[1])
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE}Hz audio, got {sr}Hz — resample first.")

    clf = EmotionClassifier()
    result = clf.classify(audio.astype(np.float32))
    print(f"Arousal={result.arousal:.2f} Valence={result.valence:.2f} "
          f"Dominance={result.dominance:.2f} -> {result.label()}")
