"""
Dataset loading, filtering, and feature extraction for Whisper Urdu fine-tuning.
Run standalone to download + cache the dataset before training:
    python data_prep.py
"""

import re
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, List, Union

import torch
from datasets import Audio, DatasetDict, load_dataset
from transformers import WhisperFeatureExtractor, WhisperTokenizer

import config


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_common_voice() -> DatasetDict:
    """
    Download and return the Google FLEURS Urdu dataset as a DatasetDict
    with 'train' and 'validation' splits, resampled to 16 kHz.

    FLEURS (Few-shot Learning Evaluation of Universal Representations of Speech)
    is a Google dataset covering 102 languages. It requires no login or license
    acceptance — it is fully public on Hugging Face.

    FLEURS Urdu (ur_pk) approximate sizes:
        train:      ~1,100 examples
        validation: ~298 examples
        test:       ~400 examples
    """
    print(f"Loading FLEURS '{config.DATASET_LANGUAGE}' — no login required …")

    # Load train and validation splits separately and combine into a DatasetDict.
    # trust_remote_code=True is required for script-based datasets (like FLEURS)
    # in datasets 3.x. Pinned to <4.0.0 in requirements.txt to keep this working.
    train_ds = load_dataset(config.DATASET_ID, config.DATASET_LANGUAGE, split="train",      trust_remote_code=True)
    val_ds   = load_dataset(config.DATASET_ID, config.DATASET_LANGUAGE, split="validation", trust_remote_code=True)
    ds = DatasetDict({"train": train_ds, "validation": val_ds})

    # FLEURS has many columns (id, path, gender, lang_id, …).
    # Keep only audio and the transcription text; drop everything else.
    keep = {"audio", config.TEXT_COLUMN}
    for split in ds:
        remove = [c for c in ds[split].column_names if c not in keep]
        ds[split] = ds[split].remove_columns(remove)

    # Whisper requires audio at exactly 16 kHz. cast_column resamples on-the-fly.
    ds = ds.cast_column("audio", Audio(sampling_rate=16_000))

    # Optional caps — set MAX_TRAIN_SAMPLES in config.py to a small number (e.g. 200)
    # for a quick smoke-test before committing to a full training run.
    if config.MAX_TRAIN_SAMPLES:
        ds["train"] = ds["train"].select(range(config.MAX_TRAIN_SAMPLES))
    if config.MAX_EVAL_SAMPLES:
        ds["validation"] = ds["validation"].select(range(config.MAX_EVAL_SAMPLES))

    print(f"  train: {len(ds['train'])}  |  validation: {len(ds['validation'])}")
    return ds


def clean_text(text: str) -> str:
    """Minimal Urdu text normalisation — strip leading/trailing whitespace."""
    text = text.strip()
    # Remove characters that are not Urdu script, spaces, or basic punctuation
    text = re.sub(r"[^؀-ۿ\s،۔؟!]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_prepare_fn(
    feature_extractor: WhisperFeatureExtractor,
    tokenizer: WhisperTokenizer,
) -> callable:
    """Returns a map-compatible function that converts raw examples to model inputs."""

    def prepare(batch: Dict[str, Any]) -> Dict[str, Any]:
        audio = batch["audio"]
        array = np.array(audio["array"], dtype=np.float32)
        sr    = audio["sampling_rate"]

        # Trim / pad to Whisper's 30-second window
        max_len = int(config.MAX_AUDIO_DURATION_S * sr)
        array   = array[:max_len]

        batch["input_features"] = feature_extractor(
            array, sampling_rate=sr, return_tensors="pt"
        ).input_features[0]

        sentence = clean_text(batch[config.TEXT_COLUMN])
        batch["labels"] = tokenizer(sentence).input_ids
        return batch

    return prepare


# ── Data Collator ──────────────────────────────────────────────────────────────

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor_feature_extractor: WhisperFeatureExtractor
    tokenizer: WhisperTokenizer
    decoder_start_token_id: int

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        # Audio features are already fixed-size (128 × 3000 mel frames for large-v3)
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor_feature_extractor.pad(
            input_features, return_tensors="pt"
        )

        # Pad label sequences; replace padding token id with -100 so loss ignores it
        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.tokenizer.pad(
            label_features, return_tensors="pt"
        )
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )

        # Strip leading decoder_start_token if it was prepended during tokenisation
        if (labels[:, 0] == self.decoder_start_token_id).all():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ── Standalone run ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    feature_extractor = WhisperFeatureExtractor.from_pretrained(config.MODEL_ID)
    tokenizer = WhisperTokenizer.from_pretrained(
        config.MODEL_ID, language=config.LANGUAGE, task=config.TASK
    )

    ds = load_common_voice()
    prepare = build_prepare_fn(feature_extractor, tokenizer)

    print("Processing dataset (this may take a few minutes)…")
    ds = ds.map(
        prepare,
        remove_columns=["audio", config.TEXT_COLUMN],
        num_proc=1,   # keep 1 to avoid MPS forking issues on macOS
    )
    ds.save_to_disk("./processed_dataset")
    print("Saved to ./processed_dataset")
