"""
Evaluate the fine-tuned model and run inference on audio files.

Usage:
    # Evaluate on validation set
    python inference.py --mode eval

    # Transcribe a single audio file
    python inference.py --mode infer --audio path/to/audio.wav
"""

import argparse
import torch
import evaluate as hf_evaluate
from pathlib import Path
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperForConditionalGeneration,
    pipeline,
)
from peft import PeftModel
from datasets import load_from_disk, Audio

import config


def load_model(adapter_dir: str):
    print(f"Loading base model: {config.MODEL_ID}")
    base = WhisperForConditionalGeneration.from_pretrained(
        config.MODEL_ID, dtype=torch.float32
    )
    print(f"Applying LoRA adapter from: {adapter_dir}")
    model = PeftModel.from_pretrained(base, adapter_dir)
    model = model.merge_and_unload()   # merge LoRA weights for faster inference
    model.eval()
    return model


def run_eval(adapter_dir: str):
    feature_extractor = WhisperFeatureExtractor.from_pretrained(adapter_dir)
    tokenizer = WhisperTokenizer.from_pretrained(
        adapter_dir, language=config.LANGUAGE, task=config.TASK
    )
    model = load_model(adapter_dir)
    model.to(config.DEVICE)

    ds_path = Path("./processed_dataset")
    if not ds_path.exists():
        raise FileNotFoundError("Run data_prep.py first to generate ./processed_dataset")

    ds = load_from_disk(str(ds_path))
    val_ds = ds["validation"]

    wer_metric = hf_evaluate.load("wer")
    predictions, references = [], []

    forced_ids = tokenizer.get_decoder_prompt_ids(
        language=config.LANGUAGE, task=config.TASK
    )

    print("Running evaluation…")
    for i, sample in enumerate(val_ds):
        input_features = torch.tensor(sample["input_features"]).unsqueeze(0).to(config.DEVICE)
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features, forced_decoder_ids=forced_ids
            )
        pred_str = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        label_ids = [t for t in sample["labels"] if t != -100]
        ref_str = tokenizer.decode(label_ids, skip_special_tokens=True)

        predictions.append(pred_str)
        references.append(ref_str)

        if (i + 1) % 50 == 0:
            partial_wer = wer_metric.compute(predictions=predictions, references=references)
            print(f"  [{i+1}/{len(val_ds)}] WER so far: {partial_wer:.4f}")

    final_wer = wer_metric.compute(predictions=predictions, references=references)
    print(f"\nFinal WER on validation set: {final_wer:.4f}")
    return final_wer


def run_infer(adapter_dir: str, audio_path: str):
    feature_extractor = WhisperFeatureExtractor.from_pretrained(adapter_dir)
    tokenizer = WhisperTokenizer.from_pretrained(
        adapter_dir, language=config.LANGUAGE, task=config.TASK
    )
    model = load_model(adapter_dir)

    asr = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        device=config.DEVICE,
        generate_kwargs={"language": config.LANGUAGE.lower(), "task": config.TASK},
    )

    result = asr(audio_path, chunk_length_s=30, stride_length_s=5)
    print(f"\nTranscription:\n{result['text']}")
    return result["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["eval", "infer"], default="eval",
        help="eval: compute WER on validation set | infer: transcribe an audio file"
    )
    parser.add_argument(
        "--adapter", default="./whisper-large-v3-urdu-lora/final_lora_adapter",
        help="Path to the saved LoRA adapter directory"
    )
    parser.add_argument("--audio", default=None, help="Audio file path (infer mode only)")
    args = parser.parse_args()

    if args.mode == "eval":
        run_eval(args.adapter)
    else:
        if not args.audio:
            raise ValueError("--audio is required for infer mode")
        run_infer(args.adapter, args.audio)
