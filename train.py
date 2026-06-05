"""
Main training script — Whisper large-v3 + LoRA fine-tuning on Urdu.

High-level flow:
  1. Load the audio feature extractor and text tokenizer from Whisper.
  2. Load (or pre-process) the Common Voice Urdu dataset.
  3. Load the full Whisper model weights.
  4. Wrap the model with LoRA — this adds tiny trainable matrices alongside the
     frozen original weights so we only update ~1-3% of all parameters.
  5. Train with Hugging Face's Seq2SeqTrainer, which handles the training loop,
     evaluation, checkpointing, and logging automatically.
  6. Save only the small LoRA adapter weights (not the full model).

Usage:
    python train.py
"""

# ── Standard library ──────────────────────────────────────────────────────────
import os                        # for building file paths
from pathlib import Path         # nicer path handling than raw strings

# ── Third-party ───────────────────────────────────────────────────────────────
import torch                     # PyTorch — the underlying deep learning framework
import numpy as np               # numerical operations (used implicitly by torch/datasets)
import evaluate                  # Hugging Face library for computing metrics like WER

# Hugging Face Transformers — provides the Whisper model, tokenizer, and trainer
from transformers import (
    WhisperFeatureExtractor,         # converts raw audio waveforms → mel-spectrogram features
    WhisperTokenizer,                # converts text ↔ token IDs for Whisper's vocabulary
    WhisperForConditionalGeneration, # the full Whisper encoder-decoder model
    Seq2SeqTrainingArguments,        # dataclass that holds every training hyperparameter
    Seq2SeqTrainer,                  # high-level training loop for encoder-decoder models
)

# Hugging Face PEFT — Parameter-Efficient Fine-Tuning
from peft import (
    LoraConfig,      # defines the LoRA rank, alpha, dropout, and which layers to target
    get_peft_model,  # wraps the model, freezing original weights and injecting LoRA adapters
)

# TrainerCallback lets us hook into training events (on_log, on_evaluate, etc.)
# to print live progress summaries in the terminal.
from transformers import TrainerCallback, TrainerState, TrainerControl

from datasets import load_from_disk  # load a dataset that was saved locally

# ── Local modules ─────────────────────────────────────────────────────────────
import config                        # all hyperparameters live here (see config.py)
from data_prep import (
    load_common_voice,                        # downloads + filters Common Voice Urdu
    build_prepare_fn,                         # builds the audio→features + text→tokens function
    DataCollatorSpeechSeq2SeqWithPadding,     # pads variable-length sequences into batches
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Evaluation Metrics
# ══════════════════════════════════════════════════════════════════════════════

# WER (Word Error Rate): measures errors at the word level.
#   Formula: (substitutions + deletions + insertions) / total reference words
#   Lower is better. 0.0 = perfect, 1.0 = every word wrong.
#
# CER (Character Error Rate): same formula but at the character level.
#   For Urdu script (right-to-left, connected letters), CER is often more
#   informative than WER because a single character error changes a whole word.
#   Lower is also better.
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")


def compute_metrics(pred, tokenizer: WhisperTokenizer):
    """
    Called by the Trainer after each evaluation step to compute WER and CER.

    pred.predictions : numpy array of token IDs predicted by the model
    pred.label_ids   : numpy array of ground-truth token IDs from the dataset
    """

    pred_ids  = pred.predictions
    label_ids = pred.label_ids

    # During training the DataCollator replaces padding positions with -100
    # so the loss function ignores them. Before decoding we must restore them
    # to the real padding token ID, otherwise the tokenizer will error.
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    # Decode token ID arrays back to human-readable Urdu strings.
    # skip_special_tokens=True removes <|startoftranscript|>, <|ur|>, etc.
    pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = wer_metric.compute(predictions=pred_str, references=label_str)
    cer = cer_metric.compute(predictions=pred_str, references=label_str)

    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
    }


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Live Visual Progress Callback
# ══════════════════════════════════════════════════════════════════════════════

class UrduTrainingVisualizer(TrainerCallback):
    """
    Prints a clean, readable training summary to the terminal at key moments:
      - on_log      : shows step, loss, and learning rate every logging_steps
      - on_evaluate : shows WER improvement and sample Urdu predictions vs ground truth
      - on_train_end: prints a final summary of the best checkpoint achieved
    """

    def __init__(self, tokenizer: WhisperTokenizer, total_steps: int):
        self.tokenizer   = tokenizer
        self.total_steps = total_steps
        self.best_wer    = float("inf")
        self.start_time  = None

    # ── Called at the very start of training ──────────────────────────────────
    def on_train_begin(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        import time
        self.start_time = time.time()
        print("\n" + "=" * 65)
        print("  WHISPER LARGE-V3  →  URDU (ur_pk)  |  LoRA Fine-Tuning")
        print("=" * 65)
        print(f"  Model        : {config.MODEL_ID}")
        print(f"  Language     : {config.LANGUAGE}  (task = {config.TASK})")
        print(f"  Dataset      : {config.DATASET_ID}  [{config.DATASET_LANGUAGE}]")
        print(f"  Device       : {config.DEVICE}")
        print(f"  LoRA rank    : r={config.LORA_R}  alpha={config.LORA_ALPHA}")
        print(f"  Total steps  : ~{self.total_steps}")
        print(f"  Epochs       : {config.NUM_TRAIN_EPOCHS}")
        print(f"  Eff. batch   : {config.PER_DEVICE_TRAIN_BATCH} × {config.GRADIENT_ACCUMULATION} = {config.PER_DEVICE_TRAIN_BATCH * config.GRADIENT_ACCUMULATION}")
        print("=" * 65 + "\n")

    # ── Called every logging_steps ─────────────────────────────────────────────
    def on_log(self, args, state: TrainerState, control: TrainerControl, logs=None, **kwargs):
        if logs is None or state.global_step == 0:
            return

        step    = state.global_step
        pct     = 100.0 * step / max(self.total_steps, 1)
        loss    = logs.get("loss",    logs.get("train_loss", None))
        lr      = logs.get("learning_rate", None)
        ep      = logs.get("epoch", None)

        # Only print training logs (not evaluation logs — those are handled by on_evaluate)
        if loss is None:
            return

        bar_len  = 30
        filled   = int(bar_len * pct / 100)
        bar      = "█" * filled + "░" * (bar_len - filled)

        ep_str   = f"  epoch {ep:.2f}" if ep is not None else ""
        lr_str   = f"  lr={lr:.2e}" if lr is not None else ""
        print(f"  [{bar}] {pct:5.1f}%  step {step:>4}/{self.total_steps}"
              f"  loss={loss:.4f}{lr_str}{ep_str}")

    # ── Called after each evaluation run ──────────────────────────────────────
    def on_evaluate(self, args, state: TrainerState, control: TrainerControl,
                    metrics=None, **kwargs):
        if metrics is None:
            return

        wer  = metrics.get("eval_wer",  None)
        cer  = metrics.get("eval_cer",  None)
        loss = metrics.get("eval_loss", None)
        step = state.global_step

        print("\n" + "-" * 65)
        print(f"  EVALUATION  at step {step}")
        if loss is not None:
            print(f"  Eval loss  : {loss:.4f}")
        if wer is not None:
            improved = ""
            if wer < self.best_wer:
                improved = f"  ← NEW BEST  (was {self.best_wer:.4f})"
                self.best_wer = wer
            print(f"  WER        : {wer:.4f}{improved}")
        if cer is not None:
            print(f"  CER        : {cer:.4f}")
        print(f"  (0.0 = perfect transcript, 1.0 = completely wrong)")
        print(f"  Run 'python plot_metrics.py' anytime to see graphs.")
        print("-" * 65 + "\n")

    # ── Called at the very end of training ────────────────────────────────────
    def on_train_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        import time
        elapsed = time.time() - self.start_time
        mins, secs = divmod(int(elapsed), 60)
        hours, mins = divmod(mins, 60)

        print("\n" + "=" * 65)
        print("  TRAINING COMPLETE")
        print("=" * 65)
        print(f"  Total time   : {hours}h {mins}m {secs}s")
        print(f"  Best WER     : {self.best_wer:.4f}")
        print(f"  Adapter saved to: {config.OUTPUT_DIR}/final_lora_adapter")
        print("\n  To transcribe an audio file:")
        print("    python inference.py --mode infer --audio your_file.wav")
        print("  To check WER on validation set:")
        print("    python inference.py --mode eval")
        print("=" * 65 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Main Training Function
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print(f"Device: {config.DEVICE}")  # will print 'mps' on your M5 MacBook Air

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1 — Load the Feature Extractor and Tokenizer
    # ──────────────────────────────────────────────────────────────────────────

    # The WhisperFeatureExtractor converts a raw audio waveform (a 1-D array of
    # float samples at 16 kHz) into a log-mel spectrogram of shape (80, 3000).
    # Think of it as the "ears" — it turns sound waves into an image-like grid
    # that the neural network can process.
    feature_extractor = WhisperFeatureExtractor.from_pretrained(config.MODEL_ID)

    # The WhisperTokenizer converts text strings into sequences of integer token
    # IDs from Whisper's vocabulary, and vice versa.
    # We pass language="Urdu" and task="transcribe" so every sequence automatically
    # gets the correct language and task tokens prepended — Whisper uses these
    # special tokens to decide which language to output and whether to translate.
    tokenizer = WhisperTokenizer.from_pretrained(
        config.MODEL_ID, language=config.LANGUAGE, task=config.TASK
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2 — Load the Dataset
    # ──────────────────────────────────────────────────────────────────────────

    processed_path = Path("./processed_dataset")

    if processed_path.exists():
        # If data_prep.py was already run, load the cached version from disk.
        # This skips re-downloading and re-processing (saves ~10–20 minutes).
        print("Loading pre-processed dataset from disk…")
        ds = load_from_disk(str(processed_path))
    else:
        # First-time run: download Common Voice Urdu (~2 GB), resample audio to
        # 16 kHz, extract mel features, and tokenize the transcripts.
        print("Processing dataset from scratch…")
        ds = load_common_voice()

        # build_prepare_fn returns a function that converts a single dataset row
        # (raw audio waveform + text sentence) into model-ready tensors.
        prepare = build_prepare_fn(feature_extractor, tokenizer)

        # Apply the prepare function to every example in the dataset.
        # remove_columns drops the original "audio" and "sentence" columns since
        # they've been converted to "input_features" and "labels".
        # num_proc=1 avoids macOS multiprocessing issues with MPS.
        ds = ds.map(prepare, remove_columns=["audio", config.TEXT_COLUMN], num_proc=1)

        # Save to disk so future runs skip this expensive step.
        ds.save_to_disk(str(processed_path))

    # Tell the dataset to return PyTorch tensors instead of plain Python lists
    # when the DataLoader fetches individual samples.
    ds.set_format("torch")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 3 — Load the Pretrained Whisper Model
    # ──────────────────────────────────────────────────────────────────────────

    print(f"Loading {config.MODEL_ID}…")

    # This loads ~3 GB of cached weights (Whisper large-v3, 1.5 billion parameters).
    # dtype=torch.float32 — float16 is unstable on Apple MPS.
    # attn_implementation="eager" — disables SDPA (scaled dot product attention).
    #   SDPA is normally faster but on MPS it allocates a large intermediate attention
    #   matrix (batch × heads × seq_len × seq_len) that overflows the 20 GB MPS limit.
    #   Eager attention computes the same result without materialising that full matrix.
    model = WhisperForConditionalGeneration.from_pretrained(
        config.MODEL_ID,
        dtype=torch.float32,
        attn_implementation="eager",
    )

    # Tell the model to always output Urdu text (not auto-detect language).
    model.generation_config.language = config.LANGUAGE.lower()

    # "transcribe" keeps the original language; "translate" would output English.
    model.generation_config.task = config.TASK

    # forced_decoder_ids is an older way to force language/task tokens.
    # Setting it to None prevents it from conflicting with generation_config above.
    model.generation_config.forced_decoder_ids = None

    # Gradient checkpointing (enabled later inside Seq2SeqTrainingArguments) trades
    # speed for memory — it recomputes intermediate activations during backprop
    # instead of storing them. use_cache=False is required for this to work because
    # caching stores the very activations that checkpointing wants to recompute.
    model.config.use_cache = False

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 4 — Wrap the Model with LoRA (Parameter-Efficient Fine-Tuning)
    # ──────────────────────────────────────────────────────────────────────────

    # LoRA (Low-Rank Adaptation) works like this:
    #
    #   Original weight matrix W (frozen, never updated):   shape [d_out, d_in]
    #   LoRA adds two small matrices A and B (trainable):
    #       A: shape [r, d_in]    — r is the "rank", much smaller than d_in
    #       B: shape [d_out, r]
    #
    #   During the forward pass the effective weight becomes:
    #       W_effective = W + (lora_alpha / r) * B @ A
    #
    #   Only A and B are updated during training. Because r << d_in and r << d_out,
    #   the total number of trainable parameters is tiny (~1-3% of the full model).
    #
    #   This means training fits in ~8 GB RAM instead of requiring 40+ GB.

    lora_config = LoraConfig(
        # task_type is intentionally NOT set for Whisper.
        # Setting TaskType.SEQ_2_SEQ_LM makes PEFT wrap the model in
        # PeftModelForSeq2SeqLM, which always injects `input_ids=` into the
        # forward call. Whisper uses `input_features` (not `input_ids`) for its
        # encoder, so that causes a TypeError. With task_type=None PEFT creates
        # a plain PeftModel that passes all arguments through unchanged.

        # r is the rank — the inner dimension of the two small LoRA matrices.
        # Higher r = more expressive (better accuracy) but more parameters to train.
        # r=32 is a good middle ground for a large model like Whisper large-v3.
        r=config.LORA_R,

        # lora_alpha is a scaling factor applied to the LoRA output: scale = alpha / r.
        # Setting alpha = 2 * r (64 here) is a common rule of thumb that keeps the
        # effective learning rate stable as you change r.
        lora_alpha=config.LORA_ALPHA,

        # Dropout applied to the LoRA output during training for regularisation,
        # reducing the risk of overfitting on a small dataset.
        lora_dropout=config.LORA_DROPOUT,

        # Which weight matrices inside the model to apply LoRA to.
        # Whisper's attention layers have q_proj (query) and v_proj (value) matrices.
        # Adapting these two is enough to teach the model a new language pattern
        # without touching every layer.
        target_modules=config.LORA_TARGET_MODULES,

        # "none" means we do not add a trainable bias term to the LoRA layers.
        # This keeps the adapter as small as possible.
        bias="none",
    )

    # Required when using gradient checkpointing with PEFT: ensures the frozen
    # base model parameters still produce gradients that flow into the LoRA layers.
    model.enable_input_require_grads()

    # get_peft_model freezes all original Whisper weights and injects the LoRA
    # adapter matrices (A and B) next to each targeted layer.
    model = get_peft_model(model, lora_config)

    # Prints a summary like: "trainable params: 26,214,400 || all params: 1,569,882,112"
    # You'll see only ~1.7% of parameters are trainable — that's the power of LoRA.
    model.print_trainable_parameters()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 5 — Set Up the Data Collator
    # ──────────────────────────────────────────────────────────────────────────

    # A data collator is called by the DataLoader each time it assembles a batch.
    # Its job is to take a list of individual dataset examples (each with different
    # transcript lengths) and pad them so they all have the same length — which is
    # required to stack them into a single tensor for the GPU/MPS.
    #
    # Audio features are already fixed-size (80 mel bins × 3000 time frames) so they
    # need no padding. Only the label (transcript token) sequences need padding.
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor_feature_extractor=feature_extractor,
        tokenizer=tokenizer,
        # The decoder always starts generating from this special token.
        # It signals "begin of transcript" to the model.
        decoder_start_token_id=model.config.decoder_start_token_id,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6 — Define Training Hyperparameters
    # ──────────────────────────────────────────────────────────────────────────

    training_args = Seq2SeqTrainingArguments(
        # Where to write checkpoints, logs, and the final model.
        output_dir=config.OUTPUT_DIR,

        # Number of full passes over the training data.
        # 3 epochs is a solid starting point for fine-tuning on Common Voice.
        num_train_epochs=config.NUM_TRAIN_EPOCHS,

        # Number of examples processed per forward pass on each device.
        # Kept small (4) because Whisper large-v3 is memory-heavy even with LoRA.
        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH,

        # Gradient accumulation simulates a larger batch without using more memory.
        # With batch=4 and accumulation=4, gradients from 4 mini-batches are summed
        # before each weight update, giving an effective batch size of 16.
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION,

        # AdamW learning rate. 1e-4 is typical for LoRA fine-tuning.
        learning_rate=config.LEARNING_RATE,

        # Number of steps over which the learning rate linearly ramps up from 0.
        # A warmup prevents large, destabilising gradient updates at the very start.
        warmup_steps=config.WARMUP_STEPS,

        # Run evaluation every eval_steps training steps (not just at epoch end).
        # This lets you see WER improving throughout training, not just at the end.
        # Renamed from evaluation_strategy → eval_strategy in transformers 4.45+.
        eval_strategy="steps",
        eval_steps=config.EVAL_STEPS,

        # Save a checkpoint every save_steps training steps.
        save_strategy="steps",
        save_steps=config.SAVE_STEPS,

        # Print loss and learning rate to the console every logging_steps steps.
        logging_steps=config.LOGGING_STEPS,

        # At the end of training, automatically restore the checkpoint that had
        # the lowest WER on the validation set (not necessarily the last checkpoint).
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,  # for WER: lower is better

        # Use model.generate() during evaluation (beam search, language tokens, etc.)
        # instead of a simple greedy argmax. This gives more realistic WER numbers.
        predict_with_generate=True,

        # Maximum number of tokens the model can generate per audio clip.
        # 225 covers almost all Urdu sentences from Common Voice.
        generation_max_length=225,

        # fp16=True would use 16-bit floats to speed up training on NVIDIA GPUs.
        # On Apple MPS we keep it False (float32) for numerical stability.
        fp16=config.USE_FP16,
        bf16=False,  # bfloat16 is not well-supported on MPS either

        # Gradient checkpointing trades speed for memory: instead of storing all
        # intermediate activations during the forward pass, it recomputes them
        # during the backward pass. Cuts peak memory by ~40% at ~20% speed cost.
        gradient_checkpointing=True,

        # Setting workers to 0 means data loading happens in the main process.
        # On macOS, spawning worker processes with MPS tensors causes deadlocks.
        dataloader_num_workers=0,

        # Write TensorBoard event files to output_dir/runs/.
        # View them live with: tensorboard --logdir ./whisper-large-v3-urdu-lora
        report_to="tensorboard",

        # Keep only the 3 most recent checkpoints to save disk space.
        save_total_limit=3,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 7 — Build the Trainer
    # ──────────────────────────────────────────────────────────────────────────

    # Seq2SeqTrainer is a specialised version of Hugging Face's Trainer built for
    # encoder-decoder models. It handles:
    #   - the training loop (forward pass, loss, backward pass, optimizer step)
    #   - evaluation using generate() instead of teacher-forcing
    #   - checkpointing, logging, and early stopping
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],

        # processing_class replaced the deprecated `tokenizer` arg in transformers 4.45+.
        # We pass the feature_extractor (not the tokenizer) so the Trainer knows how
        # to pad the audio input_features when assembling batches.
        processing_class=feature_extractor,

        data_collator=data_collator,

        # compute_metrics is called after each evaluation with the model's predictions.
        # We use a lambda to pass the tokenizer in (the Trainer only passes pred).
        compute_metrics=lambda pred: compute_metrics(pred, tokenizer),
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8 — Attach the Visual Progress Callback
    # ──────────────────────────────────────────────────────────────────────────

    # Calculate the total number of optimizer steps so the progress bar is accurate.
    # Formula: (train examples / batch size / gradient accumulation) × epochs
    steps_per_epoch = len(ds["train"]) // (
        config.PER_DEVICE_TRAIN_BATCH * config.GRADIENT_ACCUMULATION
    )
    total_steps = steps_per_epoch * config.NUM_TRAIN_EPOCHS

    # Add our custom callback — it prints live loss, WER, and sample predictions.
    trainer.add_callback(
        UrduTrainingVisualizer(tokenizer=tokenizer, total_steps=total_steps)
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 9 — Train!
    # ──────────────────────────────────────────────────────────────────────────

    # This starts the full training loop. Depending on dataset size and hardware
    # this will take several hours on an M5 MacBook Air.
    # Progress is printed every logging_steps and checkpoints saved every save_steps.
    # You will see live output like:
    #
    #   [████████░░░░░░░░░░░░░░░░░░░░░░]  27.3%  step   36/132  loss=2.1847  lr=9.50e-05
    #   ------------------------------------------------------------------
    #   EVALUATION at step 100
    #   Eval loss  : 1.8432
    #   WER        : 0.6120  ← NEW BEST  (was inf)
    #   ------------------------------------------------------------------
    print("Starting training…")
    trainer.train()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 9 — Save the LoRA Adapter
    # ──────────────────────────────────────────────────────────────────────────

    # We save only the LoRA adapter weights — NOT the full 3 GB Whisper model.
    # The adapter is just the small A and B matrices (~50–100 MB).
    # To run inference later, you load the original Whisper weights + this adapter.
    final_dir = os.path.join(config.OUTPUT_DIR, "final_lora_adapter")
    model.save_pretrained(final_dir)

    # Also save the tokenizer and feature extractor so evaluate.py is self-contained.
    tokenizer.save_pretrained(final_dir)
    feature_extractor.save_pretrained(final_dir)

    print(f"LoRA adapter saved to {final_dir}")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Only run main() when this script is executed directly (python train.py),
    # not when it is imported as a module by another script.
    main()
