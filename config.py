import torch

# ── Model ──────────────────────────────────────────────────────────────────────
MODEL_ID = "openai/whisper-large-v3"
LANGUAGE  = "Urdu"
TASK      = "transcribe"

# ── Dataset ────────────────────────────────────────────────────────────────────
# Mozilla Common Voice moved off Hugging Face in Oct 2025.
# Google FLEURS is the best freely available replacement — no login required.
DATASET_ID       = "google/fleurs"
DATASET_LANGUAGE = "ur_pk"          # FLEURS language code for Urdu (Pakistan)
TEXT_COLUMN      = "transcription"  # FLEURS uses 'transcription', not 'sentence'
MAX_TRAIN_SAMPLES = None            # set an int (e.g. 500) to cap for quick runs
MAX_EVAL_SAMPLES  = None            # FLEURS validation set is only ~298 examples

# ── LoRA ───────────────────────────────────────────────────────────────────────
LORA_R           = 32
LORA_ALPHA       = 64
LORA_DROPOUT     = 0.05
# Whisper attention projection layers in both encoder and decoder
LORA_TARGET_MODULES = ["q_proj", "v_proj"]

# ── Training ───────────────────────────────────────────────────────────────────
OUTPUT_DIR            = "./whisper-large-v3-urdu-lora"
NUM_TRAIN_EPOCHS      = 3
# Batch=1 to stay within MPS memory on MacBook Air M5 (20 GB limit).
# Gradient accumulation of 16 keeps the effective batch size at 16.
PER_DEVICE_TRAIN_BATCH= 1
PER_DEVICE_EVAL_BATCH = 1
GRADIENT_ACCUMULATION = 16    # effective batch = 1 * 16 = 16
LEARNING_RATE         = 1e-4
# FLEURS Urdu has 2109 train examples.
# With batch=1 and gradient_accumulation=16, one epoch ≈ 132 optimizer steps.
# Total for 3 epochs ≈ 396 steps — so eval/save must be well below that.
WARMUP_STEPS          = 50    # ramp up over first ~40% of epoch 1
SAVE_STEPS            = 100   # save a checkpoint roughly every epoch
EVAL_STEPS            = 100   # evaluate on validation set roughly every epoch
LOGGING_STEPS         = 10    # print loss to console every 10 steps
MAX_AUDIO_DURATION_S  = 30.0  # Whisper max input length in seconds

# ── Device ─────────────────────────────────────────────────────────────────────
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

DEVICE = get_device()
# MPS doesn't support float16 well; use float32 on Apple Silicon
USE_FP16 = DEVICE == "cuda"
