#!/bin/bash
# One-shot setup and training script for Whisper Urdu fine-tuning on Apple Silicon.
set -e

echo "=== 1. Create virtual environment ==="
python3 -m venv venv
source venv/bin/activate

echo "=== 2. Upgrade pip ==="
pip install --upgrade pip

echo "=== 3. Install dependencies ==="
pip install -r requirements.txt

echo "=== 4. Login to Hugging Face (needed for Common Voice) ==="
echo "Run the following command and paste your HF token:"
echo "  huggingface-cli login"
echo ""
echo "Get your token at: https://huggingface.co/settings/tokens"
echo "You also need to accept the Common Voice dataset terms at:"
echo "  https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0"
echo ""
read -p "Press ENTER after you have logged in and accepted the dataset terms…"

echo "=== 5. Pre-process dataset (downloads ~2 GB) ==="
python data_prep.py

echo "=== 6. Start training ==="
python train.py

echo ""
echo "=== Done! ==="
echo "LoRA adapter saved to: ./whisper-large-v3-urdu-lora/final_lora_adapter"
echo ""
echo "To evaluate:  python inference.py --mode eval"
echo "To transcribe: python inference.py --mode infer --audio your_file.wav"
