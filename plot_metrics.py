"""
Plot training metrics from the saved Hugging Face trainer_state.json.

The Trainer automatically saves a log of every metric (loss, WER, CER, learning
rate) to:   ./whisper-large-v3-urdu-lora/trainer_state.json

This script reads that file and generates a clear 4-panel figure:
    Top-left    : Training loss over steps
    Top-right   : Validation (eval) loss over steps
    Bottom-left : WER  (Word Error Rate)  — lower is better
    Bottom-right: CER  (Character Error Rate) — lower is better

Usage:
    # Run anytime during or after training:
    python plot_metrics.py

    # Save to a specific file instead of showing the window:
    python plot_metrics.py --output results.png
"""

import json
import argparse
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")          # use non-interactive backend (safe for all macOS setups)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import config


# ── Load trainer state ────────────────────────────────────────────────────────

def load_log_history(output_dir: str) -> list:
    """
    Read the trainer_state.json that Hugging Face Trainer writes automatically.
    Checks two locations:
      1. output_dir/trainer_state.json  — written after each checkpoint
      2. output_dir/checkpoint-N/trainer_state.json  — inside the latest checkpoint
    """
    base = Path(output_dir)

    # Location 1: top-level (written after at least one checkpoint is saved)
    top_level = base / "trainer_state.json"
    if top_level.exists():
        with open(top_level) as f:
            return json.load(f).get("log_history", [])

    # Location 2: inside the most recent checkpoint subdirectory
    checkpoints = sorted(base.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if checkpoints:
        ckpt_state = checkpoints[-1] / "trainer_state.json"
        if ckpt_state.exists():
            with open(ckpt_state) as f:
                return json.load(f).get("log_history", [])

    # Nothing found yet — training hasn't saved a checkpoint (happens before step 100)
    print(
        f"\n[INFO] No trainer_state.json found yet in '{output_dir}'.\n"
        "The Trainer saves it after the first checkpoint at step 100.\n"
        "Training is still running — re-run plot_metrics.py after step 100.\n"
    )
    return []


def split_logs(log_history: list) -> tuple:
    """
    Separate the mixed log history into:
        train_logs : entries that have 'loss' (recorded every logging_steps)
        eval_logs  : entries that have 'eval_loss' (recorded every eval_steps)
    """
    train_logs = [e for e in log_history if "loss"      in e and "eval_loss" not in e]
    eval_logs  = [e for e in log_history if "eval_loss" in e]
    return train_logs, eval_logs


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot(output_dir: str, save_path: Optional[str] = None):
    log_history          = load_log_history(output_dir)
    train_logs, eval_logs = split_logs(log_history)

    if not train_logs and not eval_logs:
        print("No log entries found yet — training may not have started.")
        return

    # Extract series from train logs
    train_steps = [e["step"]          for e in train_logs]
    train_loss  = [e["loss"]          for e in train_logs]
    train_lr    = [e.get("learning_rate", None) for e in train_logs]

    # Extract series from eval logs
    eval_steps  = [e["step"]               for e in eval_logs]
    eval_loss   = [e.get("eval_loss", None) for e in eval_logs]
    eval_wer    = [e.get("eval_wer",  None) for e in eval_logs]
    eval_cer    = [e.get("eval_cer",  None) for e in eval_logs]

    # ── Figure layout ─────────────────────────────────────────────────────────

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        "Whisper large-v3  →  Urdu (ur_pk)  |  LoRA Fine-Tuning",
        fontsize=14, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(hspace=0.38, wspace=0.28)

    BLUE   = "#2563EB"
    ORANGE = "#EA580C"
    GREEN  = "#16A34A"
    PURPLE = "#7C3AED"

    # ── Panel 1: Training Loss ────────────────────────────────────────────────
    ax = axes[0, 0]
    if train_steps:
        ax.plot(train_steps, train_loss, color=BLUE, linewidth=1.5, label="Train loss")
        ax.set_title("Training Loss", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.3)
        # Annotate final value
        ax.annotate(
            f"Final: {train_loss[-1]:.4f}",
            xy=(train_steps[-1], train_loss[-1]),
            xytext=(-60, 12), textcoords="offset points",
            fontsize=8, color=BLUE,
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1),
        )
    else:
        ax.text(0.5, 0.5, "No training data yet", ha="center", va="center",
                transform=ax.transAxes, color="gray")

    # ── Panel 2: Validation Loss ──────────────────────────────────────────────
    ax = axes[0, 1]
    eval_loss_vals = [v for v in eval_loss if v is not None]
    eval_loss_steps = [s for s, v in zip(eval_steps, eval_loss) if v is not None]
    if eval_loss_vals:
        ax.plot(eval_loss_steps, eval_loss_vals, color=ORANGE, linewidth=2,
                marker="o", markersize=5, label="Eval loss")
        best_idx = eval_loss_vals.index(min(eval_loss_vals))
        ax.axvline(eval_loss_steps[best_idx], color=ORANGE, linestyle="--",
                   alpha=0.5, label=f"Best: {min(eval_loss_vals):.4f}")
        ax.set_title("Validation Loss", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.3)
    else:
        ax.text(0.5, 0.5, "No eval data yet\n(runs every 100 steps)",
                ha="center", va="center", transform=ax.transAxes, color="gray")

    # ── Panel 3: WER ──────────────────────────────────────────────────────────
    ax = axes[1, 0]
    wer_vals  = [v for v in eval_wer if v is not None]
    wer_steps = [s for s, v in zip(eval_steps, eval_wer) if v is not None]
    if wer_vals:
        ax.plot(wer_steps, wer_vals, color=GREEN, linewidth=2,
                marker="o", markersize=5, label="WER")
        best_wer = min(wer_vals)
        best_idx = wer_vals.index(best_wer)
        ax.axvline(wer_steps[best_idx], color=GREEN, linestyle="--",
                   alpha=0.5, label=f"Best WER: {best_wer:.4f}")
        ax.set_title("WER — Word Error Rate  (↓ lower is better)", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("WER")
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.3)
        # Shade the region below best WER as a "goal zone"
        ax.axhspan(0, best_wer, alpha=0.06, color=GREEN)
    else:
        ax.text(0.5, 0.5, "No WER data yet\n(runs every 100 steps)",
                ha="center", va="center", transform=ax.transAxes, color="gray")

    # ── Panel 4: CER ──────────────────────────────────────────────────────────
    ax = axes[1, 1]
    cer_vals  = [v for v in eval_cer if v is not None]
    cer_steps = [s for s, v in zip(eval_steps, eval_cer) if v is not None]
    if cer_vals:
        ax.plot(cer_steps, cer_vals, color=PURPLE, linewidth=2,
                marker="o", markersize=5, label="CER")
        best_cer = min(cer_vals)
        best_idx = cer_vals.index(best_cer)
        ax.axvline(cer_steps[best_idx], color=PURPLE, linestyle="--",
                   alpha=0.5, label=f"Best CER: {best_cer:.4f}")
        ax.set_title("CER — Character Error Rate  (↓ lower is better)", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylabel("CER")
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1.0))
        ax.legend(framealpha=0.8)
        ax.grid(True, alpha=0.3)
        ax.axhspan(0, best_cer, alpha=0.06, color=PURPLE)
    else:
        ax.text(0.5, 0.5, "No CER data yet\n(runs every 100 steps)",
                ha="center", va="center", transform=ax.transAxes, color="gray")

    # ── Learning rate annotation (small) ──────────────────────────────────────
    lr_vals = [v for v in train_lr if v is not None]
    if lr_vals:
        fig.text(
            0.5, 0.01,
            f"Peak LR: {max(lr_vals):.2e}  |  Final LR: {lr_vals[-1]:.2e}"
            f"  |  Total steps logged: {len(train_steps)}",
            ha="center", fontsize=8, color="gray"
        )

    # ── Save or show ──────────────────────────────────────────────────────────
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {save_path}")
    else:
        default = Path(output_dir) / "training_metrics.png"
        fig.savefig(default, dpi=150, bbox_inches="tight")
        print(f"Plot saved to: {default}")

    plt.close(fig)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", default=config.OUTPUT_DIR,
        help="Directory where trainer_state.json lives (default: from config.py)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Where to save the PNG (default: <output_dir>/training_metrics.png)"
    )
    args = parser.parse_args()

    plot(args.output_dir, args.output)
