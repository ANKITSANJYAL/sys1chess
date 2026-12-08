"""Fine-tune a Laya checkpoint on the chess dataset with upstream laya's trainer.

Why not the Studio: a Studio dataset fixes its questions for the whole dataset, so per-row legal
moves cannot be expressed (docs/RECON.md §b). Upstream laya-train reads `questions` per row.

This composes laya.train's own building blocks (load_checkpoint, items_from_rows, train_model,
calibration_records, fit_temperature_map, save_checkpoint) and adds only what the Studio's
recipe has and laya's finetune() lacks:
  - validation after every epoch on the game-split val.jsonl; the best epoch is kept;
  - early stopping (patience, as the Studio's default of 2);
  - temperatures refit on validation, per question type and option count;
  - the Studio checkpoint layout (model.safetensors, tokenizer/, encoder/, rl_agent_config.json
    with refit temperatures and a fine_tuned block, questions.json, laya_finetune.json), so the
    Studio's publish path and `systemone push` read the result.
Upstream trains all weights (it has no LoRA); the Studio's "Balanced LoRA" is its MLX path.

    uv run python -m sys1chess.train --data data/v1 --run v1-first
"""
import argparse
import hashlib
import json
import os
import resource
import shutil
import signal
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np

from .config import load_format


class StopTraining(Exception):
    """Raised from the epoch callback to stop early; the best epoch is already saved."""


def soft_cross_entropy(records) -> float:
    """Mean soft cross-entropy (temperature 1) of `calibration_records` output against the targets."""
    total = 0.0
    for _qt, logits, target, k in records:
        z = np.asarray(logits, dtype=np.float64)[:k]
        z = z - z.max()
        logp = z - np.log(np.exp(z).sum())
        total -= float(np.dot(np.asarray(target, dtype=np.float64)[:k], logp))
    return total / max(1, len(records))


class BestEpoch:
    """on_epoch_end callback: validate, save when validation loss improves, stop on patience."""

    def __init__(self, val_loss, save, patience: int = 2, log=print):
        self.val_loss, self.save, self.patience, self.log = val_loss, save, patience, log
        self.best_loss, self.best_epoch, self.bad, self.history = float("inf"), None, 0, []
        self._t = time.time()

    def __call__(self, epoch_index: int, train_loss: float):
        epoch = epoch_index + 1
        vl = float(self.val_loss())
        now = time.time()
        self.history.append({"epoch": epoch, "train_loss": float(train_loss), "val_loss": vl,
                             "seconds": round(now - self._t, 1)})
        self._t = now
        improved = vl < self.best_loss
        self.log(f"epoch {epoch}: train loss {train_loss:.4f}, val loss {vl:.4f}"
                 f"{'  (best, saved)' if improved else ''}")
        if improved:
            self.best_loss, self.best_epoch, self.bad = vl, epoch, 0
            self.save(epoch)
        else:
            self.bad += 1
            if self.bad >= self.patience:
                raise StopTraining(f"no improvement for {self.patience} epochs")


def template_questions(fmt: dict) -> dict:
    """Dataset-level questions.json. The real move options are per row (the legal moves); this
    template records the question shape for the Studio, the manifest and the model card."""
    mv, wn = fmt["move"], fmt["win"]
    return {mv["question_id"]: {"type": "choice", "instructions": mv["instructions"],
                                "criteria": {"e4": "pawn e2-e4", "Nf3": "knight g1-f3",
                                             "O-O": "king e1-g1, castles kingside"}},
            wn["question_id"]: {"type": wn["type"], "instructions": wn["instructions"]}}


def write_studio_model(src: Path, out: Path, temperature, temperature_by_options, questions: dict,
                       summary: dict, method: str, objective: str) -> Path:
    """Copy the best-epoch checkpoint into the Studio's layout, with refit temperatures."""
    src, out = Path(src), Path(out)
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp)
    cfg = json.loads((tmp / "rl_agent_config.json").read_text())
    cfg["temperature"] = list(temperature)
    cfg.pop("temperature_by_options", None)
    if temperature_by_options:
        cfg["temperature_by_options"] = temperature_by_options
    cfg["fine_tuned"] = {k: summary.get(k) for k in ("base_model", "dataset_sha256", "best_epoch", "created")}
    cfg["fine_tuned"].update(method=method, objective=objective, tool="sys1chess.train (laya.train)")
    (tmp / "rl_agent_config.json").write_text(json.dumps(cfg, indent=2))
    (tmp / "questions.json").write_text(json.dumps(questions, indent=2))
    (tmp / "laya_finetune.json").write_text(json.dumps(summary, indent=2))
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return out


def dataset_sha256(data_dir: Path) -> str:
    h = hashlib.sha256()
    for name in ("train.jsonl", "val.jsonl"):
        h.update(name.encode())
        with open(Path(data_dir) / name, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m sys1chess.train")
    ap.add_argument("--data", type=Path, default=Path("data/v1"))
    ap.add_argument("--base", type=Path, default=Path("data/models/laya-typed-decisions"))
    ap.add_argument("--base-id", default="convaiinnovations/laya:typed-decisions@ed6524f5")
    ap.add_argument("--run", default=None, help="run id (default v1-<timestamp>)")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--encoder-lr", type=float, default=2.5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None, help="smoke runs: cap train/val rows")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--no-tf32", dest="tf32", action="store_false",
                    help="keep strict fp32 matmuls on CUDA (default: TF32 on, ~2x faster on A100/H100)")
    return ap.parse_args(argv)


def train_config(args):
    from laya.train import TrainConfig
    return TrainConfig(epochs=args.epochs, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                       encoder_lr=args.encoder_lr, head_lr=args.head_lr, loss="soft-ce",
                       shuffle_options=("choice",), seed=args.seed, gradient_checkpointing=True,
                       log_every=50)


def configure_matmul(dev_type: str, tf32: bool, torch=None) -> bool:
    """On CUDA, let fp32 matmuls use TF32 tensor cores (~2x on A100/H100, ~1e-3 relative error).
    Upstream laya.train trains in fp32 with no autocast. Returns whether TF32 is on."""
    if dev_type != "cuda" or not tf32:
        return False
    if torch is None:
        import torch
    torch.set_float32_matmul_precision("high")
    return True


def peak_device_memory(dev_type: str, sampled_peak: int, torch=None) -> dict:
    """Peak accelerator memory for training.json: CUDA has exact counters; MPS only a sampled
    driver figure (from _PeakMemory)."""
    if torch is None:
        import torch
    gb = lambda b: round(b / 2 ** 30, 2)
    if dev_type == "cuda":
        return {"peak_device_gb": gb(torch.cuda.max_memory_allocated()),
                "peak_device_reserved_gb": gb(torch.cuda.max_memory_reserved()),
                "peak_device_metric": "cuda max_memory_allocated"}
    if dev_type == "mps":
        return {"peak_device_gb": gb(sampled_peak), "peak_device_metric": "mps driver_allocated_memory (sampled)"}
    return {"peak_device_gb": None, "peak_device_metric": dev_type}


class _PeakMemory:
    """Samples MPS driver memory every few seconds (torch has no MPS peak counter)."""

    def __init__(self, period: float = 2.0):
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, args=(period,), daemon=True)

    def _run(self, period):
        import torch
        while not self._stop.is_set():
            if not torch.cuda.is_available() and torch.backends.mps.is_available():
                self.peak = max(self.peak, torch.mps.driver_allocated_memory())
            self._stop.wait(period)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()


def _read_rows(path: Path, limit: int | None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def main(argv=None):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    warnings.filterwarnings("ignore", category=UserWarning)
    args = parse_args(argv)
    import torch
    from laya.calibrate import fit_temperature_map
    from laya.train import (calibration_records, calibration_report, items_from_rows, load_checkpoint,
                            resolve_device, save_checkpoint, train_model)
    from laya.common import uses_parallel_layout

    run_id = args.run or time.strftime("v1-%Y%m%d-%H%M%S")
    run_dir = args.runs / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    best_dir = run_dir / "best_epoch"
    fmt = load_format()
    cfg_train = train_config(args)
    t0 = time.time()
    torch.manual_seed(args.seed)

    dev = resolve_device(args.device)
    tf32 = configure_matmul(dev.type, args.tf32)
    model, tok, cfg = load_checkpoint(str(args.base))
    model.to(dev)
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    parallel = uses_parallel_layout(cfg)
    train_rows = _read_rows(args.data / "train.jsonl", args.max_rows)
    val_rows = _read_rows(args.data / "val.jsonl", args.max_rows and max(16, args.max_rows // 8))
    train_items, train_skipped = items_from_rows(tok, train_rows, max_len, head_max_len)
    val_items, val_skipped = items_from_rows(tok, val_rows, max_len, head_max_len)
    print(f"run {run_id}: {len(train_items)} train items ({len(train_rows)} rows, skipped {train_skipped}), "
          f"{len(val_items)} val items ({len(val_rows)} rows, skipped {val_skipped}), device {dev}", flush=True)

    def val_loss():
        # train_model() calls model.train() once, before its epoch loop. Leaving the model in eval
        # mode after validating would silently turn off dropout AND gradient checkpointing
        # (transformers checkpoints only when self.training) for every later epoch -> MPS OOM.
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                return soft_cross_entropy(calibration_records(model, tok, val_items, dev, max_len,
                                                              head_max_len, parallel=parallel))
        finally:
            model.train(was_training)
            if dev.type == "mps":
                torch.mps.empty_cache()
            elif dev.type == "cuda":
                torch.cuda.empty_cache()

    base_val = val_loss()
    print(f"base model val loss {base_val:.4f}", flush=True)
    run_cfg = dict(cfg, max_len=max_len, head_max_len=head_max_len)
    tracker = BestEpoch(val_loss, lambda epoch: save_checkpoint(model, tok, run_cfg, str(best_dir)),
                        patience=args.patience)
    stopped = None
    with _PeakMemory() as mem:
        try:
            train_model(model, tok, train_items, cfg_train, dev, max_len, head_max_len,
                        on_epoch_end=tracker, parallel=parallel)
        except StopTraining as e:
            stopped = str(e)
            print(f"early stop: {e}", flush=True)
    train_seconds = time.time() - t0

    # Best epoch -> refit temperatures on validation -> Studio layout.
    del model
    model, tok, _ = load_checkpoint(str(best_dir))
    model.to(dev)
    model.eval()
    with torch.no_grad():
        records = calibration_records(model, tok, val_items, dev, max_len, head_max_len, parallel=parallel)
    fitted = fit_temperature_map(records)
    report = calibration_report(records, fitted["temperature"])
    hp = {k: getattr(cfg_train, k) for k in ("epochs", "micro_batch", "grad_accum", "encoder_lr", "head_lr",
                                              "min_lr", "weight_decay", "grad_clip", "loss", "shuffle_options",
                                              "seed", "gradient_checkpointing")}
    hp.update(patience=args.patience, max_len=max_len, head_max_len=head_max_len, method="full fine-tune",
              tf32=tf32)
    summary = {
        "run_id": run_id, "base_model": args.base_id, "base_dir": str(args.base),
        "data": str(args.data), "dataset_sha256": dataset_sha256(args.data),
        "train_rows": len(train_rows), "val_rows": len(val_rows),
        "train_items": len(train_items), "val_items": len(val_items),
        "hyperparameters": hp, "best_epoch": tracker.best_epoch, "best_val_loss": tracker.best_loss,
        "base_val_loss": base_val, "history": tracker.history, "early_stop": stopped,
        "train_seconds": round(train_seconds, 1),
        "wall_seconds": round(time.time() - t0, 1),
        **peak_device_memory(dev.type, mem.peak),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30, 2),
        "temperature": fitted["temperature"], "temperature_by_options": fitted["temperature_by_options"],
        "calibration": report, "device": str(dev),
        "torch": torch.__version__, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    write_studio_model(best_dir, run_dir / "model", fitted["temperature"], fitted["temperature_by_options"],
                       template_questions(fmt), summary, method="full", objective="soft-ce")
    shutil.rmtree(best_dir)
    (run_dir / "training.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps({k: summary[k] for k in ("best_epoch", "best_val_loss", "base_val_loss", "train_seconds",
                                              "peak_device_gb", "peak_rss_gb")}, indent=1))
    print(f"wrote {run_dir}/model and {run_dir}/training.json")


if __name__ == "__main__":
    main()
