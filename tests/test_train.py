"""train: upstream laya trainer + per-epoch validation, best epoch, refit temperatures and the
Studio checkpoint layout. (The real training run is exercised by the smoke run, not here.)"""
import json
import math

import numpy as np
import pytest

from sys1chess import train as tr


def test_soft_cross_entropy_from_records():
    records = [(0, np.array([2.0, 0.0]), [1.0, 0.0], 2), (0, np.array([0.0, 0.0, 0.0]), [0.5, 0.5, 0.0], 3)]
    expected = (math.log(1 + math.exp(-2)) + math.log(3)) / 2
    assert tr.soft_cross_entropy(records) == pytest.approx(expected)


def test_best_epoch_keeps_the_lowest_validation_loss_and_stops_on_patience():
    losses = iter([1.0, 0.8, 0.9, 0.95, 0.5])
    saved = []
    best = tr.BestEpoch(val_loss=lambda: next(losses), save=lambda epoch: saved.append(epoch), patience=2)
    best(0, 2.0)
    best(1, 1.5)
    best(2, 1.4)
    with pytest.raises(tr.StopTraining):
        best(3, 1.3)
    assert saved == [1, 2] and best.best_epoch == 2 and best.best_loss == 0.8
    assert [h["val_loss"] for h in best.history] == [1.0, 0.8, 0.9, 0.95]
    assert [h["epoch"] for h in best.history] == [1, 2, 3, 4]


def test_validation_restores_train_mode():
    """Regression: validating inside on_epoch_end left the model in eval mode, which disabled
    gradient checkpointing for epoch 2+ and ran the MPS out of memory."""
    import inspect
    src = inspect.getsource(tr.main)
    body = src[src.index("def val_loss"):src.index("base_val = val_loss()")]
    assert "model.train(was_training)" in body and "finally" in body


def _fake_checkpoint(path):
    (path / "tokenizer").mkdir(parents=True)
    (path / "tokenizer/tokenizer.json").write_text("{}")
    (path / "encoder").mkdir()
    (path / "encoder/config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "rl_agent_config.json").write_text(json.dumps({"max_len": 1024, "temperature": [1, 1, 1]}))


def test_studio_layout(tmp_path, fmt):
    src, out = tmp_path / "best", tmp_path / "run/model"
    _fake_checkpoint(src)
    summary = {"base_model": "convaiinnovations/laya:typed-decisions", "dataset_sha256": "abc",
               "best_epoch": 2, "created": "now"}
    tr.write_studio_model(src, out, temperature=[0.9, 1.1, 1.0], temperature_by_options={"choice:11+": 0.8},
                          questions=tr.template_questions(fmt), summary=summary,
                          method="full", objective="soft-ce")
    assert {p.name for p in out.iterdir()} == {"model.safetensors", "tokenizer", "encoder",
                                              "rl_agent_config.json", "questions.json", "laya_finetune.json"}
    cfg = json.loads((out / "rl_agent_config.json").read_text())
    assert cfg["temperature"] == [0.9, 1.1, 1.0] and cfg["temperature_by_options"] == {"choice:11+": 0.8}
    ft = cfg["fine_tuned"]
    assert ft["best_epoch"] == 2 and ft["dataset_sha256"] == "abc" and ft["method"] == "full"
    assert ft["objective"] == "soft-ce" and ft["tool"].startswith("sys1chess.train")
    assert json.loads((out / "laya_finetune.json").read_text())["best_epoch"] == 2
    assert not (tmp_path / "run/model.partial").exists()


def test_template_questions_are_valid_studio_questions(fmt):
    qs = tr.template_questions(fmt)
    assert qs[fmt["move"]["question_id"]]["type"] == "choice"
    assert isinstance(qs[fmt["move"]["question_id"]]["criteria"], dict) and qs["move"]["criteria"]
    assert qs[fmt["win"]["question_id"]]["type"] == "noul"
    assert all(q["instructions"] for q in qs.values())


def test_dataset_hash_covers_train_and_val(tmp_path):
    (tmp_path / "train.jsonl").write_text("a\n")
    (tmp_path / "val.jsonl").write_text("b\n")
    h1 = tr.dataset_sha256(tmp_path)
    (tmp_path / "val.jsonl").write_text("c\n")
    assert tr.dataset_sha256(tmp_path) != h1 and len(h1) == 64


def test_train_config_uses_the_planned_recipe():
    args = tr.parse_args(["--data", "data/v1"])
    cfg = tr.train_config(args)
    assert cfg.loss == "soft-ce" and cfg.shuffle_options == ("choice",)
    assert cfg.gradient_checkpointing is True and cfg.epochs == args.epochs
    assert str(args.base).endswith("laya-typed-decisions")


# --- CUDA (Runpod) -----------------------------------------------------------------------------

class _FakeCudaTorch:
    def __init__(self):
        self.precision = []
        self.cuda = type("C", (), {"max_memory_allocated": staticmethod(lambda *a: 3 * 2 ** 30),
                                   "max_memory_reserved": staticmethod(lambda *a: 4 * 2 ** 30)})

    def set_float32_matmul_precision(self, p):
        self.precision.append(p)


def test_peak_device_memory_per_backend():
    t = _FakeCudaTorch()
    assert tr.peak_device_memory("cuda", sampled_peak=0, torch=t) == {
        "peak_device_gb": 3.0, "peak_device_reserved_gb": 4.0, "peak_device_metric": "cuda max_memory_allocated"}
    assert tr.peak_device_memory("mps", sampled_peak=5 * 2 ** 30, torch=t) == {
        "peak_device_gb": 5.0, "peak_device_metric": "mps driver_allocated_memory (sampled)"}
    assert tr.peak_device_memory("cpu", sampled_peak=0, torch=t) == {"peak_device_gb": None,
                                                                       "peak_device_metric": "cpu"}


def test_tf32_on_cuda_only_and_optional():
    t = _FakeCudaTorch()
    assert tr.configure_matmul("cuda", tf32=True, torch=t) is True and t.precision == ["high"]
    t = _FakeCudaTorch()
    assert tr.configure_matmul("cuda", tf32=False, torch=t) is False and t.precision == []
    assert tr.configure_matmul("mps", tf32=True, torch=t) is False and t.precision == []
    assert tr.parse_args([]).tf32 is True and tr.parse_args(["--no-tf32"]).tf32 is False


def test_summary_reports_device_memory_and_tf32():
    import inspect
    src = inspect.getsource(tr.main)
    assert "peak_device_memory(" in src and "configure_matmul(" in src and "tf32" in src
    assert "peak_mps_driver_gb" not in src
