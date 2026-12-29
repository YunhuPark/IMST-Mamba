"""Training logs current and peak RSS each epoch so a runner shutdown can be told apart from memory pressure."""
import logging

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_baseline import LSTMBaseline
from src.training.trainer import _rss_report, train
from src.utils.challenge_utils import N_FEATURES

CFG = {"training": {"max_epochs": 1, "early_stopping_patience": 10, "warmup_steps": 3, "grad_clip_norm": 1.0,
                    "optimizer": {"lr": 1e-3}, "scheduler": {"eta_min": 1e-6}, "loss": {"gamma": 2.0, "alpha": 0.9}}}


def loaders():
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(8, 5, N_FEATURES), (torch.rand(8, 5) > 0.7).float())

    def collate(rows):
        x, y = (torch.stack(c) for c in zip(*rows))
        mask = torch.ones(y.shape, dtype=torch.bool)
        return {"x": x, "m": torch.ones_like(x), "delta_t": torch.ones_like(y), "s": torch.zeros_like(x), "y": y, "attention_mask": mask}

    loader = DataLoader(data, 8, collate_fn=collate)
    return loader, loader


def test_rss_report_reports_current_and_peak_in_mb():
    report = _rss_report()
    assert report.startswith("rss=") and "peak_rss=" in report and report.endswith("MB")
    peak = float(report.split("peak_rss=")[1].rstrip("MB"))
    assert peak > 0


def test_train_logs_rss_when_training_starts_and_at_each_epoch(tmp_path, caplog):
    torch.manual_seed(1)
    model = LSTMBaseline(hidden_size=8, n_layers=1, dropout=0.1)
    with caplog.at_level(logging.INFO, logger="src.training.trainer"):
        train(model, *loaders(), CFG, "lstm", tmp_path, torch.device("cpu"))
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("Memory before training: rss=") and "peak_rss=" in line for line in lines)
    epoch_lines = [line for line in lines if line.startswith("Epoch ")]
    assert len(epoch_lines) == 1 and "memory: rss=" in epoch_lines[0] and "peak_rss=" in epoch_lines[0]
