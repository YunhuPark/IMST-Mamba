"""A run cut off by a time limit and resumed must end where an uninterrupted run ends."""
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.lstm_baseline import LSTMBaseline
from src.training.trainer import train
from src.utils.challenge_utils import N_FEATURES

CFG = {"training": {"max_epochs": 4, "early_stopping_patience": 10, "warmup_steps": 3, "grad_clip_norm": 1.0,
                    "optimizer": {"lr": 1e-3}, "scheduler": {"eta_min": 1e-6}, "loss": {"gamma": 2.0, "alpha": 0.9}}}


def loaders():
    torch.manual_seed(0)
    data = TensorDataset(torch.randn(24, 5, N_FEATURES), (torch.rand(24, 5) > 0.7).float())

    def collate(rows):
        x, y = (torch.stack(c) for c in zip(*rows))
        mask = torch.ones(y.shape, dtype=torch.bool)
        return {"x": x, "m": torch.ones_like(x), "delta_t": torch.ones_like(y), "s": torch.zeros_like(x), "y": y, "attention_mask": mask}

    return DataLoader(data, 8, shuffle=True, collate_fn=collate), DataLoader(data, 8, collate_fn=collate)


def run(folder, limits):
    torch.manual_seed(1)
    model = LSTMBaseline(hidden_size=8, n_layers=1, dropout=0.1)
    for limit in limits:
        history = train(model, *loaders_fixed, CFG, "lstm", folder, torch.device("cpu"), time_limit_min=limit)
        model = LSTMBaseline(hidden_size=8, n_layers=1, dropout=0.1)  # a resumed run starts from a new process
    return history


loaders_fixed = loaders()


def test_resumed_run_matches_uninterrupted(tmp_path):
    whole = run(tmp_path / "a", [None])
    parts = run(tmp_path / "b", [1e-9, 1e-9, None])
    assert parts == whole
    assert whole["stopped_by"] == "max_epochs" and len(whole["train_loss"]) == 4
