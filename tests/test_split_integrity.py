"""Use synthetic tensors only; never download patient data or train models."""
import json

import numpy as np
import pytest
import torch

from src.data import dataset
from src.data.build_timeseries import normalize_and_copy as normalize_mimic
from src.data.load_challenge2019 import normalize_and_copy as normalize_challenge
from src.utils.challenge_utils import N_FEATURES


SPLITS = {"train": [1], "val": [2], "test": [3]}
CFG = {"data": {"observation_window": 48}, "training": {"batch_size": 2}}


def tensor(values, features=N_FEATURES):
    x = torch.tensor(values, dtype=torch.float32)[:, None].repeat(1, features)
    return {"x": x, "m": torch.ones_like(x), "s": torch.zeros_like(x),
            "delta_t": torch.ones(len(values)) * 3600,
            "miss_state": torch.ones_like(x, dtype=torch.long),
            "y_6h": torch.zeros(len(values)), "seq_len": len(values)}


def split_files(root):
    for split, ids in SPLITS.items():
        (root / split).mkdir()
        for sid in ids:
            torch.save(tensor([sid, sid + 1]), root / split / f"stay_{sid}.pt")


def test_dataset_does_not_silently_remove_missing_stays(tmp_path):
    torch.save(tensor([1, 3]), tmp_path / "stay_1.pt")
    with pytest.raises(FileNotFoundError):
        dataset.SepsisDataset(tmp_path, [1, 2])


def test_dataset_rejects_directory_in_place_of_tensor(tmp_path):
    (tmp_path / "stay_1.pt").mkdir()
    with pytest.raises(FileNotFoundError):
        dataset.SepsisDataset(tmp_path, [1])


def test_dataset_preserves_requested_order_and_copies_the_id_list(tmp_path):
    for sid in [1, 2]:
        torch.save(tensor([sid, sid + 1]), tmp_path / f"stay_{sid}.pt")
    ids = [2, 1]
    result = dataset.SepsisDataset(tmp_path, ids)
    ids.reverse()
    assert result.stay_ids == [2, 1]
    assert result[0]["stay_id"] == 2


@pytest.mark.parametrize("manifest", [
    None, [], {}, {"train": [1], "val": [2]},
    {**SPLITS, "other": [4]}, {**SPLITS, "val": []},
    {**SPLITS, "val": "2"}, {**SPLITS, "train": [1, 1]},
    {**SPLITS, "val": [1]}, {**SPLITS, "test": [2]},
    {**SPLITS, "train": [True]}, {**SPLITS, "train": ["1"]},
    {**SPLITS, "train": [1.5]}, {**SPLITS, "train": [0]},
    {**SPLITS, "train": [-1]}, {**SPLITS, "train": [None]},
])
def test_loaders_validate_manifest_before_sampling_or_constructing_datasets(tmp_path, monkeypatch, manifest):
    (tmp_path / "splits.json").write_text(json.dumps(manifest))
    def unexpected(*args, **kwargs):
        pytest.fail("invalid manifest reached dataset construction")
    monkeypatch.setattr(dataset, "SepsisDataset", unexpected)
    with pytest.raises(ValueError):
        dataset.build_dataloaders(tmp_path, CFG, fast_mode=True)


def test_loaders_check_all_split_files_before_fast_sampling(tmp_path):
    (tmp_path / "splits.json").write_text(json.dumps(SPLITS))
    split_files(tmp_path)
    (tmp_path / "test/stay_3.pt").unlink()
    with pytest.raises(FileNotFoundError, match="tensor"):
        dataset.build_dataloaders(tmp_path, CFG, fast_mode=True)


def test_valid_loader_order_and_tensors_are_preserved(tmp_path, monkeypatch):
    (tmp_path / "splits.json").write_text(json.dumps(SPLITS))
    split_files(tmp_path)
    monkeypatch.setattr(dataset.platform, "system", lambda: "Windows")
    loaders = dataset.build_dataloaders(tmp_path, CFG)
    for loader, (split, ids) in zip(loaders, SPLITS.items()):
        assert loader.dataset.stay_ids == ids
        batch = next(iter(loader))
        assert batch["stay_ids"] == ids
        torch.testing.assert_close(batch["x"][0], tensor([ids[0], ids[0] + 1])["x"])


@pytest.mark.parametrize("normalize", [normalize_mimic, normalize_challenge])
@pytest.mark.parametrize("manifest", [
    {**SPLITS, "train": []}, {**SPLITS, "val": [1]},
    {**SPLITS, "train": [1, 1]}, {**SPLITS, "extra": [4]},
])
def test_normalizers_reject_invalid_splits_before_writing(tmp_path, normalize, manifest):
    stats = tmp_path / "stats.json"
    stats.write_text("existing stats")
    with pytest.raises(ValueError):
        normalize(tmp_path, manifest)
    assert stats.read_text() == "existing stats"
    assert not (tmp_path / "train").exists()


@pytest.mark.parametrize("normalize", [normalize_mimic, normalize_challenge])
@pytest.mark.parametrize("missing_split", ["train", "val", "test"])
def test_normalizers_require_every_raw_file_before_writing(tmp_path, normalize, missing_split):
    raw = tmp_path / "raw"
    raw.mkdir()
    for split, ids in SPLITS.items():
        if split != missing_split:
            (raw / f"stay_{ids[0]}.pt").touch()
    stats = tmp_path / "stats.json"
    stats.write_text("existing stats")
    with pytest.raises(FileNotFoundError):
        normalize(tmp_path, SPLITS)
    assert stats.read_text() == "existing stats"
    assert not (tmp_path / "train").exists()


@pytest.mark.parametrize("kind", ["mimic", "challenge"])
def test_valid_normalization_still_uses_only_training_values(tmp_path, kind):
    # The two supported datasets have different feature counts.
    if kind == "mimic":
        from src.utils.mimic_utils import N_FEATURES as features
        normalize = normalize_mimic
    else:
        features, normalize = N_FEATURES, normalize_challenge
    raw = tmp_path / "raw"
    raw.mkdir()
    for sid, values in [(1, [1, 3]), (2, [11, 13]), (3, [21, 23])]:
        torch.save(tensor(values, features), raw / f"stay_{sid}.pt")
    normalize(tmp_path, SPLITS)
    stats = json.loads((tmp_path / "stats.json").read_text())
    np.testing.assert_allclose(stats["mean"], 2)
    np.testing.assert_allclose(stats["std"], 1)
    for split, sid, expected in [("train", 1, [-1, 1]), ("val", 2, [9, 11]), ("test", 3, [19, 21])]:
        data = torch.load(tmp_path / split / f"stay_{sid}.pt", weights_only=True)
        torch.testing.assert_close(data["x"][:, 0], torch.tensor(expected, dtype=torch.float32))
