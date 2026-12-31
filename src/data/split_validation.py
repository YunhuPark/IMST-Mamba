"""Validate a saved split manifest before data is read or overwritten."""
from pathlib import Path


SPLIT_NAMES = ("train", "val", "test")


def validate_splits(splits: dict) -> None:
    """Require nonempty, disjoint lists of unique positive integer stay IDs."""
    if not isinstance(splits, dict) or set(splits) != set(SPLIT_NAMES):
        raise ValueError("Splits must contain exactly train, val and test.")
    seen = set()
    for name in SPLIT_NAMES:
        ids = splits[name]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Split {name} must be a nonempty list of stay IDs.")
        if any(type(sid) is not int or sid <= 0 for sid in ids):
            raise ValueError(f"Split {name} must contain positive integer stay IDs.")
        if len(set(ids)) != len(ids):
            raise ValueError(f"Split {name} contains duplicate stay IDs.")
        if seen.intersection(ids):
            raise ValueError(f"Split {name} overlaps another split.")
        seen.update(ids)


def require_stay_files(directory: Path, stay_ids: list[int]) -> None:
    """Do not silently reduce a requested cohort when a tensor is missing."""
    directory = Path(directory)
    missing = [sid for sid in stay_ids if not (directory / f"stay_{sid}.pt").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} stay tensor file(s) in {directory}.")
