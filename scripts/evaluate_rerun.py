"""
Evaluate a re-run: every model on the same held-out patients, with patient-level bootstrap intervals.

Hours of one patient are not independent, so patients (not hours) are resampled. Differences are paired: each resample scores every model
on the same patients.

Usage: python scripts/evaluate_rerun.py --out results/rerun
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.analyze_subgroups import run_inference_per_patient
from scripts.run_pipeline import CONFIG_REGISTRY, MODEL_REGISTRY
from src.data.dataset import build_dataloaders
from src.evaluation.metrics import sensitivity_at_specificity
from src.utils.config_loader import load_config

REFERENCE = "imst_mamba"


def predict(name, seed_dirs, loader, device):
    """seed -> {stay_id: per-patient record}, plus how each training run ended."""
    runs, training = {}, {}
    for folder in seed_dirs:
        seed = int(folder.name.split("_")[1])
        path = folder / "checkpoints" / f"{name}_s{seed}_best.pt"
        if not path.exists():
            continue
        cfg_path = CONFIG_REGISTRY[name]
        cfg = load_config("configs/base.yaml", cfg_path) if cfg_path else load_config("configs/base.yaml")
        model = importlib.import_module(MODEL_REGISTRY[name][0]).build_model(cfg).to(device)
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        runs[seed] = run_inference_per_patient(model, loader, device)
        history = json.loads((folder / f"{name}_history.json").read_text())
        training[seed] = {"best_epoch": ckpt["epoch"], "epochs": len(history["val_auprc"]),
                          "best_val_auprc": float(ckpt["val_auprc"]), "stopped_by": history.get("stopped_by")}
    return runs, training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    cfg = load_config("configs/base.yaml")
    processed = Path(cfg["data"]["processed_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, loader = build_dataloaders(processed, cfg, horizon="6h")
    seed_dirs = sorted(Path(cfg["logging"]["save_dir"]).glob("seed_*"))

    scores, seeds, training = {}, {}, {}
    ids = labels = patient = None
    for name in MODEL_REGISTRY:
        runs, training[name] = predict(name, seed_dirs, loader, device)
        if not runs:
            del training[name]
            continue
        if ids is None:
            first = next(iter(runs.values()))
            ids = sorted(first)
            labels = np.concatenate([first[i]["labels"] for i in ids])
            patient = np.repeat(np.arange(len(ids)), [first[i]["seq_len"] for i in ids])
            length = np.array([first[i]["seq_len"] for i in ids])
            missing = np.array([1 - first[i]["m"].mean() for i in ids])
            keep = ~np.isnan(labels)  # hours at or after onset are not prediction targets
            labels, patient = labels[keep], patient[keep]
        per_seed = {s: np.concatenate([r[i]["probs"] for i in ids])[keep] for s, r in runs.items()}
        seeds[name] = {s: {"auroc": roc_auc_score(labels, p), "auprc": average_precision_score(labels, p)} for s, p in per_seed.items()}
        scores[name] = np.mean(list(per_seed.values()), axis=0)

    groups = {
        "overall": np.ones(len(ids), bool),
        "short_stay": length <= np.percentile(length, 33),
        "long_stay": length > np.percentile(length, 66),
        "high_missingness": missing > np.percentile(missing, 66),
    }
    rng = np.random.default_rng(cfg["evaluation"]["bootstrap_seed"])
    results = {}
    for group, members in groups.items():
        rows = members[patient]
        y, who = labels[rows], patient[rows]
        in_group = np.flatnonzero(members)
        draws = {n: {"auroc": [], "auprc": []} for n in scores}
        for _ in range(args.bootstrap):
            weight = np.bincount(rng.choice(in_group, len(in_group)), minlength=len(ids))[who]
            for n, p in scores.items():
                draws[n]["auroc"].append(roc_auc_score(y, p[rows], sample_weight=weight))
                draws[n]["auprc"].append(average_precision_score(y, p[rows], sample_weight=weight))
        out = {}
        for n, p in scores.items():
            out[n] = {"auroc": roc_auc_score(y, p[rows]), "auprc": average_precision_score(y, p[rows]),
                      "se_at_sp90": sensitivity_at_specificity(y, p[rows], 0.90)[0]}
            for k in ("auroc", "auprc"):
                out[n][f"{k}_ci"] = np.percentile(draws[n][k], [2.5, 97.5]).tolist()
                if REFERENCE in scores and n != REFERENCE:
                    gap = np.subtract(draws[REFERENCE][k], draws[n][k])
                    out[n][f"{REFERENCE}_minus_this_{k}_ci"] = np.percentile(gap, [2.5, 97.5]).tolist()
        results[group] = {"patients": int(members.sum()), "hours": int(rows.sum()), "positive_hours": int(y.sum()), "models": out}

    splits = processed / "splits.json"
    report = {"splits_sha256": hashlib.sha256(splits.read_bytes()).hexdigest(), "bootstrap": args.bootstrap,
              "bootstrap_unit": "patient", "training": training, "per_seed": seeds, "groups": results}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2, default=float) + "\n")

    lines = ["| Model | AUROC (95% CI) | AUPRC (95% CI) | Se@Sp90 | Per-seed AUROC | Stopped by |", "|---|---|---|---|---|---|"]
    for n, r in sorted(results["overall"]["models"].items(), key=lambda kv: -kv[1]["auroc"]):
        a, b = r["auroc_ci"], r["auprc_ci"]
        lines.append(f"| {n} | {r['auroc']:.4f} ({a[0]:.4f}–{a[1]:.4f}) | {r['auprc']:.4f} ({b[0]:.4f}–{b[1]:.4f}) | {r['se_at_sp90']:.3f} | "
                     + ", ".join(f"{v['auroc']:.4f}" for v in seeds[n].values()) + " | "
                     + ", ".join(sorted({str(v["stopped_by"]) for v in training[n].values()})) + " |")
    (args.out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
