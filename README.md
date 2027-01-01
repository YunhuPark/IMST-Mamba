# IMST-Mamba: Informative Missingness State-Space Model for Early Sepsis Prediction

> **Personal research project.**

IMST-Mamba investigates a three-state missingness taxonomy (*never observed*, *recently observed*, *stale*) within a selective state-space backbone for early sepsis prediction in ICU research.

> **Baseline comparisons withdrawn pending causal re-evaluation (2026-11-17).**
> The earlier Transformer and RETAIN implementations could use future observations.
> Their code now enforces observed-prefix inference, but existing checkpoints,
> result files and figures were produced before that correction. The historical
> numbers below must not be used to rank models, claim subgroup superiority or
> support clinical deployment. Retrain and re-evaluate the corrected baselines on
> the same patient split before making any renewed comparison.
>
> **The `GRU-D` row is a variant, not the published GRU-D (found 2026-12-27).**
> `src/models/grud.py` does not decay the hidden state and treats a never-observed
> feature as a 10,000-hour gap. `src/models/grud_paper.py` follows Che et al. (2018)
> and its recurrence is checked against PyPOTS in `tests/test_grud_paper.py`. It has
> not been trained yet; include `--model grud_paper` in the re-run.
>
> **The IMST-Mamba and `GRU-D` rows also came from an imputation bug (found 2026-12-28).**
> Inputs are z-scored, but missing values were filled with the raw-unit means (heart rate about 85 instead of 0).
> IMST-Mamba additionally received each measurement one hour late and lost it an hour after that. Both are fixed
> and covered by `tests/test_imputation.py`. The ablation below was measured with the same bug.
> `.github/workflows/retrain.yml` re-runs the comparison from the public data.


## Historical outputs — comparisons not currently valid

| Model | Overall AUROC | Long-stay AUROC | Se@Sp90 | Mean EWT |
|-------|:---:|:---:|:---:|:---:|
| LSTM | 0.7800 | 0.8419 | 0.469 | 48.0h |
| GRU-D | 0.7770 | 0.8468 | 0.462 | 46.1h |
| Transformer | **0.8517** | 0.8122 | **0.552** | 56.7h |
| **IMST-Mamba** | 0.7791 | **0.8514** | 0.484 | 44.7h |

The following subgroup outputs are retained for provenance only; the old baseline
rankings are invalid until a causal re-run is recorded:

| Subgroup | IMST-Mamba | Transformer | GRU-D | LSTM |
|---------|:---:|:---:|:---:|:---:|
| Overall | 0.7791 | **0.8517** | 0.7770 | 0.7800 |
| Low missingness | 0.7738 | **0.8253** | 0.7789 | 0.7645 |
| High missingness | 0.7772 | **0.8427** | 0.7710 | 0.7846 |
| High lab-missingness | 0.7459 | **0.8147** | 0.7714 | 0.7769 |
| Short stays | _under verification_ | _under verification_ | _under verification_ | _under verification_ |
| Long stays | **0.8514** | 0.8122 | 0.8468 | 0.8419 |

No comparative performance claim is made from these historical tables.

> **Short stays is withheld pending re-run.** An earlier results table listed
> identical values for `Short stays` and `First 6h` — 0.6474 / 0.9392 /
> 0.6306 / 0.7093 across all four models. The two are computed over
> different patient sets in
> [`scripts/analyze_subgroups.py`](scripts/analyze_subgroups.py)
> (`seq_len <= 33rd percentile` vs the first K hours of every patient),
> so matching to four decimals is not plausible. `_print_summary_table`
> also omits `short_stay` from the subgroups it prints, and
> `generate_figures_final.py` hard-codes its bars instead of reading
> `subgroup_analysis.json`, so the figure inherits whatever was
> transcribed. The real short-stay number will be filled in once
> `analyze_subgroups.py` is re-run and `subgroup_analysis.json` is
> committed.

**Ablation** — removing the staleness signal ($s=0$) drops AUROC by **−0.121** (vs −0.039 for the binary mask), confirming that time-since-last-observation is the single most predictive component.

## Architecture

```
Input: x (features) + m (mask) + s (staleness) + δt (inter-event gap)
         │
         ▼
┌─────────────────────────────┐
│  Three-State Missingness    │  state ∈ {never, recent, stale}
│  Encoder + Staleness Emb.  │  log(1 + s_tf) gated by state
└─────────────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  Temporal Decay Imputation  │  γ_f(s) = exp(−max(0,w_f)·s)
└─────────────────────────────┘
         │
         ▼
┌─────────────────────────────┐
│  L=4 IMST-Mamba Blocks      │  Selective SSM, Δt conditioned on time emb.
└─────────────────────────────┘
         │
    ┌────┴────┐
    ▼         ▼
Sepsis    Mortality + SOFA   (multi-task regularization)
logit     (auxiliary heads)
```

## Project Structure

```
Triage/
├── src/
│   ├── models/
│   │   ├── imst_mamba.py          # Main model
│   │   ├── modules/
│   │   │   ├── missingness_encoder.py
│   │   │   ├── selective_ssm.py
│   │   │   ├── temporal_decay.py
│   │   │   └── time_embedding.py
│   │   ├── transformer_baseline.py
│   │   ├── grud.py                # GRU-D variant (no hidden-state decay)
│   │   ├── grud_paper.py          # GRU-D as published, checked against PyPOTS
│   │   ├── lstm_baseline.py
│   │   └── retain.py
│   ├── data/
│   │   ├── load_challenge2019.py  # PhysioNet 2019 loader
│   │   ├── build_timeseries.py
│   │   ├── dataset.py
│   │   └── splits.py
│   ├── training/
│   │   ├── trainer.py             # Mixed precision, warmup, early stopping
│   │   └── losses.py              # Focal loss + multi-task loss
│   └── evaluation/
│       ├── metrics.py             # AUROC/AUPRC with bootstrap CI
│       ├── early_warning_time.py
│       └── calibration.py
├── scripts/
│   ├── run_pipeline.py            # End-to-end training script
│   ├── analyze_clinical_comparison.py   # B1: vs qSOFA/SOFA
│   ├── analyze_mc_dropout.py            # B2: Uncertainty quantification
│   ├── analyze_ewt.py                   # B3: Early Warning Time
│   ├── analyze_imputation_comparison.py # B4: Imputation strategies
│   ├── analyze_ablation.py              # Ablation study
│   ├── analyze_subgroups.py             # Subgroup analysis
│   └── generate_figures.py             # Figures
├── configs/
│   ├── base.yaml
│   ├── model_imst_mamba.yaml
│   ├── model_transformer.yaml
│   └── model_grud.yaml
└── tests/
```

## Data split integrity checks

Before normalization or loader construction, `splits.json` must contain exactly
`train`, `val`, and `test`. Each must be a nonempty list of unique positive integer
stay IDs, with no stay ID shared between splits. Both preprocessing paths check
that every requested raw tensor exists before writing normalization statistics.
The loaders also check the complete manifest and processed files before fast-mode
sampling. Missing tensors now raise `FileNotFoundError` rather than silently
reducing the requested cohort.

These checks protect the saved stay-ID manifest; they do not independently prove
that different stay IDs belong to different subjects. They do not retrain models,
change the historical results, or resolve the pending imputation/retraining work.
The regression tests use synthetic tensors only:

```bash
python -m pytest tests/test_split_integrity.py -q
```

## Setup

### Requirements

```bash
pip install -r requirements.txt
# For Mamba SSM (requires CUDA):
# pip install mamba-ssm causal-conv1d
```

### Data

Download the PhysioNet Computing in Cardiology Challenge 2019 dataset:

```bash
python scripts/download_challenge2019.py   # requires PhysioNet credentials
# or manually: https://physionet.org/content/challenge-2019/1.0.0/
```

Place data in `data/raw/training_setA/` and `data/raw/training_setB/`.

### Training

```bash
# Full pipeline: data preprocessing → train all models → evaluation
python scripts/run_pipeline.py --stage data
python scripts/run_pipeline.py --stage train --model imst_mamba --seeds 42 123 456
python scripts/run_pipeline.py --stage eval
```

Or use the Kaggle notebooks (`notebook_1_data.ipynb` → `notebook_4_analysis.ipynb`).

### Analysis

```bash
python scripts/analyze_clinical_comparison.py   # qSOFA/SOFA comparison
python scripts/analyze_mc_dropout.py            # Uncertainty (MC Dropout)
python scripts/analyze_ewt.py                   # Early Warning Time
python scripts/analyze_imputation_comparison.py # Imputation strategies
python scripts/generate_figures.py              # Figures
```

## License

MIT License. Note: The PhysioNet 2019 dataset is subject to its own
[Data Use Agreement](https://physionet.org/content/challenge-2019/1.0.0/).
