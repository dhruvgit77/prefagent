# Experiment status

Last updated 2026-12-08. "Done" means the result files exist and the paper and site report them.
Nothing here is claimed beyond what the files show.

| Experiment | Status | Evidence | Script |
|---|---|---|---|
| Panel against human labels (50 HH-RLHF pairs, 3 judges × 2 rounds) | Done | `outputs/label_agreement/agreement.json`, `outputs/paper_analysis/analysis.json` | `07_label_agreement.py`, `09_paper_analysis.py` |
| Agreement calibration (Brier, ECE, level table) | Done, exploratory (n = 44 decisive) | `analysis.json` | `09_paper_analysis.py` |
| Reward-model audit (text features, CV, Holm-corrected interactions, ablation) | Done | `outputs/explain/reward_model.json`, `outputs/paper_analysis/reward_rigor.json` | `06_explain_preferences.py`, `10_reward_model_rigor.py` |
| Label-noise study (linear and random-feature surrogate) | Done, **simulated agreement**; not a language-model result | `outputs/paper_analysis/noise_surrogate_{linear,rff}.json` | `11_noise_surrogate.py` |
| DPO smoke test (Qwen2.5-0.5B, LoRA, 53 pairs, 1 seed) | Pilot only; checks the pipeline, not evidence | `outputs/runs/*/log_history.json` | `03_train.py` |
| 2×2 factorial (diversity × deliberation) on 500 pairs, with human, random and length controls | **Not run** | none | `02_label.py run` |
| 3-seed DPO on the 2,000-prompt training set | **Not run** | none | `03_train.py` |
| Held-out jury evaluation | **Not run** | none | `04_evaluate.py` |
| Capability checks (IFEval, TruthfulQA, GSM8K, MMLU) | **Not run** | none | `04_evaluate.py` |
| Calibrated or annealed smoothing | **Not run** | none | n/a |

## Why the factorial is not run

`python scripts/02_label.py budget` estimates the full labelling plan at 29,200 calls on `gptoss120b`,
24,400 on `gptoss20b` and 8,800 on `qwen3_27b`. At the free-tier limit of about 1,000 calls per
model per day that is roughly 30 days. The four-cell run on the 500-pair split is a subset of that and
still takes several days of quota. The calls are cached (`cache/`), so a run can be stopped and resumed
without paying twice.

## Order to run it

1. `python scripts/02_label.py pilot --limit 20` to confirm keys and parsing.
2. `python scripts/02_label.py run` in daily batches; it resumes.
3. `python scripts/03_train.py` on a Colab or Kaggle T4, three seeds.
4. `python scripts/04_evaluate.py`, then rerun `09`–`12` and rebuild the paper tables and the site.
