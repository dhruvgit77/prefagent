# Results provenance

Where each headline number in the paper (`paper/v2/paper_v2.tex`) and the site (`site/index.html`)
comes from. Rebuild the analysis files with the scripts, then the site with `python scripts/12_build_site.py`.

| Number | Value | File and key | Script |
|---|---|---|---|
| Pairs judged | 50 (44 decisive, 6 ties) | `analysis.json`: `n_decisive`, `n_ties` | `09_paper_analysis.py` |
| Overall agreement with humans (decisive) | 31 of 44 = 70.5%, Wilson 55.8–81.8% | `overall_decisive_agreement` | `09` |
| Unanimous panel | 25 of 31 = 80.6%, Wilson 63.7–90.8% | `unanimous` | `09` |
| Split panel | 6 of 13 = 46.2%, Wilson 23.2–70.9% | `split` | `09` |
| Unanimous against split | OR 4.86, Fisher p = 0.033 | `fisher_exact_unanimous_vs_split` | `09` |
| Judge-to-judge agreement | Fleiss κ = 0.728 | `fleiss_kappa_final_verdicts` | `09` |
| Calibration | Brier 0.223 against 0.208 constant; ECE 0.235 | `calibration` | `09` |
| Agreement-level table | 1.00 (31 pairs, 80.6%), 0.83 (5, 80%), 0.67 (7, 14.3%), 0.50 (1, 100%) | `calibration.levels` | `09` |
| Reward model, text features only | pooled CV 53.1%, helpful 63.9%, harmless 60.5% | `reward_rigor.json` | `10_reward_model_rigor.py` |
| Noise study, agreement-linked, 40% corrupted | DA-DPO gain +0.23 pp (linear), +0.42 pp (random features, CI 0.15–0.68) | `noise_surrogate_{linear,rff}.json`: `results.linked["0.4"]` | `11_noise_surrogate.py` |
| Noise study, uniform noise | no gain | same, `results.uniform` | `11` |

Notes that travel with the numbers:

- The panel comparison is n = 44 decisive pairs, so intervals are wide. The calibration table is exploratory.
- The noise study uses real human-pair features with **simulated** agreement. It says nothing about a language model.
- Judges come from related model families, so judge-to-judge agreement measures consistency, not correctness.
- The DPO runs in `outputs/runs/` use 53 pairs and one seed. They are a pipeline check.
