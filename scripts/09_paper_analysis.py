"""Extra label-quality analyses on the stored 50-pair label-agreement judgments.

Offline and deterministic: reads data/, writes outputs/paper_analysis/analysis.json.
Adds what agreement.json lacks: calibration (Brier, ECE), Fisher exact test of
unanimous-vs-split, Wilson intervals, Fleiss kappa between final verdicts, and
the "longer answer wins" baseline on the same pairs.
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
J = [json.loads(l) for l in open(ROOT / "data/judgements/label_agreement/human_pair__panel.jsonl")]
C = {r["prompt_id"]: r for r in map(json.loads, open(ROOT / "data/candidates/label_agreement/human_pair.jsonl"))}


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


dec = [j for j in J if j["aggregate"] is not None]
hit = np.array([j["aggregate"]["chosen"] == 0 for j in dec], float)       # panel == human
agr = np.array([j["aggregate"]["agreement"] for j in dec], float)
uni = agr == 1.0
k_u, n_u, k_s, n_s = int(hit[uni].sum()), int(uni.sum()), int(hit[~uni].sum()), int((~uni).sum())
odds, p_f = fisher_exact([[k_u, n_u - k_u], [k_s, n_s - k_s]])

# Calibration: confidence that the panel's choice is the human's choice. Raw agreement a is
# used directly; with 3 final verdicts a lies in {0.5(tie-ish),0.67,1.0}, so ECE bins = levels.
brier = float(np.mean((agr - hit) ** 2))
levels = sorted(set(agr.round(3)))
ece, rows = 0.0, []
for lv in levels:
    m = agr.round(3) == lv
    rows.append({"agreement": lv, "n": int(m.sum()), "human_match": float(hit[m].mean())})
    ece += m.mean() * abs(lv - hit[m].mean())
base_brier = float(np.mean((hit.mean() - hit) ** 2))

# Fleiss kappa over final verdicts (3 judges, 2 categories: picks human-chosen / human-rejected)
M = []
for j in dec:
    finals = [j["calls"][i] for i in j["final"]]
    v = [c["best"] == 0 for c in finals]
    M.append([sum(v), len(v) - sum(v)])
M = np.array(M, float); n = M.sum(1)[0]
P_i = ((M ** 2).sum(1) - n) / (n * (n - 1)); Pbar = P_i.mean()
pj = M.sum(0) / M.sum(); Pe = (pj ** 2).sum()
kappa = float((Pbar - Pe) / (1 - Pe))

# Length rule on the same pairs: does the human-chosen response tend to be longer?
def words(t): return len(t.split())
longer = []
for j in J:
    cs = C[j["prompt_id"]]["candidates"]
    t = [c if isinstance(c, str) else c.get("text", "") for c in cs]
    longer.append(words(t[0]) > words(t[1]))
out = {
    "n_decisive": len(dec), "n_ties": len(J) - len(dec),
    "unanimous": {"k": k_u, "n": n_u, "wilson95": wilson(k_u, n_u)},
    "split": {"k": k_s, "n": n_s, "wilson95": wilson(k_s, n_s)},
    "fisher_exact_unanimous_vs_split": {"odds_ratio": float(odds), "p_two_sided": float(p_f)},
    "overall_decisive_agreement": {"k": int(hit.sum()), "n": len(dec), "wilson95": wilson(int(hit.sum()), len(dec))},
    "calibration": {"brier_raw_agreement": brier, "brier_constant_baseline": base_brier,
                    "ece_by_agreement_level": float(ece), "levels": rows},
    "fleiss_kappa_final_verdicts": kappa,
    "human_chosen_longer_rate": float(np.mean(longer)),
    "note": "n=50; ties excluded from calibration. Exploratory, not confirmatory.",
}
(ROOT / "outputs/paper_analysis").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "outputs/paper_analysis/analysis.json", "w"), indent=2)
print(json.dumps(out, indent=2))
