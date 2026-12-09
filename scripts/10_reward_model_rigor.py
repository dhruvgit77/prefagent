"""Rigorous validation of the interpretable reward model (named text features only).

Offline/deterministic. Outputs outputs/paper_analysis/reward_rigor.json:
 - repeated stratified 5-fold CV accuracy (scaler fitted inside folds)
 - bootstrap 95% CIs and fold sign-stability of coefficients
 - leave-one-feature-out ablations (paired bootstrap over pairs)
 - subset x feature interaction tests with Holm correction
The 8 embedding PCs of the original analysis need MiniLM and are not recomputed here.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prefagent.explain.reward import PairwiseRewardModel, text_features, TEXT_FEATURES, pairwise_accuracy

rows = [json.loads(l) for l in open(ROOT / "data/prompts/train.jsonl")]
rows = [r for r in rows if r.get("human_chosen") and r.get("human_rejected")]
C = text_features([r["human_chosen"] for r in rows]); R = text_features([r["human_rejected"] for r in rows])
subset = np.array([r["subset"] for r in rows]); N = len(rows)
names = list(TEXT_FEATURES)


def cv_acc(cols, idx=None, reps=5, seed=0):
    """Out-of-fold per-pair correctness averaged over repeats; returns (N,) array."""
    idx = np.arange(N) if idx is None else idx
    acc = np.zeros(len(idx))
    for rep in range(reps):
        skf = StratifiedKFold(5, shuffle=True, random_state=seed + rep)
        for tr, te in skf.split(idx, subset[idx]):
            m = PairwiseRewardModel(seed=seed + rep).fit(C[idx][tr][:, cols], R[idx][tr][:, cols])
            acc[te] += pairwise_accuracy(m.margins(C[idx][te][:, cols], R[idx][te][:, cols]))
    return acc / reps


def boot(v, B=5000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


allc = list(range(len(names)))
out = {"n_pairs": N, "features": names}
a_full = cv_acc(allc)
out["cv_accuracy_all"] = {"acc": float(a_full.mean()), "ci95": boot(a_full)}
out["longer_wins"] = float(((C[:, 0] > R[:, 0]) + 0.5 * (C[:, 0] == R[:, 0])).mean())
for s in ("helpful-base", "harmless-base"):
    ix = np.where(subset == s)[0]
    a = cv_acc(allc, ix)
    out[f"cv_accuracy_{s}"] = {"n": len(ix), "acc": float(a.mean()), "ci95": boot(a),
                               "longer_wins": float((C[ix, 0] > R[ix, 0]).mean())}

# Coefficients: full fit, bootstrap CI, fold sign stability, per-subset
def coefs(ix, seed=0):
    return PairwiseRewardModel(seed=seed).fit(C[ix], R[ix]).coefficients

rng = np.random.default_rng(1)
coef_out = {}
for label, base in (("all", np.arange(N)), ("helpful-base", np.where(subset == "helpful-base")[0]),
                    ("harmless-base", np.where(subset == "harmless-base")[0])):
    w = coefs(base)
    bs = np.array([coefs(rng.choice(base, len(base), replace=True), seed=b) for b in range(400)])
    folds = []
    for tr, _ in StratifiedKFold(5, shuffle=True, random_state=0).split(base, subset[base]):
        folds.append(coefs(base[tr]))
    folds = np.array(folds)
    coef_out[label] = {n: {"coef": float(w[i]), "ci95": [float(np.quantile(bs[:, i], .025)), float(np.quantile(bs[:, i], .975))],
                           "fold_sign_consistency": float((np.sign(folds[:, i]) == np.sign(w[i])).mean())}
                       for i, n in enumerate(names)}
out["coefficients"] = coef_out

# Leave-one-feature-out ablation (pooled): accuracy drop, bootstrap CI over pairs (paired)
abl = {}
for i, n in enumerate(names):
    cols = [j for j in allc if j != i]
    a = cv_acc(cols)
    d = a_full - a
    abl[n] = {"acc_without": float(a.mean()), "drop": float(d.mean()), "drop_ci95": boot(d)}
out["ablation_leave_one_out"] = abl

# Subset x feature interaction on standardized diffs (logit, no intercept, sign-symmetrised)
D = C - R; D = D / D.std(0)
flip = np.random.default_rng(0).random(N) < .5
sg = np.where(flip, -1.0, 1.0); y = (~flip).astype(int)
sub = (subset == "harmless-base").astype(float)
inter = {}
pvals = []
for i, n in enumerate(names):
    X = np.column_stack([D[:, i] * sg, D[:, i] * sg * sub])
    fit = sm.Logit(y, X).fit(disp=0)
    inter[n] = {"main_helpful": float(fit.params[0]), "shift_harmless": float(fit.params[1]),
                "se": float(fit.bse[1]), "p": float(fit.pvalues[1])}
    pvals.append(fit.pvalues[1])
order = np.argsort(pvals); m = len(pvals); holm = [0.0] * m; run = 0.0
for rank, j in enumerate(order):
    run = max(run, min(1.0, (m - rank) * pvals[j])); holm[j] = run
for i, n in enumerate(names): inter[n]["p_holm"] = float(holm[i])
out["subset_interaction"] = inter
(ROOT / "outputs/paper_analysis").mkdir(parents=True, exist_ok=True)
json.dump(out, open(ROOT / "outputs/paper_analysis/reward_rigor.json", "w"), indent=2)
print(json.dumps({k: out[k] for k in ("n_pairs", "cv_accuracy_all", "longer_wins", "cv_accuracy_helpful-base", "cv_accuracy_harmless-base")}, indent=1))
print(json.dumps(out["subset_interaction"], indent=1)); print(json.dumps(out["ablation_leave_one_out"], indent=1))
for k, v in coef_out.items(): print(k, {n: (round(d["coef"], 2), d["ci95"][0].__round__(2), d["ci95"][1].__round__(2), d["fold_sign_consistency"]) for n, d in v.items()})
