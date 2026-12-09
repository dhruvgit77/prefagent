"""Label-noise surrogate study (NOT an LLM experiment).

DPO's loss on a pair is a logistic loss on a scalar margin x = beta*Delta. Here the margin is the
score difference of a *linear* Bradley-Terry reward model on the five named text features, fitted
on real HH-RLHF human pairs. We corrupt training labels and compare four smoothing rules by
held-out accuracy on CLEAN (uncorrupted) labels. This isolates the *loss-level* behaviour of
per-pair smoothing from LLM training dynamics; it does not replace the LLM experiments.

Agreement a_i is SIMULATED (not judged): drawn from the pilot's empirical level frequencies.
Two corruption regimes:
  uniform  : flip prob rho for every pair, independent of a_i        (control: a_i uninformative)
  linked   : flip prob  proportional to (1 - a_i) + 0.1, mean = rho  (a_i informative)
Outputs outputs/paper_analysis/noise_surrogate.json
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from prefagent.explain.reward import text_features

rows = [json.loads(l) for l in open(ROOT / "data/prompts/train.jsonl")]
rows = [r for r in rows if r.get("human_chosen") and r.get("human_rejected")]
Dall = text_features([r["human_chosen"] for r in rows]) - text_features([r["human_rejected"] for r in rows])
Dall = Dall / Dall.std(0)
SUB = np.array([r["subset"] == "harmless-base" for r in rows], float)
Dall = np.column_stack([Dall, Dall * SUB[:, None]])      # subset-interaction features (10-d)
N = len(Dall)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "linear"   # linear | rff
LEVELS = np.array([1.0, 5 / 6, 2 / 3, 0.5])
PROBS = np.array([31, 5, 7, 1]) / 44.0              # pilot level frequencies (decisive pairs)
EMAX = 0.5


def fit(Z, y, eps, lam=1e-3 if MODEL == "linear" else 1e-5):
    """Minimise mean[(1-e) softplus(-s x) + e softplus(s x)] + lam|w|^2, s=+1 if y=1 else -1."""
    s = np.where(y == 1, 1.0, -1.0)

    def f(w):
        x = s * (Z @ w)
        l = (1 - eps) * np.logaddexp(0, -x) + eps * np.logaddexp(0, x)
        g = (-(1 - eps) / (1 + np.exp(x)) + eps / (1 + np.exp(-x))) * s
        return l.mean() + lam * w @ w, (Z * g[:, None]).mean(0) + 2 * lam * w
    return minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x


def lift(Z, seed):
    """High-capacity variant: random Fourier features (m=400, RBF length-scale 2) of the margin input."""
    if MODEL == "linear":
        return Z
    r = np.random.default_rng(10_000 + seed)
    W = r.normal(0, 1 / 2.0, (Z.shape[1], 400)); b = r.uniform(0, 2 * np.pi, 400)
    return np.sqrt(2 / 400) * np.cos(Z @ W + b)


def antisym(Z, seed):
    return lift(Z, seed) - lift(-Z, seed)


def run(rho, regime, seed):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N); tr, te = perm[:1400], perm[1400:]
    # random sign so both label values occur; "clean" label y=1 means first-listed is truly preferred
    sg = np.where(rng.random(N) < .5, -1.0, 1.0)
    Z = Dall * sg[:, None]; Z = antisym(Z, seed) if MODEL != 'linear' else Z; y_clean = (sg > 0).astype(int)      # chosen-minus-rejected is positive iff sg=+1
    a = rng.choice(LEVELS, size=N, p=PROBS)
    if regime == "uniform":
        p_flip = np.full(N, rho)
    else:
        w = (1 - a) + 0.1; p_flip = np.minimum(0.5, rho * w / w[tr].mean())
    flip = rng.random(N) < p_flip
    y_obs = np.where(flip, 1 - y_clean, y_clean)
    eps_da = np.minimum(0.5, EMAX * (1 - a[tr]))
    rules = {"DPO": 0.0, "cDPO (const = mean eps_DA)": float(eps_da.mean()),
             "cDPO (oracle = rho)": min(rho, 0.499), "DA-DPO": eps_da}
    res = {}
    for k, e in rules.items():
        w_ = fit(Z[tr], y_obs[tr], e)
        pred = (Z[te] @ w_ > 0).astype(int)
        res[k] = float((pred == y_clean[te]).mean())
    return res


SEEDS = 40 if MODEL == "linear" else 20
out = {"model": MODEL, "seeds": SEEDS, "n_train": 1400, "n_test": 600, "level_probs": PROBS.tolist(), "results": {}}
for regime in ("uniform", "linked"):
    out["results"][regime] = {}
    for rho in (0.0, 0.1, 0.2, 0.3, 0.4):
        R = [run(rho, regime, s) for s in range(SEEDS)]
        cell = {}
        for k in R[0]:
            v = np.array([r[k] for r in R]); d = v - np.array([r["DPO"] for r in R])
            ci = lambda x: [float(x.mean() - 1.96 * x.std(ddof=1) / np.sqrt(len(x))), float(x.mean() + 1.96 * x.std(ddof=1) / np.sqrt(len(x)))]
            cell[k] = {"acc": float(v.mean()), "acc_ci95": ci(v), "diff_vs_DPO": float(d.mean()), "diff_ci95": ci(d)}
        out["results"][regime][str(rho)] = cell
json.dump(out, open(ROOT / ("outputs/paper_analysis/noise_surrogate_" + MODEL + ".json"), "w"), indent=2)
for regime, cells in out["results"].items():
    print(regime)
    for rho, c in cells.items():
        print(" rho", rho, {k: (round(v["acc"], 3), round(v["diff_vs_DPO"], 4)) for k, v in c.items()})
