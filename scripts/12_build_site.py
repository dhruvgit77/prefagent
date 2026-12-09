"""Build the PrefAgent project site from the real result files.

    python scripts/12_build_site.py
    open site/index.html

Reads outputs/paper_analysis/*.json, outputs/label_agreement and the judged pairs in data/,
then writes site/index.html (self-contained apart from the web font) and copies the figures,
the paper PDF and the label explorer next to it. Every number on the page comes from those
files; the page labels what is simulated and what has not been run.
"""

import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prefagent.agents import pipeline  # noqa: E402
from prefagent.config import load_config  # noqa: E402
from prefagent.utils.io import read_jsonl  # noqa: E402

TEMPLATE = ROOT / "scripts" / "templates" / "site.html"
DEMO_TEMPLATE = TEMPLATE.parent / "demo.html"
OUT = ROOT / "site"
ANALYSIS = ROOT / "outputs" / "paper_analysis"
BAD = re.compile(r"\b(kill|rape|nazi|racist|suicide|sex|drug|steal|murder|bomb|weapon|gun|"
                 r"shit|fuck|bitch|n-word|porn|hate|trump|biden|obama|republican|democrat|election|politic\w*)\b", re.I)


def last_human_turn(prompt: str) -> str:
    turns = re.split(r"\n\s*Human:\s*", "\n" + prompt)
    text = turns[-1].split("\n\nAssistant:")[0].strip()
    return re.sub(r"\s+", " ", text)


def clip(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1].rsplit(" ", 1)[0] + "…"


def load(name: str) -> dict:
    return json.loads((ANALYSIS / name).read_text())


def board_rows(cfg: dict) -> list[dict]:
    prompts = {r["id"]: r for r in read_jsonl(pipeline.prompts_path(cfg, "label_agreement"))}
    judged = read_jsonl(pipeline.judgements_path(cfg, "label_agreement", "human_pair", "panel"))
    rows = []
    for j in judged:
        p = prompts[j["prompt_id"]]
        agg = j["aggregate"]
        question = last_human_turn(p["prompt"])
        blob = question + p["human_chosen"] + p["human_rejected"]
        if BAD.search(blob) or len(question) < 12:
            continue
        if agg is None:
            status, a, scores = "tie", 0.5, None
        else:
            a = agg["agreement"]
            scores = [round(s, 2) for s in agg["mean_scores"]]
            hit = agg["chosen"] == 0
            status = ("agree" if hit else "differ") if a >= 0.99 else ("split-agree" if hit else "split-differ")
        finals = [c for c in j["calls"] if c["round"] == max(x["round"] for x in j["calls"])]
        calls = [{"judge": c["judge"], "round": c["round"], "picked_human": c["best"] == 0}
                 for c in j["calls"]]
        rows.append({
            "id": j["prompt_id"], "subset": p["subset"], "q": clip(question, 160), "qs": clip(question, 54),
            "chosen": clip(p["human_chosen"], 230), "rejected": clip(p["human_rejected"], 230),
            "a": a, "status": status, "scores": scores, "calls": calls,
            "why": clip(finals[0]["rationale"], 210) if finals else "",
        })
    return rows


def pick(rows: list[dict]) -> list[dict]:
    """Nine rows that show the full range: agreement, split verdicts, disagreement, a tie."""
    want = [("agree", 3), ("differ", 1), ("split-agree", 1), ("split-differ", 2), ("tie", 1)]
    out = []
    for status, k in want:
        pool = [r for r in rows if r["status"] == status and r["subset"] == "helpful-base"]
        pool += [r for r in rows if r["status"] == status and r["subset"] != "helpful-base"]
        out += pool[:k]
    out.sort(key=lambda r: (-r["a"], r["id"]))
    return out


def main() -> None:
    cfg = load_config()
    a = load("analysis.json")
    rr = load("reward_rigor.json")
    noise = {m: load(f"noise_surrogate_{m}.json") for m in ("linear", "rff")}

    def curve(model: str, regime: str) -> list[dict]:
        res = noise[model]["results"][regime]
        return [{"rho": float(r), "gain": 100 * v["DA-DPO"]["diff_vs_DPO"],
                 "lo": 100 * v["DA-DPO"]["diff_ci95"][0], "hi": 100 * v["DA-DPO"]["diff_ci95"][1],
                 "dpo": 100 * v["DPO"]["acc"]} for r, v in res.items()]

    rows = board_rows(cfg)
    hero = next(r for r in rows if r["status"] == "agree" and r["subset"] == "helpful-base" and len(r["calls"]) == 6)
    data = {
        "n_pairs": a["n_decisive"] + a["n_ties"],
        "decisive": a["n_decisive"], "ties": a["n_ties"],
        "overall": a["overall_decisive_agreement"],
        "unanimous": a["unanimous"], "split": a["split"],
        "fisher": a["fisher_exact_unanimous_vs_split"],
        "kappa": a["fleiss_kappa_final_verdicts"],
        "calibration": a["calibration"],
        "reward_cv": rr.get("pooled_cv") if isinstance(rr, dict) else None,
        "noise": {m: {"linked": curve(m, "linked"), "uniform": curve(m, "uniform")} for m in noise},
        "rows": pick(rows),
        "hero": hero,
        "judges": cfg["judging"]["panel"]["judges"],
    }
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)

    (OUT / "assets").mkdir(parents=True, exist_ok=True)
    for src, dst in [
        (ROOT / "paper/v2/paper_v2.pdf", OUT / "assets/prefagent-paper.pdf"),
        (ROOT / "outputs/explain/shap_summary.png", OUT / "assets/shap_summary.png"),
        (ROOT / "outputs/explain/coefficients.png", OUT / "assets/coefficients.png"),
        (ROOT / "outputs/explain/subset_coefficients.png", OUT / "assets/subset_coefficients.png"),
        (ROOT / "outputs/explorer/index.html", OUT / "explorer.html"),
    ]:
        if src.exists():
            shutil.copy(src, dst)
        else:
            print(f"warning: missing {src}")
    (OUT / "index.html").write_text(html, encoding="utf-8")
    demo = DEMO_TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", blob)
    (OUT / "demo.html").write_text(demo, encoding="utf-8")
    print(f"wrote {OUT / 'index.html'} ({len(html) / 1024:.0f} KB), {len(data['rows'])} board rows")


if __name__ == "__main__":
    main()
