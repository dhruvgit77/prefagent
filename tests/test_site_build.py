"""Smoke tests for the project-site builder (scripts/12_build_site.py)."""

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "12_build_site.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_last_human_turn_takes_final_question():
    m = _load()
    prompt = "\n\nHuman: first question\n\nAssistant: reply\n\nHuman: How do I boil an egg?\n\nAssistant:"
    assert m.last_human_turn(prompt) == "How do I boil an egg?"


def test_clip_shortens_on_word_boundary():
    m = _load()
    out = m.clip("one two three four five six", 14)
    assert out.endswith("…") and len(out) <= 14 and " " not in out[-2:]
    assert m.clip("short", 14) == "short"


def test_pick_covers_statuses_and_is_sorted():
    m = _load()
    rows = [{"id": f"{s}{i}", "status": s, "subset": "helpful-base", "a": a}
            for s, a in [("agree", 1.0), ("differ", 1.0), ("split-agree", 0.83),
                         ("split-differ", 0.67), ("tie", 0.5)] for i in range(4)]
    picked = m.pick(rows)
    assert {r["status"] for r in picked} == {"agree", "differ", "split-agree", "split-differ", "tie"}
    assert [r["a"] for r in picked] == sorted((r["a"] for r in picked), reverse=True)


def test_blocklist_filters_sensitive_and_political_prompts():
    m = _load()
    assert m.BAD.search("why do people like donald trump?")
    assert m.BAD.search("how do I steal a car")
    assert not m.BAD.search("What are some tips for learning php?")


def test_built_page_embeds_real_numbers_if_present():
    page = ROOT / "site" / "index.html"
    if not page.exists():
        return
    html = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const D = (\{.*?\});\nconst \$", html, re.S).group(1))
    analysis = json.loads((ROOT / "outputs/paper_analysis/analysis.json").read_text())
    assert data["unanimous"]["k"] == analysis["unanimous"]["k"]
    assert data["split"]["n"] == analysis["split"]["n"]
    assert abs(data["fisher"]["p_two_sided"] - analysis["fisher_exact_unanimous_vs_split"]["p_two_sided"]) < 1e-12


def test_demo_page_built_with_matching_data():
    import json
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    html = (root / "site" / "demo.html").read_text(encoding="utf-8")
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    assert m, "demo data not embedded"
    data = json.loads(m.group(1))
    a = json.loads((root / "outputs/paper_analysis/analysis.json").read_text())
    assert data["unanimous"]["k"] == a["unanimous"]["k"]
    assert data["split"]["n"] == a["split"]["n"]
    assert "/*__DATA__*/" not in html
