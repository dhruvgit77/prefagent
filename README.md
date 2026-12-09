# PrefAgent: Deliberation or Diversity?

**Disagreement-aware multi-agent AI feedback for Direct Preference Optimization of small language models.**

Human preference labels are expensive. PrefAgent asks whether a panel of free AI judges can replace
them when aligning a small language model with DPO, and what to do when the judges disagree. The
project has two parts: a research pipeline (labelling, training, evaluation, statistics) and a
presentation layer (a project site, an interactive results console and a live demo).

Authors: Dhruv Singhal, Dhruv Patel, Hrishita Sharma. Supervisor: Dr Suma B, Associate Professor,
RV College of Engineering, Bengaluru.

> **Status, stated plainly.** The label-agreement study and the analysis are real and complete at
> pilot scale (50 judged pairs). The noise study is a simulation. The DPO training run is a
> one-seed smoke test. The central 2 x 2 factorial and the multi-seed training are **not run**,
> because they need about 30 days of free-tier API quota. See [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md).

## The idea in one minute

Plain DPO treats every preference label as certain. AI judges are not certain: sometimes all of
them agree, sometimes they split. We turn the panel's agreement `a` into a soft label:

```
e = min(0.5, 0.5 * (1 - a))                 # label-softening strength
loss = -(1 - e) * log s(x) - e * log s(-x)   # x = beta * reward margin, s = sigmoid
x* = ln((1 - e) / e)                         # the margin where the loss stops pushing
```

With `a = 1` (unanimous) `e = 0` and this is plain DPO, which pushes the margin up forever. With
`a = 0.5` (a 3-3 split) `e = 0.25` and the loss has a finite optimum at `x* = ln 3 = 1.10`.

The 2 x 2 design separates two ingredients of multi-agent feedback at equal compute (6 judge calls
per prompt): **diversity** (1 persona vs 4 personas writing the candidates) and **deliberation**
(1 judge sampled 6 times vs 3 judges over 2 rounds, where round 2 sees round 1).

## What has actually been measured

All numbers below come from files in `outputs/`, traced in [RESULTS_PROVENANCE.md](RESULTS_PROVENANCE.md).

| Result | Value | Status |
|---|---|---|
| Judged pairs (HH-RLHF, 3 judges x 2 rounds) | 50 (44 decisive, 6 ties) | Real |
| Panel vs human label, overall | 31 / 44 = 70.5% | Real |
| Unanimous panel vs human | 25 / 31 = 80.6% (95% Wilson 63.7 to 90.8) | Real |
| Split panel vs human | 6 / 13 = 46.2% (95% Wilson 23.2 to 70.9) | Real |
| Unanimous vs split | Fisher exact p = 0.033, odds ratio 4.86 | Real, small sample |
| Judge consistency | Fleiss kappa = 0.728 | Real |
| Calibration of raw agreement | Brier 0.223 vs 0.208 constant baseline; ECE 0.235 | Real: informative, not well calibrated |
| Soft labels under agreement-linked noise | +0.42 pp over DPO at 40% noise (CI 0.15 to 0.68), random-feature reward model | **Simulated** |
| Soft labels under uniform noise | no gain | **Simulated** |
| DPO training | Qwen2.5-0.5B + LoRA, 53 pairs, 1 seed | **Pilot only, no conclusions** |
| 2 x 2 factorial, 3-seed training, held-out jury, capability benchmarks | | **Not run** |

Honest caveats: the 4-of-6 agreement group (n = 7) matched the human label only 14% of the time, so
agreement is not monotone; the sample is small; and the simulation shows when soft labels *can* help,
not that they do on an LLM.

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-agents.txt
cp .env.example .env        # fill in free API keys (Groq is enough for the live demo)
pytest -q                   # 85 tests, no network or keys needed
```

### See it (no API key needed)

```bash
python scripts/12_build_site.py     # builds site/index.html and site/demo.html
open site/demo.html                 # or just double-click it
```

### Show it live

```bash
python scripts/13_live_server.py    # prints the address, e.g. http://127.0.0.1:8000/
```

## The presentation layer

| File | What it is |
|---|---|
| `site/index.html` | The project site: hero with a real judged prompt, an interactive loss explorer, real judged pairs, results charts, an honest done / simulated / pilot / not-run board. |
| `site/demo.html` | The presenting console, four views (keys 1 to 4), described below. |
| `site/explorer.html` | The offline label explorer (every prompt, persona answer and judge score). |
| `site/assets/prefagent-paper.pdf` | The paper. |

**The console (`site/demo.html`)**

1. **Results.** The one finding first: a unanimous panel matches humans 80.6% of the time, a split panel 46.2%, with intervals, calibration, the simulated noise study, and a status table.
2. **Ask the panel (live).** Type or speak a question. The real pipeline writes four candidate answers (direct, step by step, expert, sceptic), three judges score them, then see each other's verdicts and score again. The page streams every step, shows each judge's pick, scores and reasons, a timed log of every model call, and ends with the training label that question would produce (chosen vs rejected, agreement, soft label, margin). It needs the server.
3. **How it works.** Pick one of eight real judged pairs and step through the votes, agreement, soft label and check.
4. **Loss lab.** A slider and presets for panel agreement; plain DPO and disagreement-aware DPO loss curves with the optimum marked.

**Live server notes (`scripts/13_live_server.py`)**

- One question costs 4 generation calls plus 6 judge calls against the free-tier quotas in `configs/agents.yaml`. Responses are cached, so repeating a question is free. Typical run: about 11 seconds.
- It uses the same `Judge` and aggregation code as the labelling pipeline, so the live label matches what training would use.
- Every finished run is saved to `outputs/live/`. The **Replay last run** button replays it with no network, as a safety net.
- It listens on `127.0.0.1` only, keeps API keys server-side, runs one question at a time, and takes the next free port if the default is busy (`--port N` to choose).
- Voice input uses the browser's built-in speech recognition (Chrome). It is hidden where unsupported.

The pages follow one house style (Hanken Grotesk, soot and lime, no gradients or resting shadows) and
were checked in a real browser at 1440, 768 and 390 px with the taste-skill inspector (0 failures).

## Documents

| File | Purpose |
|---|---|
| [paper/v2/paper_v2.pdf](paper/v2/paper_v2.pdf) | The IEEE-format paper (target: IEEE Transactions on Artificial Intelligence), source in `paper_v2.tex`. |
| [EXPERIMENT_STATUS.md](EXPERIMENT_STATUS.md) | Every experiment: done, simulated, pilot or not run; evidence file, script, quota budget and run order. |
| [RESULTS_PROVENANCE.md](RESULTS_PROVENANCE.md) | Each headline number mapped to its JSON file, key and script. |
| [PRESENTATION_GUIDE.md](PRESENTATION_GUIDE.md) | Demo script and likely questions. |
| [docs/](docs/) | The original research report, PRD, TRD and implementation guide. |

## Running the real experiments

The labelling budget for the full plan is about 62,000 API calls (29,200 / 24,400 / 8,800 for GPT-OSS 120B,
GPT-OSS 20B and Qwen3 27B), roughly 30 days at 1,000 calls per model per day on free tiers. All calls are
cached and the run is resumable, so it can be done in daily batches.

```bash
python scripts/02_label.py budget       # calls and days per model, spends nothing
python scripts/02_label.py pilot --limit 20
python scripts/02_label.py run          # resumable; re-run after any stop
python scripts/02_label.py pairs --split train
python scripts/03_train.py              # GPU (Colab / Kaggle T4)
python scripts/04_evaluate.py all
```

Analysis and figures from the existing 50-pair study:

```bash
python scripts/09_paper_analysis.py         # agreement, Fisher, kappa, calibration
python scripts/10_reward_model_rigor.py     # reward-model cross-validation
python scripts/11_noise_surrogate.py        # simulated noise study (linear and RFF)
```

## Limitations

- Pilot scale: 50 pairs, three judges from two model families, one dataset (HH-RLHF).
- Agreement is informative but not calibrated; the soft-label rule is a simple linear map, not learned.
- The noise-study gain is simulated and small (under 0.5 pp); do not read it as an LLM result.
- The DPO run is a smoke test with one seed. No claim about downstream quality is supported yet.
- Some paper citations were written from memory and still need verification against the sources, and the
  department line, corresponding author and author biographies are not filled in.

## Research questions

1. **Label quality** — How accurately do agent-generated preference labels match
   human labels (HH-RLHF) and verifiable ground truth (GSM8K), and what biases
   (length, position, hedging) do they carry?
2. **Mechanism** — Is the benefit of a multi-agent pipeline driven by *candidate
   diversity* (several personas answering) or by *deliberation* (a panel of
   judges debating), at matched compute? (2×2 factorial)
3. **Downstream effect** — How does DPO on agent labels compare with DPO on
   human labels, across model families, sizes and data scales?
4. **Method** — Does using panel disagreement as per-pair label uncertainty
   (disagreement-aware DPO) close the gap to human labels?

## Layout

```
configs/          All experiment parameters (YAML). Code never hard-codes them.
  base.yaml         paths, seeds, Hub settings
  data.yaml         seed-prompt sources, filters, splits
  agents.yaml       LLM providers, personas, judges, rubric
  train_dpo.yaml    LoRA + DPO hyperparameters
  eval.yaml         win-rate jury, benchmarks, statistics
  experiments.yaml  the experiment matrix (conditions × models × seeds)
src/prefagent/    Library code (config, LLM client, agents, data, train, eval, explain)
scripts/          Numbered CLI entry points, one per stage (01-08 pipeline, 09-11 paper analysis,
                    12 site builder, 13 live demo server) and templates/ for the pages
site/             Generated project site and demo console (open index.html or demo.html)
paper/            IEEE paper sources and PDFs (v2 is current)
tests/            Unit tests for parsing, schema, statistics, disagreement loss and the site build
data/             Generated datasets (git-ignored)
outputs/          Checkpoints, logs, results, saved live runs (git-ignored)
docs/             Original project documents (research report, PRD, TRD, guide)
```

## Where things run

| Stage | Where | Why |
|---|---|---|
| Prompt prep, agent debate, labelling | Local machine (CPU) | Only API calls; no GPU needed |
| DPO training, generation, benchmarks | Colab / Kaggle free T4 | Needs CUDA (bitsandbytes, Unsloth) |
| Statistics, reward model, SHAP | Either | CPU is enough |

## Setup

Local (Python 3.11+):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-agents.txt
cp .env.example .env   # then fill in your free API keys
```

For GPU stages in Colab or Kaggle, clone the repository, select a T4 runtime,
install `requirements-train.txt`, and run the numbered scripts below. This
checkout does not currently include notebook wrappers.

## Pipeline stages

```bash
# 1. Prompt splits (CPU, minutes): data/prompts/*.jsonl + stats.json
python scripts/01_prepare_data.py

# 2. Agent labelling (API calls, resumable — re-run the same command after any stop)
python scripts/02_label.py budget              # calls and days per model, spends nothing
python scripts/02_label.py pilot --limit 20    # small run + printed spot-check
python scripts/02_label.py run                 # full labelling plan
python scripts/02_label.py pairs --split train # data/pairs/train/<condition>.jsonl
python scripts/02_label.py pairs --split dev

# 3. Reward model + SHAP explanation (CPU; no LLM API calls)
python scripts/06_explain_preferences.py --input data/prompts/train.jsonl   # ~30 s

# 4. Label quality vs. human labels (judge calls use the API; the report does not)
python scripts/02_label.py judge --split label_agreement --source human_pair --limit 50
python scripts/07_label_agreement.py

# 5. DPO evaluation and configured benchmark suite (GPU; win-rate also uses judge APIs)
python scripts/04_evaluate.py all
```

Run tests with `pytest` (no network or API keys needed).

The evaluation script's `benchmarks` step runs the configured lm-evaluation-harness
tasks plus HaluEval QA for the base model and each trained adapter. Results are
cached per model/task under `outputs/eval/<profile>/benchmarks/` and included in
the report generated by `python scripts/04_evaluate.py report`. Run it directly
with `python scripts/04_evaluate.py benchmarks`; it requires the training
environment from `requirements-train.txt`. The lm-eval tasks are IFEval,
TruthfulQA-MC2, GSM8K, and MMLU. HaluEval QA uses its official pinned dataset and
Yes/No hallucination-detection protocol on a seeded, balanced 200-example subset;
the first run downloads and caches the public data. It requires the same model/GPU
environment but no judge API.

## Evaluator demo (Windows)

This is a research pipeline, not a web application. The recommended live demo is
the CPU prompt-preparation stage: it downloads the public HH-RLHF dataset and
tokenizer/embedding models, filters and splits prompts, and writes inspectable
JSONL files. It does not call an LLM API or require API keys.

From PowerShell in the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-agents.txt
.\.venv\Scripts\python.exe scripts\01_prepare_data.py splits.train_prompts=20 splits.dev_pairs=10 splits.eval_prompts=20 splits.label_agreement_pairs=20 splits.gsm8k_label_problems=0 gsm8k.enabled=false
```

The small counts keep the live run manageable; the first run still downloads
the configured source data and models and therefore needs internet access. The
generated files are under the git-ignored `data/prompts/` directory:

| File | What to show |
|---|---|
| `train.jsonl` | Training prompts, with the source human-preferred and rejected responses |
| `dev.jsonl` | Separate development prompts |
| `eval.jsonl` | Held-out evaluation prompts |
| `label_agreement.jsonl` | Held-out prompts with human labels for later agreement checks |
| `stats.json` | Split counts and filtering/decontamination statistics |

With these settings the command writes 20 train, 10 dev, 20 eval, and 20
label-agreement prompts, each split balanced across the `helpful-base` and
`harmless-base` subsets. Each JSON record holds the prompt, subset, token count,
and the two human-labeled responses. These counts are a small pipeline check,
**not research results**.

To run the tests in the same environment:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

### Pipeline at a glance

```text
HH-RLHF (+ optional GSM8K)
          |
          v
Prompt preparation and decontamination
          |
          v
Candidate generation --> Judge / panel deliberation
          |                         |
          +----------> Preference pairs
                          |           |
                          |           +--> Reward model + SHAP explanations
                          v
                         DPO fine-tuning
                                |
                                v
                    Win-rate and statistical evaluation
```

### Added evaluator features: reward model and SHAP

The implementation guide calls for an auxiliary reward model and an explanation
of which response features influence its preference predictions. Run this after
prompt preparation:

```powershell
.\.venv\Scripts\python.exe scripts\06_explain_preferences.py --input data/prompts/train.jsonl
```

If `data/pairs/train/multi_panel.jsonl` exists, the script uses those agent-labeled
pairs; otherwise, it uses the prepared HH-RLHF human-labeled pairs in
`data/prompts/train.jsonl` (the report's `label_source` says which, or `mixed:…`).
Pass `--input` explicitly when you want a specific label source.

- **Model:** a pairwise Bradley–Terry reward model, i.e. logistic regression on the
  standardized feature *difference* φ(chosen) − φ(rejected), so it is trained on the
  same pairwise objective it is evaluated on.
- **Features:** named text signals (`log_word_count`, `hedge_count`,
  `refusal_count`, `question_count`, `list_item_count`) plus 8 PCA components of a
  MiniLM sentence embedding (`--embedding-components`, 0 for text-only). PCA is fit
  on training folds only. `embedding_pc_examples` in the report lists the responses
  at each end of every component so the axes can be named.
- **Evaluation:** 5-fold cross-validated pairwise accuracy with a bootstrap 95% CI,
  compared against a "longer response wins" baseline.
- **Outputs:** `outputs/explain/reward_model.json`, `shap_summary.png`, and
  `coefficients.png`.

When the input records carry a `subset` (HH-RLHF does), a model is also fitted per
subset and `subset_coefficients.png` compares their text-feature weights.

| Pairs (HH-RLHF human labels) | n | CV accuracy [95% CI] | "Longer wins" |
|---|---|---|---|
| All, text features only | 2000 | 52.7% [50.5, 54.8] | 51.8% |
| All, text + 8 PCs | 2000 | 56.5% [54.3, 58.7] | 51.8% |
| `helpful-base` | 1000 | 67.2% [64.3, 70.1] | 63.0% |
| `harmless-base` | 1000 | 62.9% [60.0, 65.8] | 40.6% |

The pooled model is weak because the subsets reward opposite things: longer
answers win and refusals lose in `helpful-base`, while shorter answers and refusals
win in `harmless-base`. SHAP and coefficients describe this model, not causal
effects on human preference.

### Label quality: agent judges vs. human labels

`scripts/07_label_agreement.py` reads the `label_agreement` judgements (each is an
HH-RLHF human pair shown to the judges in shuffled order) and reports agreement
with the human label with a bootstrap CI, by subset, by panel confidence
(unanimous vs. split), per judge and round (before vs. after deliberation), and the
rate at which judges pick the first-shown response (position bias). Output:
`outputs/label_agreement/agreement.json`.

### Interactive explorer

`scripts/08_build_explorer.py` turns the real data and outputs into one
self-contained page, `outputs/explorer/index.html`, that opens offline in any
browser. It has five views: an overview with pipeline status and the data funnel;
a label walkthrough showing each prompt's four persona answers and every judge's
round 1 and round 2 scores and reasons; agents vs. humans agreement with every pair
browsable; the reward-model results; and a live scorer where you type two answers
and see which one the text-feature reward model expects people to prefer, and why.

```powershell
.\.venv\Scripts\python.exe scripts\08_build_explorer.py
start outputs\explorer\index.html
```

### What is ready and what remains

- **Demonstrable now:** prompt preparation, saved split files and filtering
  statistics, plus the CPU reward-model and SHAP workflow; the unit tests run
  without network access or API keys.
- **Not included in the smoke test:** agent-generated responses, judge labels,
  DPO training, or win-rate results. Do not present the prompt counts or the
  exploratory reward-model output as evidence for the research hypotheses.
- **Agent labeling:** requires provider API credentials in a local `.env`.
  `python scripts/02_label.py budget` prints the configured call estimate
  without making calls. The `pilot` and `run` commands make API calls and may
  consume provider quota or incur charges.
- **Training and evaluation:** the training dependencies and a compatible GPU
  environment are needed for the full DPO pipeline; see
  `requirements-train.txt` and the project configuration before attempting it.
- **Reproducibility:** configuration is stored under `configs/`; generated
  datasets and outputs are intentionally git-ignored.

### Suggested evaluator presentation (5–7 minutes)

1. **Problem:** human preference labels are costly; the project studies whether
   multi-agent feedback can provide useful labels for aligning small language
   models.
2. **Research questions:** label quality, the roles of candidate diversity and
   judge deliberation, downstream DPO effects, and disagreement-aware training.
3. **Method:** walk through the pipeline diagram and explain that conditions
   are compared using shared prompt splits.
4. **Live demo:** run the small prompt-preparation command, show the split
   counts in `data/prompts/stats.json`, and open one record in `train.jsonl`.
5. **Status and limitations:** distinguish implemented pipeline stages from
   work not run in the demo; explain API-key and GPU requirements.
6. **Explainability demo:** run the reward-model command and show the
   cross-validated accuracy and CI against the length baseline, then the SHAP and
   coefficient plots.
7. **Next steps:** generate and judge a larger labeled pilot, manually inspect
   the preference pairs, then run training and evaluation in a GPU environment.
