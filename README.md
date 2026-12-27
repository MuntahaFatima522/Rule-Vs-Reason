# Rule vs. Reason

**A Paired Multi-Agent Evaluation of Rule-Based and LLM-Driven Agents Across Three Classic Agent-Based Models**

This repository contains the runnable Python implementation, recorded 30-seed experimental dataset, statistical validation suite, and 300-DPI figures for **Rule vs. Reason**. It compares deterministic rule-based policies against a local Ollama LLM (`llama3.2:1b`, `temperature = 0`, `num_predict = 64`) under matched random seeds across three classic ABM families:

- **Schelling Segregation (Spatial):** 18 agents (two groups) on a 6 × 6 grid, 30% Moore-neighborhood similarity threshold, one update tick (`STAY` / `MOVE`).
- **Wolf–Sheep Predation (Ecological):** Compact predator–prey abstraction with 8 sheep, 3 wolves, and 5 grass patches, one update tick (`FORAGE` / `HIDE`, `HUNT` / `REST`).
- **Bounded-Confidence Opinion Dynamics (Social):** 10 continuous opinions in `[0, 1]`, 5 fixed adjacent pairs, confidence threshold ε = 0.25, compromise μ = 0.50, one interaction batch (`UPDATE` / `IGNORE`).

---

## System Architecture

The workflow follows a centralized sequential architecture composed of three deterministic Python modules—**Runner**, **Analyst**, and **Reporter**—so the LLM operates strictly inside the simulation decision step while all statistical computations and reporting remain deterministic and auditable.

![System Architecture](Agent/figures/architecture.png)

---

## Repository Structure

```text
Rule-vs-Reason/
├── Agent/
│   ├── abm_agent.py            # ABM environments, Ollama client, regex parser & Runner/Analyst/Reporter modules
│   ├── make_figures.py         # 300-DPI Matplotlib experimental result plot generator
│   ├── figures/                # System architecture diagram (Draw.io export) & generated result plots
│   └── results/
│       ├── runs.csv            # 180 recorded run-level rows (30 seeds x 2 conditions x 3 ABMs)
│       ├── analysis.json       # Deterministic statistical summaries, tests, effect sizes & cost metrics
│       ├── config.json         # Experiment configuration & reproducibility manifest
│       └── report.txt          # Formatted text summary report
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

---

## Setup

### 1. Python Environment (Python 3.10+)
```powershell
pip install -r requirements.txt
```

### 2. Local LLM Backend (Optional — only required for live Ollama runs)
Install [Ollama](https://ollama.com/), ensure the service is running, and pull the local model:
```powershell
ollama pull llama3.2:1b
```

---

## Usage

Run all commands from the repository root (`Rule-vs-Reason/`):

```powershell
# 1. Re-analyze the recorded 30-seed dataset (fast, deterministic, does not require Ollama)
python Agent/abm_agent.py --analyze-only

# 2. Run a deterministic rule-only sanity check (no Ollama required)
python Agent/abm_agent.py --backend rule --seeds 30

# 3. Run the full paired Rule vs. Local Ollama LLM experiment (30 seeds x 3 models = 180 runs)
python Agent/abm_agent.py --backend ollama --model llama3.2:1b --seeds 30

# 4. Regenerate all 300-DPI experimental result plots from Agent/results/
python Agent/make_figures.py
```

---

## Recorded 30-Seed Summary (`ollama` / `llama3.2:1b`, `temperature = 0`)

| ABM Family | Primary Metric | Rule Mean (SD) | LLM Mean (SD) | Paired Diff [95% Bootstrap CI] | Cohen's *dz* | Wilcoxon *p* | Parse Fallback | Mean LLM Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Schelling** | Happy-agent ratio | `0.8759 (0.0986)` | `0.7241 (0.1125)` | `-0.1519 [-0.1926, -0.1130]` | `-1.34` | `4.75e-06` | `67/540 (12.4%)` | `4.482 s` |
| **Wolf–Sheep*** | Sheep count | `6.40 (0.81)` | `10.20 (1.32)` | `+3.80 [+3.53, +4.07]` | `+4.99` | `1.17e-06` | `0/330 (0.0%)` | `4.190 s` |
| **Bounded Confidence** | Opinion variance | `0.0727 (0.0283)` | `0.0575 (0.0234)` | `-0.0151 [-0.0223, -0.0095]` | `-0.84` | `1.11e-05` | `0/150 (0.0%)` | `4.632 s` |

\* *Note on Wolf–Sheep:* Because the aggregate prompt is invariant across seeds under greedy decoding (`temperature = 0`), all 30 paired runs evaluate a single fixed LLM decision profile (all wolves `REST`, 4 of 8 sheep `FORAGE`) against stochastic environmental/reproduction draws rather than 30 independent LLM decision profiles.

---

## Reproducibility & Scope Notes

- All statistics in `Agent/results/analysis.json` and `Agent/results/report.txt` are computed deterministically from `Agent/results/runs.csv` (5,000-resample percentile bootstrap, seed `2024`; SciPy two-sample KS, paired Wilcoxon, and paired *t* tests).
- Unparseable or truncated LLM action tokens trigger an explicit rule fallback that is logged and counted in `invalid`; Ollama connection errors halt execution immediately.
- These compact one-tick implementations are exploratory workflow pilots designed to isolate micro-level decision substitution rather than canonical long-horizon replications.
