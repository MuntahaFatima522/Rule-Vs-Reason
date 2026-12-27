"""Paired three-model ABM experiment with Runner, Analyst, and Reporter agents.

Lightweight Python multi-agent workflow comparing deterministic rule-based policies
against local Ollama LLM-assisted policies under matched random seeds across three
classic ABM families: Schelling segregation, Wolf-Sheep predation, and
bounded-confidence opinion dynamics.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import time
import urllib.request
from pathlib import Path

try:
    from scipy import stats as scipy_stats
except ImportError:
    scipy_stats = None

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ("schelling", "wolf_sheep", "bounded_confidence")
DEFAULT_TEMPERATURE = 0
DEFAULT_NUM_PREDICT = 64
BOOTSTRAP_RESAMPLES = 5000
BOOTSTRAP_SEED = 2024


def llm_actions(
    model: str,
    cases: list[str],
    actions: list[str],
    fallback: list[str],
    temperature: float = DEFAULT_TEMPERATURE,
    num_predict: int = DEFAULT_NUM_PREDICT,
) -> tuple[list[str], int, int, float]:
    """Query the local Ollama /api/generate endpoint for batched agent actions."""
    prompt = (
        "You are deciding actions for agents in an agent-based simulation. "
        "Choose only from the allowed actions. "
        "Return one action per numbered case, comma-separated, with no explanations.\n"
        f"Allowed actions: {', '.join(actions)}\n"
        + "\n".join(f"{i + 1}. {case}" for i, case in enumerate(cases))
    )
    start = time.perf_counter()
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    elapsed = time.perf_counter() - start
    output = result.get("response", "")
    found = re.findall(
        r"\b(" + "|".join(re.escape(a) for a in actions) + r")\b", output.upper()
    )
    out: list[str] = []
    invalid = 0
    for i in range(len(cases)):
        if i < len(found):
            out.append(found[i])
        else:
            out.append(fallback[i])
            invalid += 1
    token_proxy = len(prompt.split()) + len(output.split())
    return out, invalid, token_proxy, elapsed


def schelling(
    seed: int,
    candidate: bool = False,
    model: str = "llama3.2:1b",
    size: int = 6,
    population: int = 18,
) -> dict[str, float | int]:
    """Compact one-tick Schelling segregation model (6x6 grid, 18 agents, 30% threshold)."""
    rng = random.Random(seed)
    cells = [(x, y) for y in range(size) for x in range(size)]
    rng.shuffle(cells)
    grid = [[0] * size for _ in range(size)]
    agents = []
    for i in range(population):
        x, y = cells[i]
        g = 1 + i % 2
        grid[y][x] = g
        agents.append((i, g, x, y))

    cases: list[str] = []
    fallback: list[str] = []
    for i, g, x, y in agents:
        ns = [
            grid[yy][xx]
            for yy in range(max(0, y - 1), min(size, y + 2))
            for xx in range(max(0, x - 1), min(size, x + 2))
            if (xx, yy) != (x, y) and grid[yy][xx]
        ]
        same = sum(v == g for v in ns)
        total = len(ns)
        stay = total == 0 or same / total >= 0.30
        cases.append(
            f"Schelling agent {i}: group {'red' if g == 1 else 'blue'}, "
            f"{same} of {total} occupied neighbors same group"
        )
        fallback.append("STAY" if stay else "MOVE")

    invalid = 0
    tokens = 0
    llm_time = 0.0
    if candidate:
        choices, invalid, tokens, llm_time = llm_actions(
            model, cases, ["STAY", "MOVE"], fallback
        )
    else:
        choices = fallback

    # Replay the shared initial state and apply each action once in agent order.
    rng = random.Random(seed)
    cells = [(x, y) for y in range(size) for x in range(size)]
    rng.shuffle(cells)
    positions = [cells[i] for i in range(population)]
    grid2 = [[0] * size for _ in range(size)]
    for i, (x, y) in enumerate(positions):
        grid2[y][x] = 1 + i % 2

    ratios: list[float] = []
    happy = 0
    for i, (x, y) in enumerate(positions):
        if choices[i] == "MOVE":
            vac = [
                (xx, yy)
                for yy in range(size)
                for xx in range(size)
                if grid2[yy][xx] == 0
            ]
            if vac:
                nx, ny = rng.choice(vac)
                grid2[y][x] = 0
                grid2[ny][nx] = 1 + i % 2
                positions[i] = (nx, ny)

    for i, (x, y) in enumerate(positions):
        g = 1 + i % 2
        ns = [
            grid2[yy][xx]
            for yy in range(max(0, y - 1), min(size, y + 2))
            for xx in range(max(0, x - 1), min(size, x + 2))
            if (xx, yy) != (x, y) and grid2[yy][xx]
        ]
        if ns:
            rat = sum(z == g for z in ns) / len(ns)
            ratios.append(rat)
            happy += int(rat >= 0.30)

    return {
        "outcome": happy / population,
        "metric2": statistics.mean(ratios) if ratios else 0.0,
        "invalid": invalid,
        "tokens": tokens,
        "llm_time": llm_time,
        "calls": int(candidate),
    }


def wolf_sheep(
    seed: int, candidate: bool = False, model: str = "llama3.2:1b"
) -> dict[str, float | int]:
    """Compact one-tick Wolf-Sheep predator-prey abstraction (8 sheep, 3 wolves, 5 grass)."""
    rng = random.Random(seed)
    sheep = 8
    wolves = 3
    grass = 5
    cases: list[str] = []
    fallback: list[str] = []
    for i in range(sheep):
        cases.append(
            f"Sheep agent {i}: grass availability {grass}, sheep {sheep}, "
            f"wolves {wolves}; choose FORAGE or HIDE"
        )
        fallback.append("FORAGE" if grass > 0 and rng.random() < 0.80 else "HIDE")
    for i in range(wolves):
        cases.append(
            f"Wolf agent {i}: nearby sheep {sheep}, energy 3; choose HUNT or REST"
        )
        fallback.append("HUNT" if sheep > 0 else "REST")

    invalid = 0
    tokens = 0
    llm_time = 0.0
    if candidate:
        choices, invalid, tokens, llm_time = llm_actions(
            model, cases, ["FORAGE", "HIDE", "HUNT", "REST"], fallback
        )
    else:
        choices = fallback

    forage = choices[:sheep].count("FORAGE")
    hunts = choices[sheep:].count("HUNT")
    grass = max(0, grass - forage)
    sheep = max(0, sheep - min(sheep, hunts))
    sheep = min(20, sheep + sum(rng.random() < 0.25 for _ in range(sheep)))
    wolves = max(0, wolves - (0 if hunts else 1))
    wolves = min(10, wolves + (1 if hunts >= 2 and sheep > 0 else 0))
    return {
        "outcome": float(sheep),
        "metric2": float(wolves),
        "metric3": float(grass),
        "invalid": invalid,
        "tokens": tokens,
        "llm_time": llm_time,
        "calls": int(candidate),
    }


def bounded_confidence(
    seed: int, candidate: bool = False, model: str = "llama3.2:1b"
) -> dict[str, float | int]:
    """Compact one-batch Deffuant bounded-confidence model (10 agents, 5 pairs, eps=0.25, mu=0.5)."""
    rng = random.Random(seed)
    opinions = [rng.random() for _ in range(10)]
    epsilon = 0.25
    mu = 0.5
    pairs = [(i, (i + 1) % len(opinions)) for i in range(0, len(opinions), 2)]
    cases: list[str] = []
    fallback: list[str] = []
    for i, j in pairs:
        close = abs(opinions[i] - opinions[j]) <= epsilon
        cases.append(
            f"Opinion agents {i},{j}: beliefs {opinions[i]:.3f} and {opinions[j]:.3f}; "
            f"distance {abs(opinions[i] - opinions[j]):.3f}; confidence threshold {epsilon}; "
            "choose UPDATE or IGNORE"
        )
        fallback.append("UPDATE" if close else "IGNORE")

    invalid = 0
    tokens = 0
    llm_time = 0.0
    if candidate:
        choices, invalid, tokens, llm_time = llm_actions(
            model, cases, ["UPDATE", "IGNORE"], fallback
        )
    else:
        choices = fallback

    for (i, j), choice in zip(pairs, choices):
        if choice == "UPDATE":
            a, b = opinions[i], opinions[j]
            opinions[i] = a + mu * (b - a)
            opinions[j] = b + mu * (a - b)
    mean = statistics.mean(opinions)
    var = statistics.pvariance(opinions)
    clusters = len(set(round(x, 1) for x in opinions))
    return {
        "outcome": var,
        "metric2": float(clusters),
        "metric3": mean,
        "invalid": invalid,
        "tokens": tokens,
        "llm_time": llm_time,
        "calls": int(candidate),
    }


SIM = {
    "schelling": schelling,
    "wolf_sheep": wolf_sheep,
    "bounded_confidence": bounded_confidence,
}
METRIC = {
    "schelling": "happy_ratio",
    "wolf_sheep": "sheep_population",
    "bounded_confidence": "opinion_variance",
}
SECONDARY_LABELS = {
    "schelling": ("same_neighbor_ratio", None),
    "wolf_sheep": ("wolf_count", "grass_count"),
    "bounded_confidence": ("distinct_clusters_0.1", "mean_opinion"),
}
CASES_PER_SEED = {"schelling": 18, "wolf_sheep": 11, "bounded_confidence": 5}


class RunnerAgent:
    """Specialized agent responsible for executing paired rule and LLM simulations."""

    role = "Runner"
    goal = "Execute paired rule-based and LLM-assisted ABM simulations under identical random seeds."
    backstory = (
        "Simulation engineer ensuring identical environment initialization, parameter "
        "fidelity, and transparent parse-fallback logging across model families."
    )
    task = "Run 30 paired seeds across Schelling, Wolf-Sheep, and Bounded-Confidence models and store run-level records."
    tools = ["Python ABM Simulator", "Local Ollama REST API", "Regex Decision Parser + Rule Fallback"]

    def run(self, seeds: range, backend: str, model: str) -> list[dict]:
        rows: list[dict] = []
        for problem, fn in SIM.items():
            for seed in seeds:
                for variant in ("control", "candidate"):
                    t0 = time.perf_counter()
                    result = fn(seed, variant == "candidate" and backend == "ollama", model)
                    elapsed = time.perf_counter() - t0
                    rows.append(
                        {
                            "problem": problem,
                            "seed": seed,
                            "variant": variant,
                            "metric": METRIC[problem],
                            **result,
                            "runtime_seconds": elapsed,
                        }
                    )
        return rows


class AnalystAgent:
    """Specialized deterministic agent responsible for statistical validation and cost accounting."""

    role = "Analyst"
    goal = "Compute deterministic paired statistics, effect sizes, significance tests, and cost/reliability metrics."
    backstory = (
        "Quantitative validator that computes every statistic deterministically in Python/SciPy "
        "so no LLM arithmetic hallucination contaminates experimental claims."
    )
    task = "Aggregate run-level CSV records into paired differences, bootstrap CIs, KS/Wilcoxon/t tests, and cost ratios."
    tools = ["Python Statistics", "SciPy Hypothesis Tests (KS, Wilcoxon, Paired t)", "Percentile Bootstrap"]

    def analyze(self, rows: list[dict]) -> dict:
        summary: dict[str, dict] = {}
        for problem in SIM:
            c = [r for r in rows if r["problem"] == problem and r["variant"] == "control"]
            l = [r for r in rows if r["problem"] == problem and r["variant"] == "candidate"]
            c.sort(key=lambda r: int(r["seed"]))
            l.sort(key=lambda r: int(r["seed"]))

            cv = [float(r["outcome"]) for r in c]
            lv = [float(r["outcome"]) for r in l]
            diff = [b - a for a, b in zip(cv, lv)]

            rng = random.Random(BOOTSTRAP_SEED)
            boot = sorted(
                statistics.mean(rng.choices(diff, k=len(diff)))
                for _ in range(BOOTSTRAP_RESAMPLES)
            )
            ctrl_sd = statistics.stdev(cv) if len(cv) > 1 else 0.0
            cand_sd = statistics.stdev(lv) if len(lv) > 1 else 0.0
            diff_sd = statistics.stdev(diff) if len(diff) > 1 else 0.0
            mean_diff = statistics.mean(diff)

            ctrl_rt = statistics.mean(float(r["runtime_seconds"]) for r in c)
            cand_rt = statistics.mean(float(r["runtime_seconds"]) for r in l)
            slowdown = cand_rt / ctrl_rt if ctrl_rt > 0 else 0.0

            inv_list = [int(r["invalid"]) for r in l]
            total_invalid = sum(inv_list)
            total_cases = len(l) * CASES_PER_SEED[problem]
            valid_rate = (total_cases - total_invalid) / total_cases if total_cases else 1.0

            entry: dict = {
                "n_paired_seeds": len(c),
                "metric": METRIC[problem],
                "control_mean": statistics.mean(cv),
                "control_sd": ctrl_sd,
                "control_median": statistics.median(cv),
                "candidate_mean": statistics.mean(lv),
                "candidate_sd": cand_sd,
                "candidate_median": statistics.median(lv),
                "paired_difference_candidate_minus_control": mean_diff,
                "paired_difference_sd": diff_sd,
                "paired_bootstrap_ci95": [boot[124], boot[4874]],
                "cohens_dz": (mean_diff / diff_sd) if diff_sd > 0 else 0.0,
                "glass_delta": (mean_diff / ctrl_sd) if ctrl_sd > 0 else 0.0,
                "direction_counts": {
                    "candidate_greater": sum(d > 0 for d in diff),
                    "equal": sum(d == 0 for d in diff),
                    "candidate_less": sum(d < 0 for d in diff),
                },
                "control_runtime_mean_s": ctrl_rt,
                "candidate_runtime_mean_s": cand_rt,
                "runtime_slowdown_factor": slowdown,
                "llm_calls": sum(int(r["calls"]) for r in l),
                "invalid_actions": total_invalid,
                "decision_cases": total_cases,
                "valid_action_rate": valid_rate,
                "seeds_with_fallback": sum(x > 0 for x in inv_list),
                "token_proxy": sum(int(r["tokens"]) for r in l),
            }

            if scipy_stats is not None and len(cv) > 1:
                ks = scipy_stats.ks_2samp(cv, lv)
                entry["ks_statistic"] = float(ks.statistic)
                entry["ks_pvalue"] = float(ks.pvalue)
                if any(d != 0 for d in diff):
                    t_res = scipy_stats.ttest_rel(lv, cv)
                    w_res = scipy_stats.wilcoxon(diff)
                    entry["paired_t_statistic"] = float(t_res.statistic)
                    entry["paired_t_pvalue"] = float(t_res.pvalue)
                    entry["wilcoxon_statistic"] = float(w_res.statistic)
                    entry["wilcoxon_pvalue"] = float(w_res.pvalue)

            # Secondary metrics recorded in runs.csv
            m2_name, m3_name = SECONDARY_LABELS[problem]
            m2c = [float(r["metric2"]) for r in c]
            m2l = [float(r["metric2"]) for r in l]
            entry["secondary_metrics"] = {
                m2_name: {
                    "control_mean": statistics.mean(m2c),
                    "control_sd": statistics.stdev(m2c) if len(m2c) > 1 else 0.0,
                    "candidate_mean": statistics.mean(m2l),
                    "candidate_sd": statistics.stdev(m2l) if len(m2l) > 1 else 0.0,
                    "paired_difference": statistics.mean(b - a for a, b in zip(m2c, m2l)),
                }
            }
            if m3_name is not None:
                m3c = [float(r["metric3"]) for r in c]
                m3l = [float(r["metric3"]) for r in l]
                entry["secondary_metrics"][m3_name] = {
                    "control_mean": statistics.mean(m3c),
                    "control_sd": statistics.stdev(m3c) if len(m3c) > 1 else 0.0,
                    "candidate_mean": statistics.mean(m3l),
                    "candidate_sd": statistics.stdev(m3l) if len(m3l) > 1 else 0.0,
                    "paired_difference": statistics.mean(b - a for a, b in zip(m3c, m3l)),
                }

            # Clean vs fallback sensitivity breakdown when fallbacks exist
            if total_invalid > 0:
                clean_i = [i for i, x in enumerate(inv_list) if x == 0]
                fb_i = [i for i, x in enumerate(inv_list) if x > 0]
                entry["fallback_sensitivity"] = {
                    "clean_seeds": len(clean_i),
                    "clean_control_mean": statistics.mean(cv[i] for i in clean_i),
                    "clean_candidate_mean": statistics.mean(lv[i] for i in clean_i),
                    "clean_paired_diff": statistics.mean(diff[i] for i in clean_i),
                    "fallback_seeds": len(fb_i),
                    "fallback_control_mean": statistics.mean(cv[i] for i in fb_i),
                    "fallback_candidate_mean": statistics.mean(lv[i] for i in fb_i),
                    "fallback_paired_diff": statistics.mean(diff[i] for i in fb_i),
                }

            summary[problem] = entry
        return summary


class ReporterAgent:
    """Specialized deterministic module responsible for rendering reports from verified statistics."""

    role = "Reporter"
    goal = "Generate clear, auditable text summaries, tables, and visual artifacts strictly from Analyst outputs."
    task = "Produce report.txt and supply verified metrics to the figure and summary table generators."
    tools = ["Deterministic Report Formatter", "Matplotlib Figure Builder"]

    LABELS = {
        "schelling": "1. SCHELLING SEGREGATION",
        "wolf_sheep": "2. WOLF-SHEEP PREDATION",
        "bounded_confidence": "3. BOUNDED-CONFIDENCE OPINION",
    }

    def render(self, stats: dict, backend: str, model: str = "llama3.2:1b") -> str:
        sep = "=" * 72
        sub = "-" * 72
        lines = [
            sep,
            "  FINAL EVALUATION REPORT",
            sep,
            "",
        ]
        for p, s in stats.items():
            title = self.LABELS.get(p, p.upper())
            ci_lo, ci_hi = s["paired_bootstrap_ci95"]
            inv = s["invalid_actions"]
            cases = s["decision_cases"]
            inv_pct = (inv / cases * 100.0) if cases else 0.0
            fb_seeds = s.get("seeds_with_fallback", 0)
            n = s["n_paired_seeds"]
            ctrl_ms = s["control_runtime_mean_s"] * 1000.0
            cand_s = s["candidate_runtime_mean_s"]
            slowdown = s.get("runtime_slowdown_factor", 0.0)

            lines.append(f"  {title}  (Metric: {s['metric']} | n = {n} paired seeds)")
            lines.append(
                f"     Rule Control   : {s['control_mean']:.4f}  (SD = {s['control_sd']:.4f})"
            )
            lines.append(
                f"     LLM Candidate  : {s['candidate_mean']:.4f}  (SD = {s['candidate_sd']:.4f})"
            )
            lines.append(
                f"     Paired Diff    : {s['paired_difference_candidate_minus_control']:+.4f}"
                f"  |  95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]"
            )
            lines.append(
                f"     Effect Size    : Cohen dz = {s['cohens_dz']:+.2f}"
                f"  |  Glass Delta = {s['glass_delta']:+.2f}"
            )
            if "ks_statistic" in s and "wilcoxon_pvalue" in s:
                lines.append(
                    f"     Tests          : KS D = {s['ks_statistic']:.3f} (p = {s['ks_pvalue']:.2e})"
                    f" | Wilcoxon p = {s['wilcoxon_pvalue']:.2e}"
                )
            lines.append(
                f"     Parse Fallback : {inv} / {cases} actions ({inv_pct:.1f}%, across {fb_seeds}/{n} seeds)"
            )
            lines.append(
                f"     Runtime        : {ctrl_ms:.3f} ms (rule) vs. {cand_s:.3f} s (LLM)"
                f"  [{slowdown:,.0f}x slower]"
            )
            if p == "wolf_sheep" and backend == "ollama":
                lines.append(
                    "     Note           : Seed-invariant prompt at temp=0 -> 1 fixed LLM policy"
                )
                lines.append(
                    "                      (dz/p reflect env. randomness, not 30 LLM samples)"
                )
            lines.append("")

        lines.extend(
            [
                sub,
                f"  Workflow Note: Backend={backend} ({model}). Compact one-tick paired",
                "  comparisons; exploratory workflow pilot, not canonical equivalence.",
                sep,
            ]
        )
        return "\n".join(lines)


def _print_step(step_num: int, title: str, role_desc: str, task: str, tools: list[str]) -> None:
    sub = "-" * 72
    print(f"\n{sub}")
    print(f"  [STEP {step_num}/3] {title}  (Role: {role_desc})")
    print(sub)
    print(f"  Task    : {task}")
    print(f"  Tools   : {', '.join(tools)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Rule vs. Reason paired ABM evaluation workflow")
    ap.add_argument("--backend", choices=["rule", "ollama"], default="rule")
    ap.add_argument("--model", default="llama3.2:1b")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument(
        "--analyze-only",
        action="store_true",
        help="Re-run Analyst and Reporter on existing results/runs.csv without overwriting run records.",
    )
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    runs_path = RESULTS / "runs.csv"
    cfg_path = RESULTS / "config.json"

    if args.analyze_only:
        existing_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        backend = existing_cfg.get("backend", args.backend)
        model = existing_cfg.get("model", args.model)
        seeds = existing_cfg.get("seeds", args.seeds)
        seed_start = existing_cfg.get("seed_start", args.seed_start)
    else:
        backend = args.backend
        model = args.model
        seeds = args.seeds
        seed_start = args.seed_start

    sep = "=" * 72
    print(f"\n{sep}")
    print("  RULE VS. REASON  |  Sequential Multi-Agent ABM Evaluation Workflow")
    print(sep)
    print(f"  Backend : {backend} (model={model}, temperature={DEFAULT_TEMPERATURE}, num_predict={DEFAULT_NUM_PREDICT})")
    print(f"  Seeds   : {seed_start}..{seed_start + seeds - 1} ({seeds} paired seeds/model; {seeds * 6} total runs)")
    mode_str = "Re-analyzing saved runs.csv (--analyze-only)" if args.analyze_only else "Live paired execution"
    print(f"  Mode    : {mode_str}")

    # Step 1: Runner Module
    _print_step(
        1,
        "RUNNER MODULE",
        "Simulation Execution",
        f"Run {seeds} paired seeds x 2 conditions x 3 ABMs ({seeds * 6} runs)",
        RunnerAgent.tools,
    )
    if args.analyze_only:
        with runs_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"  Status  : Loaded {len(rows)} recorded runs from Agent/results/runs.csv")
    else:
        rows = RunnerAgent().run(range(seed_start, seed_start + seeds), backend, model)
        with runs_path.open("w", newline="", encoding="utf-8") as f:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"  Status  : Completed {len(rows)} runs -> saved Agent/results/runs.csv")
    print("  Handoff : Passing run records -> Analyst Module")

    # Step 2: Analyst Module
    _print_step(
        2,
        "ANALYST MODULE",
        "Deterministic Statistical Analysis",
        "Compute paired diffs, 95% bootstrap CIs, KS/Wilcoxon, dz, and costs",
        AnalystAgent.tools,
    )
    stats = AnalystAgent().analyze(rows)
    (RESULTS / "analysis.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("  Status  : Analyzed 3 ABM families deterministically (zero LLM math)")
    print("            Saved -> Agent/results/analysis.json")
    print("  Handoff : Passing verified statistics -> Reporter Module")

    # Step 3: Reporter Module
    _print_step(
        3,
        "REPORTER MODULE",
        "Evidence-Bound Reporting",
        "Render formatted summary report strictly from analysis.json",
        ReporterAgent.tools,
    )
    report = ReporterAgent().render(stats, backend, model)

    cfg = {
        "backend": backend,
        "model": model,
        "seeds": seeds,
        "seed_start": seed_start,
        "models": list(SIM),
        "design": "paired seeds; one tick/interaction batch per seed; compact Python ABM implementations",
        "temperature": DEFAULT_TEMPERATURE,
        "num_predict": DEFAULT_NUM_PREDICT,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "agent_roles": [
            {
                "role": cls.role,
                "goal": cls.goal,
                "task": cls.task,
                "tools": cls.tools,
            }
            for cls in (RunnerAgent, AnalystAgent, ReporterAgent)
        ],
    }
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (RESULTS / "report.txt").write_text(report + "\n", encoding="utf-8")
    print("  Status  : Saved -> Agent/results/report.txt & Agent/results/config.json\n")
    print(report)
    print()


if __name__ == "__main__":
    main()
