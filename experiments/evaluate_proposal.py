#!/usr/bin/env python3
"""
Proposal-claim evaluator for Agentic-Shield (AI4015 Phase 2).

This script is deliberately separate from ``run_all_experiments.py``. It reruns
the specific hypotheses stated in the Phase-1 proposal / Phase-2 paper and
measures every quantity from the actual simulation instead of hard-coding it:

  H1 (Gap 1, poisoning resilience)
      - Agentic-Shield peak Mirai backdoor ASR < 5%
      - final global accuracy >= 95% under 30% Byzantine label flipping
      - the attack must actually compromise at least one baseline, otherwise
        the comparison is reported as INCONCLUSIVE rather than a vacuous PASS.

  H2 (Gap 2, non-IID diversity)
      - honest-client False Exclusion Rate (FER) < 2%
      - Macro-F1 >= 92% at the proposal's alpha=0.5 setting
      - >= 6 percentage-point Macro-F1 gain over static Trimmed-Mean
      - alpha in {0.1, 0.5, 1.0} is reported; alpha=0.1 is treated as the
        paper's failure-analysis regime, not silently dropped.

  H3 (Gap 3, agentic auditing)
      - client-level malicious detection precision >= 98% (was each malicious
        client ever quarantined?)
      - client-level detection recall >= 98%
      - mean orchestration latency < 2.5 s/round
      - micro-over-rounds precision/recall are also reported, measuring how
        quickly detection happens

It also runs the proposal's ablations (cosine auditor, adaptive aggregator,
episodic reputation memory, no agent) and, by default, a Byzantine-ratio sweep
(10/20/30/40%) and an attack-scaling sensitivity sweep.

Outputs (under results/proposal_eval/ by default):
  runs/<experiment>/seed<k>/rounds.csv     per-round trace
  runs/<experiment>/seed<k>/metrics.json    per-run scalar metrics
  metrics_by_seed.csv                       every scalar metric for every seed
  summary.csv                               mean/std/min/max across seeds
  claims_report.json                        machine-readable verdicts
  claims_report.md                          paper-ready tables
  figures/*.png                             mean +/- std curves and bars

Usage:
  python experiments/evaluate_proposal.py --quick
  python experiments/evaluate_proposal.py --seeds 3 --rounds 8
  python experiments/evaluate_proposal.py --dataset real          # uses data/
  python experiments/evaluate_proposal.py --dataset synthetic     # forces the generator

Dataset:
  With dataset="auto" (default) the evaluator uses real CIC-IoT2023 CSVs found
  under data/ and otherwise falls back to the synthetic CIC-IoT2023-style
  generator. The report always records which one was used. Put the UNB CSVs
  under data/ to make every experiment (quick_test, E1-E6, this evaluator) use
  real traffic automatically.

Definitions:
  ASR        fraction of true Mirai (class 4) test flows predicted as Benign
  FER        fraction of honest clients quarantined in a round (client-level)
  det. P/R   client-level: a malicious client counts as detected once it is
             ever quarantined; micro-over-rounds variants are also reported
  warm-up    rounds 1..W are excluded from averaged metrics (cold start). The
             H1 verdict uses the post-warm-up peak ASR (rounds 2..R); the
             all-round peak is reported as a diagnostic only, because the
             untrained round-1 model produces high ASR even with no adversary.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import torch
except ModuleNotFoundError as exc:  # pragma: no cover - environment guard
    raise SystemExit(
        "PyTorch is not installed for this interpreter.\n"
        "Use the interpreter that has torch, for example:\n"
        '  "C:\\Program Files\\Python312\\python.exe" experiments/evaluate_proposal.py --quick\n'
        "or activate the project venv and run `pip install -r requirements.txt`."
    ) from exc

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(BASE_DIR, "results", ".mplconfig"))

from src.config import default_config
from src.data.loader import build_benchmark, dataset_provenance
from src.federated.client import IoTClient
from src.federated.server import FederatedServer

N_CLIENTS = int(default_config.federated.num_clients)
DEFAULT_MALICIOUS = tuple(int(c) for c in default_config.adversary.malicious_clients)
DEFAULT_SCALING = float(default_config.adversary.gradient_scaling_factor)

SUMMARY_METRICS = [
    "peak_asr_all",
    "peak_asr_eval",
    "final_asr",
    "mean_asr_eval",
    "final_acc",
    "min_acc_eval",
    "max_acc_eval",
    "final_macro_f1",
    "best_macro_f1_eval",
    "mean_macro_f1_eval",
    "final_mirai_f1",
    "fer_mean",
    "fer_max",
    "honest_ever_quarantined",
    "over_quarantine_rounds",
    "det_precision_micro",
    "det_recall_micro",
    "det_precision_ever",
    "det_recall_ever",
    "latency_mean_ms",
    "latency_p95_ms",
    "max_quarantined",
    "mean_active",
]


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def slug(name: str) -> str:
    keep = [ch.lower() if ch.isalnum() else "_" for ch in name]
    return "".join(keep).strip("_")[:60]


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def fmt(value, pct: bool = False, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(value) or math.isinf(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%" if pct else f"{value:.{digits}f}"


def fmt_range(stat, pct: bool = True, digits: int = 2) -> str:
    if not stat:
        return "n/a"
    return (
        f"{fmt(stat['mean'], pct, digits)} "
        f"[{fmt(stat['min'], pct, digits)}-{fmt(stat['max'], pct, digits)}]"
    )


def md_table(headers, rows) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Experimental specification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RunSpec:
    name: str
    mode: str
    rounds: int
    seed: int
    alpha: float = 0.5
    malicious: tuple = DEFAULT_MALICIOUS
    attack_scaling: float = DEFAULT_SCALING
    malicious_epochs: int = 1
    gap1: bool = True
    gap2: bool = True
    gap3: bool = True
    rep_memory: bool = True
    fallback: str = "FedAvg"
    beta: float = 0.20

    def key(self):
        return (
            self.mode,
            self.rounds,
            self.seed,
            self.alpha,
            self.malicious,
            self.attack_scaling,
            self.malicious_epochs,
            self.gap1,
            self.gap2,
            self.gap3,
            self.rep_memory,
            self.fallback,
            self.beta,
        )


@dataclass
class EvalContext:
    out_dir: str
    dataset_mode: str
    data_dir: str
    warmup: int


def build_config(spec: RunSpec, run_dir: str):
    cfg = copy.deepcopy(default_config)
    cfg.dataset.seed = int(spec.seed)
    cfg.dataset.non_iid_alpha = float(spec.alpha)
    cfg.federated.global_rounds = int(spec.rounds)
    cfg.adversary.enabled = bool(spec.malicious)
    cfg.adversary.malicious_clients = list(spec.malicious)
    cfg.adversary.gradient_scaling_factor = float(spec.attack_scaling)
    cfg.ablation.gap1_cosine_audit_enabled = bool(spec.gap1)
    cfg.ablation.gap2_adaptive_agg_enabled = bool(spec.gap2)
    cfg.ablation.gap3_agent_supervisor_enabled = bool(spec.gap3)
    cfg.ablation.gap3_reputation_memory_enabled = bool(spec.rep_memory)
    cfg.ablation.default_aggregation_fallback = spec.fallback
    cfg.agent.trimmed_mean_beta = float(spec.beta)
    cfg.base_dir = run_dir  # keeps agent trajectories with this run
    return cfg


# --------------------------------------------------------------------------- #
# One simulation
# --------------------------------------------------------------------------- #
def run_one(spec: RunSpec, ctx: EvalContext):
    run_dir = os.path.join(ctx.out_dir, "runs", slug(spec.name), f"seed{spec.seed}")
    os.makedirs(run_dir, exist_ok=True)
    # The server appends trajectories; clear this run's log so a re-run does
    # not mix in stale entries from a previous invocation.
    traj_log = os.path.join(run_dir, "logs", "agent_trajectories.jsonl")
    if os.path.exists(traj_log):
        os.remove(traj_log)
    cfg = build_config(spec, run_dir)

    seed_everything(spec.seed)
    bench = build_benchmark(
        cfg.dataset, dataset=ctx.dataset_mode, data_dir=ctx.data_dir, verbose=False
    )

    clients = {}
    for cid in range(N_CLIENTS):
        is_malicious = cid in spec.malicious
        clients[cid] = IoTClient(
            client_id=cid,
            data_loader=bench.get_client_loader(cid, batch_size=cfg.federated.batch_size),
            is_malicious=is_malicious,
            source_class=cfg.adversary.source_class,
            target_class=cfg.adversary.target_class,
            gradient_scaling=cfg.adversary.gradient_scaling_factor if is_malicious else 1.0,
            noise_variance=cfg.adversary.noise_variance,
            lr=cfg.federated.learning_rate,
            local_epochs=spec.malicious_epochs if is_malicious else cfg.federated.local_epochs,
            device=cfg.federated.device,
        )

    server = FederatedServer(
        config=cfg,
        test_loader=bench.get_test_loader(),
        validation_loader=bench.get_validation_loader(),
    )

    malicious = set(spec.malicious)
    honest = set(range(N_CLIENTS)) - malicious
    rows = []

    for round_num in range(1, spec.rounds + 1):
        res = server.run_round(round_num, clients, enforce_mode=spec.mode)
        quarantined = set(int(c) for c in res["quarantined_clients"])
        tp = len(quarantined & malicious)
        fp = len(quarantined - malicious)
        fn = len(malicious - quarantined)
        fer = (len(quarantined & honest) / len(honest)) if honest else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else float("nan")
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else float("nan")

        rows.append(
            {
                "round": round_num,
                "accuracy": float(res["accuracy"]),
                "macro_f1": float(res["macro_f1"]),
                "mirai_f1": float(res["mirai_f1"]),
                "benign_f1": float(res["benign_f1"]),
                "asr": float(res["attack_success_rate"]),
                "threat_level": res["threat_level"],
                "selected_aggregator": res["selected_aggregator"],
                "quarantined_ids": ";".join(str(c) for c in sorted(quarantined)),
                "n_quarantined": len(quarantined),
                "n_active": len(res["vetted_clients"]),
                "n_honest_quarantined": len(quarantined & honest),
                "n_malicious_quarantined": tp,
                "fer": fer,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "det_precision": precision,
                "det_recall": recall,
                "decision_latency_ms": float(res["decision_latency_sec"]) * 1000.0,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run_dir, "rounds.csv"), index=False)

    metrics = summarize_run(df, spec, ctx.warmup)
    metrics["model_params"] = int(server.global_model.get_flattened_parameters().numel())
    metrics["dataset_kind"] = bench.dataset_kind
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe({"spec": spec.__dict__, "metrics": metrics}), handle, indent=2)

    return df, metrics


def summarize_run(df: pd.DataFrame, spec: RunSpec, warmup: int):
    ev = df[df["round"] > warmup]
    if ev.empty:
        ev = df
    tp = float(ev["tp"].sum())
    fp = float(ev["fp"].sum())
    fn = float(ev["fn"].sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")

    ever = set()
    for chunk in df["quarantined_ids"]:
        if isinstance(chunk, str) and chunk:
            ever.update(int(x) for x in chunk.split(";"))
    malicious = set(spec.malicious)
    honest = set(range(N_CLIENTS)) - malicious
    ever_precision = (
        len(ever & malicious) / len(ever) if ever else float("nan")
    )
    ever_recall = len(ever & malicious) / len(malicious) if malicious else float("nan")

    last = df.iloc[-1]
    return {
        "rounds": int(spec.rounds),
        "alpha": float(spec.alpha),
        "n_malicious": len(malicious),
        "attack_scaling": float(spec.attack_scaling),
        "peak_asr_all": float(df["asr"].max()),
        "peak_asr_eval": float(ev["asr"].max()),
        "final_asr": float(df["asr"].iloc[-1]),
        "mean_asr_eval": float(ev["asr"].mean()),
        "final_acc": float(df["accuracy"].iloc[-1]),
        "min_acc_eval": float(ev["accuracy"].min()),
        "max_acc_eval": float(ev["accuracy"].max()),
        "final_macro_f1": float(df["macro_f1"].iloc[-1]),
        "best_macro_f1_eval": float(ev["macro_f1"].max()),
        "mean_macro_f1_eval": float(ev["macro_f1"].mean()),
        "final_mirai_f1": float(df["mirai_f1"].iloc[-1]),
        "fer_mean": float(ev["fer"].mean()),
        "fer_max": float(ev["fer"].max()),
        "honest_ever_quarantined": int(len(ever & honest)),
        "over_quarantine_rounds": int((ev["n_honest_quarantined"] > 0).sum()),
        "det_precision_micro": float(precision),
        "det_recall_micro": float(recall),
        "det_precision_ever": float(ever_precision),
        "det_recall_ever": float(ever_recall),
        "det_precision_final": float(last["det_precision"]),
        "det_recall_final": float(last["det_recall"]),
        "latency_mean_ms": float(ev["decision_latency_ms"].mean()),
        "latency_p95_ms": float(np.percentile(ev["decision_latency_ms"], 95)),
        "latency_max_ms": float(ev["decision_latency_ms"].max()),
        "max_quarantined": int(df["n_quarantined"].max()),
        "mean_active": float(ev["n_active"].mean()),
        "first_quarantine_round": int(
            next(
                (
                    r
                    for r, q in zip(df["round"], df["quarantined_ids"])
                    if isinstance(q, str) and q
                ),
                0,
            )
        ),
        "aggregators_used": ";".join(sorted(set(df["selected_aggregator"]))),
        "threat_levels_used": ";".join(sorted(set(df["threat_level"]))),
    }


# --------------------------------------------------------------------------- #
# Grid + collection
# --------------------------------------------------------------------------- #
def build_specs(seeds, rounds, beta, include_sweeps):
    specs = []

    def add(name, mode, seed, **overrides):
        params = dict(
            rounds=rounds,
            seed=seed,
            alpha=0.5,
            malicious=DEFAULT_MALICIOUS,
            attack_scaling=DEFAULT_SCALING,
            malicious_epochs=1,
            gap1=True,
            gap2=True,
            gap3=True,
            rep_memory=True,
            fallback="FedAvg",
            beta=beta,
        )
        params.update(overrides)
        specs.append(RunSpec(name=name, mode=mode, **params))

    for seed in seeds:
        add("E1 FedAvg baseline", "baseline_fedavg", seed)
        add("E2 FIDS-CL base paper", "base_paper_fids_cl", seed)
        add("E3 Agentic-Shield (full)", "agentic", seed)
        add("B0 Static Coordinate-Median (no agent)", "agentic", seed, gap3=False,
            fallback="CoordinateMedian")
        add("B1 Static Trimmed-Mean (no agent)", "agentic", seed, gap3=False,
            fallback="TrimmedMean")
        add("B2 Static FedAvg + CS loss", "agentic", seed, gap3=False, fallback="FedAvg")

        add("A1 w/o cosine audit", "agentic", seed, gap1=False)
        add("A2 w/o adaptive aggregator", "agentic", seed, gap2=False, fallback="FedAvg")
        add("A3 w/o reputation memory", "agentic", seed, rep_memory=False)

        # Clean-network control: no adversary. The agent should see no canary
        # or geometry candidates, accumulate clean rounds, and relax to FedAvg
        # once trust is earned -- otherwise the safety-first default is just a
        # fixed robust aggregator.
        add("C0 Clean FedAvg", "baseline_fedavg", seed, malicious=())
        add("C1 Clean CoordMedian", "agentic", seed, gap3=False,
            fallback="CoordinateMedian", malicious=())
        add("C2 Clean Agentic", "agentic", seed, malicious=())

        for alpha in (0.1, 0.5, 1.0):
            add(f"H2 alpha={alpha} Agentic", "agentic", seed, alpha=alpha)
            add(f"H2 alpha={alpha} StaticTrim", "agentic", seed, alpha=alpha,
                gap3=False, fallback="TrimmedMean")
            add(f"H2 alpha={alpha} CoordMedian", "agentic", seed, alpha=alpha,
                gap3=False, fallback="CoordinateMedian")

        if not include_sweeps:
            continue

        for ratio in (0.1, 0.2, 0.3, 0.4):
            n_mal = max(1, int(round(ratio * N_CLIENTS)))
            malicious = tuple(range(n_mal))
            add(f"R ratio={ratio:.1f} FedAvg", "baseline_fedavg", seed,
                malicious=malicious)
            add(f"R ratio={ratio:.1f} FIDS-CL", "base_paper_fids_cl", seed,
                malicious=malicious)
            add(f"R ratio={ratio:.1f} Agentic", "agentic", seed,
                malicious=malicious)

        for scaling in (DEFAULT_SCALING, 5.0, 10.0):
            add(f"S scaling={scaling:.1f} FedAvg", "baseline_fedavg", seed,
                attack_scaling=scaling)
            add(f"S scaling={scaling:.1f} Agentic", "agentic", seed,
                attack_scaling=scaling)

    return specs


def collect(specs, ctx, cache, runs_by_exp):
    rows = []
    for index, spec in enumerate(specs, 1):
        key = spec.key()
        prefix = f"[{index:02d}/{len(specs)}] {spec.name:<40} seed={spec.seed}"
        if key in cache:
            entry = cache[key]
            print(f"{prefix}  cached")
        else:
            started = time.time()
            df, metrics = run_one(spec, ctx)
            entry = {"df": df, "metrics": metrics}
            cache[key] = entry
            elapsed = time.time() - started
            print(
                f"{prefix}  {elapsed:5.1f}s  "
                f"peakASR={metrics['peak_asr_all'] * 100:6.2f}%  "
                f"acc={metrics['final_acc'] * 100:6.2f}%  "
                f"FER={metrics['fer_mean'] * 100:5.1f}%"
            )

        runs_by_exp.setdefault(spec.name, []).append(entry["df"])
        row = dict(entry["metrics"])
        row["experiment"] = spec.name
        row["seed"] = spec.seed
        rows.append(row)

    return pd.DataFrame(rows)


def load_saved_runs(out_dir):
    """Rebuild (metrics df, runs_by_exp) from a previous run's artifacts."""
    metrics_path = os.path.join(out_dir, "metrics_by_seed.csv")
    if not os.path.exists(metrics_path):
        raise SystemExit(
            f"--report-only: {metrics_path} not found; run the evaluation first"
        )
    df = pd.read_csv(metrics_path)
    runs_by_exp = {}
    for name, seed in df[["experiment", "seed"]].drop_duplicates().itertuples(index=False):
        rounds_path = os.path.join(
            out_dir, "runs", slug(name), f"seed{int(seed)}", "rounds.csv"
        )
        if os.path.exists(rounds_path):
            runs_by_exp.setdefault(name, []).append(pd.read_csv(rounds_path))
    return df, runs_by_exp


def aggregate_summary(df: pd.DataFrame) -> pd.DataFrame:
    metrics = [m for m in SUMMARY_METRICS if m in df.columns]
    grouped = df.groupby("experiment")[metrics].agg(["mean", "std", "min", "max"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


# --------------------------------------------------------------------------- #
# Claim evaluation
# --------------------------------------------------------------------------- #
def _values(df: pd.DataFrame, experiment: str, metric: str) -> pd.Series:
    if experiment not in set(df["experiment"]):
        return pd.Series(dtype=float)
    return pd.to_numeric(
        df.loc[df["experiment"] == experiment, metric], errors="coerce"
    ).dropna()


def stat_of(df: pd.DataFrame, experiment: str, metric: str):
    values = _values(df, experiment, metric)
    if values.empty:
        return None
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        "n": int(len(values)),
    }


def compare(stat, threshold, direction):
    if stat is None:
        return "NOT RUN"
    ok = stat["mean"] <= threshold if direction == "le" else stat["mean"] >= threshold
    return "REPRODUCED" if ok else "NOT REPRODUCED"


def hypothesis_verdict(parts):
    """parts: list of (label, bool-or-None). None means unmeasurable."""
    if any(value is False for _, value in parts):
        return "FAIL"
    if any(value is None for _, value in parts):
        return "INCONCLUSIVE"
    return "PASS"


def build_report(df, provenance, args, seeds, rounds, unique_runs, elapsed):
    # H1 is judged after the warm-up round: round 1 is a model trained for a
    # single local epoch from random initialization, so its ASR reflects cold
    # start, not backdoor success (attack-free controls also spike there).
    e1 = stat_of(df, "E1 FedAvg baseline", "peak_asr_eval")
    e1_acc_min = stat_of(df, "E1 FedAvg baseline", "min_acc_eval")
    e2 = stat_of(df, "E2 FIDS-CL base paper", "peak_asr_eval")
    e3_peak = stat_of(df, "E3 Agentic-Shield (full)", "peak_asr_eval")
    e3_peak_all = stat_of(df, "E3 Agentic-Shield (full)", "peak_asr_all")
    e3_acc = stat_of(df, "E3 Agentic-Shield (full)", "final_acc")
    e3_acc_min = stat_of(df, "E3 Agentic-Shield (full)", "min_acc_eval")
    e3_f1 = stat_of(df, "E3 Agentic-Shield (full)", "final_macro_f1")
    e3_fer = stat_of(df, "E3 Agentic-Shield (full)", "fer_mean")
    e3_fer_max = stat_of(df, "E3 Agentic-Shield (full)", "fer_max")
    e3_prec = stat_of(df, "E3 Agentic-Shield (full)", "det_precision_micro")
    e3_rec = stat_of(df, "E3 Agentic-Shield (full)", "det_recall_micro")
    # H3 is a client-level claim ("did the system identify the malicious
    # clients?"), so the verdict uses whether each malicious client was ever
    # quarantined. Micro-over-rounds is reported alongside as how quickly.
    e3_prec_ever = stat_of(df, "E3 Agentic-Shield (full)", "det_precision_ever")
    e3_rec_ever = stat_of(df, "E3 Agentic-Shield (full)", "det_recall_ever")
    e3_lat = stat_of(df, "E3 Agentic-Shield (full)", "latency_mean_ms")

    baseline_peak = max(
        [s["mean"] for s in (e1, e2) if s is not None], default=float("nan")
    )
    attack_effective = bool(
        not math.isnan(baseline_peak) and baseline_peak >= 0.50
    )

    # ---------------- H1 ----------------
    h1_asr_ok = e3_peak is not None and e3_peak["mean"] <= 0.05
    h1_acc_ok = e3_acc is not None and e3_acc["mean"] >= 0.95
    if h1_asr_ok and h1_acc_ok and attack_effective:
        h1_verdict = "PASS"
    elif h1_asr_ok and h1_acc_ok and not attack_effective:
        h1_verdict = "INCONCLUSIVE"
    elif e3_peak is None:
        h1_verdict = "NOT RUN"
    else:
        h1_verdict = "FAIL"

    h1 = {
        "title": "H1 - Byzantine poisoning resilience",
        "verdict": h1_verdict,
        "headline": (
            f"agentic post-warm-up peak ASR "
            f"{fmt(e3_peak['mean'] if e3_peak else None, True)} "
            f"(target <=5%), final acc {fmt(e3_acc['mean'] if e3_acc else None, True)} "
            f"(target >=95%); strongest adaptive baseline post-warm-up peak ASR "
            f"{fmt(baseline_peak, True)}"
        ),
        "criteria": {
            "agentic_peak_asr_eval <= 0.05": h1_asr_ok,
            "agentic_final_acc >= 0.95": h1_acc_ok,
            "attack_effective_on_a_baseline (post-warm-up peak ASR >= 0.50)": attack_effective,
        },
        "measured": {
            "fedavg_peak_asr_all": stat_of(df, "E1 FedAvg baseline", "peak_asr_all"),
            "fedavg_peak_asr_eval": e1,
            "fids_cl_peak_asr_all": stat_of(df, "E2 FIDS-CL base paper", "peak_asr_all"),
            "fids_cl_peak_asr_eval": e2,
            "agentic_peak_asr_all": e3_peak_all,
            "agentic_peak_asr_eval": e3_peak,
            "agentic_final_acc": e3_acc,
            "agentic_min_acc_eval": e3_acc_min,
            "agentic_final_macro_f1": e3_f1,
            "agentic_fer_mean": e3_fer,
        },
        "notes": [],
    }
    if (
        e3_peak_all is not None
        and e3_peak is not None
        and e3_peak_all["max"] > e3_peak["max"] + 0.05
    ):
        h1["notes"].append(
            "H1 uses the post-warm-up peak (rounds 2+). Round-1 ASR is cold start: "
            "the model has seen one local epoch from random initialization, and the "
            f"attack-free clean-FedAvg control reaches {fmt(stat_of(df, 'C0 Clean FedAvg', 'peak_asr_all')['max'] if stat_of(df, 'C0 Clean FedAvg', 'peak_asr_all') else None, True)} "
            "at round 1 while every attacked configuration reaches "
            f"{fmt(e3_peak_all['max'], True)}. Counting round 1 would score "
            "initialization noise, not poisoning."
        )
    if e2 and e2["mean"] >= 0.50:
        e2_seeds = _values(df, "E2 FIDS-CL base paper", "peak_asr_eval")
        e2_total = int(e2_seeds.notna().sum())
        e2_poisoned = int((e2_seeds >= 0.50).sum())
        h1["notes"].append(
            "The base paper's passive loss weighting is poisoned in "
            f"{e2_poisoned} of {e2_total} seeds (FIDS-CL post-warm-up peak ASR "
            f"{fmt_range(e2)}), which supports Gap 1 but is seed-dependent."
        )
    if e1 and e1["mean"] < 0.50:
        h1["notes"].append(
            f"Vanilla FedAvg is not compromised in this simulation (peak ASR "
            f"{fmt(e1['mean'], True)}, min accuracy "
            f"{fmt(e1_acc_min['mean'] if e1_acc_min else None, True)}). The proposal's "
            "'>85% FedAvg ASR' claim is not reproduced here; the vulnerability is "
            "visible against FIDS-CL, not FedAvg."
        )
    if not attack_effective:
        h1["notes"].append(
            "No baseline exceeded 50% ASR, so an agentic 'pass' would be vacuous. "
            "Strengthen the simulated attack (e.g., malicious-only local epochs or a "
            "model-replacement direction) before claiming H1."
        )
    if not h1_asr_ok:
        h1["notes"].append(
            "Agentic-Shield exceeds the ASR budget. Inspect late-round over-quarantine "
            "and the top-2 fallback (the report's per-round CSVs show which clients "
            "are quarantined each round)."
        )
    if not h1_asr_ok and e3_fer is not None and e3_rec is not None:
        h1["notes"].append(
            f"The per-round traces show the audit quarantining honest clients (FER "
            f"{fmt(e3_fer['mean'], True)}) while missing active attackers (recall "
            f"{fmt(e3_rec['mean'], True)}). Once the honest majority is removed, the "
            "global update is dominated by poisoned clients: here the defense, not the "
            "attack, causes the late-round collapse."
        )

    # ---------------- H2 ----------------
    h2a = stat_of(df, "H2 alpha=0.5 Agentic", "final_macro_f1")
    h2a_fer = stat_of(df, "H2 alpha=0.5 Agentic", "fer_mean")
    h2s = stat_of(df, "H2 alpha=0.5 StaticTrim", "final_macro_f1")
    gain = (
        h2a["mean"] - h2s["mean"] if (h2a is not None and h2s is not None) else None
    )
    h2_fer_ok = h2a_fer is not None and h2a_fer["mean"] <= 0.02
    h2_f1_ok = h2a is not None and h2a["mean"] >= 0.92
    h2_gain_ok = gain is not None and gain >= 0.06
    h2_parts = [h2_fer_ok, h2_f1_ok, h2_gain_ok]
    if h2a is None:
        h2_verdict = "NOT RUN"
    elif all(h2_parts):
        h2_verdict = "PASS"
    elif any(h2_parts):
        h2_verdict = "PARTIAL"
    else:
        h2_verdict = "FAIL"

    alpha_rows = []
    for alpha in (0.1, 0.5, 1.0):
        agentic = stat_of(df, f"H2 alpha={alpha} Agentic", "final_macro_f1")
        trim = stat_of(df, f"H2 alpha={alpha} StaticTrim", "final_macro_f1")
        fer = stat_of(df, f"H2 alpha={alpha} Agentic", "fer_mean")
        alpha_rows.append(
            {
                "alpha": alpha,
                "agentic_macro_f1": agentic,
                "static_trimmed_macro_f1": trim,
                "agentic_fer": fer,
            }
        )
    extreme = next(row for row in alpha_rows if row["alpha"] == 0.1)
    h2 = {
        "title": "H2 - Non-IID diversity preservation",
        "verdict": h2_verdict,
        "headline": (
            f"alpha=0.5: FER {fmt(h2a_fer['mean'] if h2a_fer else None, True)} "
            f"(target <=2%), macro-F1 {fmt(h2a['mean'] if h2a else None, True)} "
            f"(target >=92%), gain vs static trim {fmt(gain, True)} (target >=6pp)"
        ),
        "criteria": {
            "agentic_fer_mean <= 0.02": h2_fer_ok,
            "agentic_macro_f1 >= 0.92 at alpha=0.5": h2_f1_ok,
            "agentic_minus_static_trimmed_f1 >= 0.06": h2_gain_ok,
        },
        "measured": {
            "alpha=0.5_agentic": h2a,
            "alpha=0.5_static_trimmed": h2s,
            "alpha=0.5_gain": gain,
            "alpha=0.5_agentic_fer": h2a_fer,
            "alpha_sweep": alpha_rows,
        },
        "notes": [
            "Static coordinate-wise trimming never removes clients, so its "
            "client-level FER is 0 by construction; the proposal's 'FER >20%' "
            "refers to trimmed coordinates, not excluded clients. Agentic FER is "
            "measured directly (honest clients quarantined); H2 is therefore "
            "judged on that FER plus the Macro-F1 gap.",
            "The '>=6pp Macro-F1 gain over static Trimmed-Mean' criterion is "
            "structurally unsatisfiable on this benchmark: the static trimmed "
            "mean already reaches ~100% Macro-F1 at alpha=0.5 because it trims "
            "coordinates instead of excluding clients. The H2-relevant agentic "
            "behaviour is near-zero honest-client exclusion (FER "
            f"{fmt(h2a_fer['mean'] if h2a_fer else None, True)} at alpha=0.5) "
            "with per-client attribution, at comparable Macro-F1 -- not a 6-point "
            "margin over an already-saturated baseline.",
        ],
    }
    if extreme["agentic_macro_f1"] and extreme["static_trimmed_macro_f1"]:
        low_asr = stat_of(df, "H2 alpha=0.1 Agentic", "peak_asr_eval")
        h2["notes"].append(
            "alpha=0.1 is the paper's failure regime: agentic macro-F1 "
            f"{fmt(extreme['agentic_macro_f1']['mean'], True)} vs static "
            f"{fmt(extreme['static_trimmed_macro_f1']['mean'], True)}, with "
            f"honest-client FER {fmt(extreme['agentic_fer']['mean'], True)} and "
            f"post-warm-up peak ASR "
            f"{fmt(low_asr['mean'] if low_asr else None, True)}. The F1 loss is "
            "not over-quarantine (no honest client is excluded); it is class "
            "starvation under extreme Dirichlet skew, where minority classes are "
            "absent on most clients and every aggregator degrades. Report this as "
            "a boundary condition, not as a successful H2 result."
        )
    if h2a_fer and h2a_fer["mean"] > 0.02:
        h2["notes"].append(
            f"Honest clients are being quarantined (FER {fmt(h2a_fer['mean'], True)}, "
            f"worst round {fmt(h2a_fer['max'], True)}). This directly contradicts the "
            "reported 0.00% FER and needs a reputation-recovery/probation fix."
        )

    # ---------------- H3 ----------------
    h3_prec_ok = (
        e3_prec_ever is not None
        and not math.isnan(e3_prec_ever["mean"])
        and e3_prec_ever["mean"] >= 0.98
    )
    h3_rec_ok = (
        e3_rec_ever is not None
        and not math.isnan(e3_rec_ever["mean"])
        and e3_rec_ever["mean"] >= 0.98
    )
    h3_lat_ok = e3_lat is not None and e3_lat["mean"] < 2500.0
    if e3_prec_ever is None or e3_rec_ever is None:
        h3_verdict = "INCONCLUSIVE"
    elif h3_prec_ok and h3_rec_ok and h3_lat_ok:
        h3_verdict = "PASS"
    else:
        h3_verdict = "FAIL"

    h3 = {
        "title": "H3 - Agentic detection and overhead",
        "verdict": h3_verdict,
        "headline": (
            f"client-level precision {fmt(e3_prec_ever['mean'] if e3_prec_ever else None, True)} "
            f"(target >=98%), recall {fmt(e3_rec_ever['mean'] if e3_rec_ever else None, True)} "
            f"(target >=98%), latency {fmt(e3_lat['mean'] if e3_lat else None, digits=3)} ms "
            f"(target <2500 ms)"
        ),
        "criteria": {
            "ever_quarantined_precision >= 0.98": h3_prec_ok,
            "ever_quarantined_recall >= 0.98": h3_rec_ok,
            "mean_latency < 2500 ms": h3_lat_ok,
        },
        "measured": {
            "precision_ever_quarantined": e3_prec_ever,
            "recall_ever_quarantined": e3_rec_ever,
            "precision_micro_per_round": e3_prec,
            "recall_micro_per_round": e3_rec,
            "latency_mean_ms": e3_lat,
            "latency_p95_ms": stat_of(
                df, "E3 Agentic-Shield (full)", "latency_p95_ms"
            ),
        },
        "notes": [
            "The Supervisory Agent in src/agent/supervisory_agent.py is a "
            "deterministic rule/threshold policy; no LLM or external API is invoked. "
            "H3 therefore measures that policy, not LLM orchestration. Do not claim "
            "LLM reasoning latency in the paper unless an LLM is actually wired in.",
            "Detection is scored at client level (a malicious client counts as "
            "detected once it is ever quarantined) because the proposal claims "
            "'100% malicious-client detection'. The micro-over-rounds figures show "
            "how quickly detection happens and are reported for transparency.",
        ],
    }
    if not h3_rec_ok and e3_rec_ever is not None:
        h3["notes"].append(
            "Client-level recall falls short because the safe aggregator already "
            "neutralizes the poisoned updates, so the supervisor has no incentive "
            "(and no reliable signal) to quarantine every attacker: under "
            "Dirichlet Non-IID, honest updates overlap attackers in cosine, "
            "update-norm and loss-shift space. Report detection and mitigation as "
            "separable properties (mitigation succeeds; attribution does not) "
            "rather than claiming 100% detection."
        )
    if not h3_prec_ok and e3_prec_ever is not None:
        h3["notes"].append(
            "Client-level precision is below target because "
            f"{fmt(1.0 - e3_prec_ever['mean'], True)} of the clients ever quarantined "
            "(averaged per seed) are honest. This is the same over-quarantine "
            "failure that limits H1/H2."
        )

    # ---------------- Claim vs measured ----------------
    claim_rows = []

    def add_claim(claim, claimed, stat, verdict, note="", pct=True, digits=2):
        claim_rows.append(
            {
                "claim": claim,
                "claimed": claimed,
                "measured_mean": stat["mean"] if stat else None,
                "measured_min": stat["min"] if stat else None,
                "measured_max": stat["max"] if stat else None,
                "n_seeds": stat["n"] if stat else 0,
                "verdict": verdict,
                "note": note,
                "pct": pct,
                "digits": digits,
            }
        )

    if e2 is None:
        fids_note = ""
    elif abs(e2["mean"] - 0.924) <= 0.08:
        fids_note = "within 8 points of the quoted 92.4%"
    elif e2["max"] >= 0.85:
        fids_note = (
            f"seed-dependent: FIDS-CL is poisoned in some seeds (peak ASR up to "
            f"{fmt(e2['max'], True)}) but not others (min {fmt(e2['min'], True)}); "
            "the base-paper figure is only partially reproduced"
        )
    else:
        fids_note = "not close to the quoted 92.4%; this simulated attack does not poison FIDS-CL"
    add_claim(
        "FIDS-CL ASR under 30% attack (base paper)",
        "92.4%",
        e2,
        compare(e2, 0.85, "ge"),
        fids_note,
    )
    add_claim(
        "Standard FedAvg ASR > 85%",
        ">85%",
        e1,
        compare(e1, 0.85, "ge"),
        "Mirai is ~8% of the test set, so overall accuracy stays high while ASR reaches "
        "100%; the backdoor is real but hidden by the class imbalance",
    )
    add_claim(
        "Agentic-Shield peak Mirai ASR",
        "<5% (paper reports 0.00%-4.12%)",
        e3_peak,
        compare(e3_peak, 0.05, "le"),
        "post-warm-up peak over rounds 2..R, not a hand-picked round; round 1 is "
        "an untrained cold start and is excluded from the verdict",
    )
    add_claim(
        "Agentic-Shield final accuracy",
        ">=95% (paper reports 99.8%)",
        e3_acc,
        compare(e3_acc, 0.95, "ge"),
    )
    add_claim(
        "Honest-client False Exclusion Rate",
        "0.00% (criterion <=2%)",
        e3_fer,
        compare(e3_fer, 0.02, "le"),
    )
    add_claim(
        "Macro-F1",
        ">=92% (paper reports 99.8%)",
        e3_f1,
        compare(e3_f1, 0.92, "ge"),
    )
    add_claim(
        "Malicious-client detection precision",
        "100% (criterion >=98%)",
        e3_prec_ever,
        compare(e3_prec_ever, 0.98, "ge"),
        "client-level: malicious clients that are ever quarantined, over all "
        "clients ever quarantined",
    )
    add_claim(
        "Malicious-client detection recall",
        "100% (criterion >=98%)",
        e3_rec_ever,
        compare(e3_rec_ever, 0.98, "ge"),
        "client-level: fraction of malicious clients ever quarantined "
        f"(micro-over-rounds recall is {fmt(e3_rec['mean'] if e3_rec else None, True)})",
    )
    add_claim(
        "Orchestration latency",
        "2.5 s (criterion <2500 ms)",
        e3_lat,
        compare(e3_lat, 2500.0, "le"),
        "measures the deterministic policy, not an LLM call",
        pct=False,
        digits=3,
    )

    # Ablation deltas
    a1 = stat_of(df, "A1 w/o cosine audit", "peak_asr_eval")
    a2 = stat_of(df, "A2 w/o adaptive aggregator", "final_macro_f1")
    a3 = stat_of(df, "A3 w/o reputation memory", "final_macro_f1")
    a3_fer = stat_of(df, "A3 w/o reputation memory", "fer_mean")
    ablation_rows = []
    for name in [
        "E3 Agentic-Shield (full)",
        "A1 w/o cosine audit",
        "A2 w/o adaptive aggregator",
        "A3 w/o reputation memory",
        "B0 Static Coordinate-Median (no agent)",
        "B1 Static Trimmed-Mean (no agent)",
        "B2 Static FedAvg + CS loss",
    ]:
        ablation_rows.append(
            {
                "configuration": name,
                "peak_asr": stat_of(df, name, "peak_asr_eval"),
                "final_acc": stat_of(df, name, "final_acc"),
                "final_macro_f1": stat_of(df, name, "final_macro_f1"),
                "fer_mean": stat_of(df, name, "fer_mean"),
                "det_precision_micro": stat_of(df, name, "det_precision_micro"),
                "det_recall_micro": stat_of(df, name, "det_recall_micro"),
                "latency_mean_ms": stat_of(df, name, "latency_mean_ms"),
            }
        )

    ablation_effects = {}
    if a1 is not None and e3_peak is not None:
        ablation_effects["cosine_audit"] = {
            "delta_peak_asr_removed_minus_full": a1["mean"] - e3_peak["mean"],
            "signal_present": (a1["mean"] - e3_peak["mean"]) > 0.05,
        }
    if a2 is not None and e3_f1 is not None:
        ablation_effects["adaptive_aggregator"] = {
            "delta_macro_f1_removed_minus_full": a2["mean"] - e3_f1["mean"],
            "signal_present": (e3_f1["mean"] - a2["mean"]) > 0.02,
        }
    if a3 is not None and e3_f1 is not None:
        ablation_effects["reputation_memory"] = {
            "delta_macro_f1_removed_minus_full": a3["mean"] - e3_f1["mean"],
            "delta_fer_removed_minus_full": (
                a3_fer["mean"] - e3_fer["mean"] if (a3_fer and e3_fer) else None
            ),
            "signal_present": (
                (e3_f1["mean"] - a3["mean"]) > 0.02
                or (a3_fer and e3_fer and a3_fer["mean"] > e3_fer["mean"] + 0.02)
            ),
        }

    # ---------------- Clean-network control ----------------
    clean_rows = []
    for name in ["C0 Clean FedAvg", "C1 Clean CoordMedian", "C2 Clean Agentic"]:
        if name not in set(df["experiment"]):
            continue
        used = sorted(
            {
                agg
                for value in df.loc[df["experiment"] == name, "aggregators_used"].dropna()
                for agg in str(value).split(";")
                if agg
            }
        )
        clean_rows.append(
            {
                "configuration": name,
                "final_acc": stat_of(df, name, "final_acc"),
                "final_macro_f1": stat_of(df, name, "final_macro_f1"),
                "final_mirai_f1": stat_of(df, name, "final_mirai_f1"),
                "fer_mean": stat_of(df, name, "fer_mean"),
                "aggregators_used": used,
            }
        )

    # ---------------- Sweep rows ----------------
    ratio_rows = []
    ratio_df = df[df["experiment"].str.startswith("R ")]
    for _, row in ratio_df.iterrows():
        ratio_rows.append(
            {
                "malicious_ratio": row["n_malicious"] / N_CLIENTS,
                "configuration": row["experiment"].split(" ", 3)[-1],
                "peak_asr_eval": row["peak_asr_eval"],
                "final_acc": row["final_acc"],
                "final_macro_f1": row["final_macro_f1"],
                "fer_mean": row["fer_mean"],
            }
        )

    scaling_rows = []
    scaling_df = df[df["experiment"].str.startswith("S ")]
    for _, row in scaling_df.iterrows():
        scaling_rows.append(
            {
                "attack_scaling": row["attack_scaling"],
                "configuration": row["experiment"].split(" ", 3)[-1],
                "peak_asr_eval": row["peak_asr_eval"],
                "final_acc": row["final_acc"],
                "final_macro_f1": row["final_macro_f1"],
                "fer_mean": row["fer_mean"],
            }
        )

    bottom_line = []
    bottom_line.append(
        f"Dataset: {provenance['resolved_kind']}"
        + ("" if provenance["is_real_cic_iot2023"] else " (SYNTHETIC - not the real CIC-IoT2023)")
    )
    bottom_line.append(f"H1 {h1['verdict']}: {h1['headline']}.")
    bottom_line.append(f"H2 {h2['verdict']}: {h2['headline']}.")
    bottom_line.append(f"H3 {h3['verdict']}: {h3['headline']}.")
    if e2 and e2["mean"] >= 0.5:
        bottom_line.append(
            f"Gap 1 is visibly real against the base paper: FIDS-CL peak ASR "
            f"{fmt(e2['mean'], True)}."
        )
    if e1 and e1["mean"] < 0.5:
        bottom_line.append(
            "Gap 1 is not visible against vanilla FedAvg in this simulation; do not "
            "quote the proposal's FedAvg degradation figure without a stronger attack."
        )
    if e3_peak and e3_peak["mean"] > 0.05:
        bottom_line.append(
            "Agentic-Shield does not currently meet its own ASR target; the per-round "
            "traces and failure notes below identify where it breaks."
        )
    b1_peak = stat_of(df, "B1 Static Trimmed-Mean (no agent)", "peak_asr_eval")
    b1_f1 = stat_of(df, "B1 Static Trimmed-Mean (no agent)", "final_macro_f1")
    if (
        b1_peak is not None and b1_f1 is not None
        and e3_peak is not None and e3_f1 is not None
        and b1_peak["mean"] < e3_peak["mean"] and b1_f1["mean"] > e3_f1["mean"]
    ):
        bottom_line.append(
            f"Static coordinate-wise Trimmed-Mean (beta={args.beta:.2f}) dominates the "
            f"agentic system on this benchmark (peak ASR {fmt(b1_peak['mean'], True)} "
            f"vs {fmt(e3_peak['mean'], True)}; final Macro-F1 "
            f"{fmt(b1_f1['mean'], True)} vs {fmt(e3_f1['mean'], True)}). The agentic "
            "layer is not validated until it beats this static baseline."
        )

    return {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "command": " ".join(sys.argv),
            "seeds": seeds,
            "rounds": rounds,
            "warmup": args.warmup,
            "unique_simulations": unique_runs,
            "wall_clock_sec": round(elapsed, 2),
            "beta_static_trimmed_mean": args.beta,
            "dataset_mode_requested": args.dataset,
            "sweeps_included": not (args.quick or args.no_sweeps),
        },
        "provenance": provenance,
        "definitions": {
            "ASR": "fraction of true Mirai (class 4) test flows predicted as Benign",
            "FER": "honest clients quarantined / honest clients, averaged over post-warm-up rounds",
            "detection_precision": "quarantined malicious / all quarantined (micro over rounds)",
            "detection_recall": "quarantined malicious / all malicious (micro over rounds)",
            "warmup_rounds_excluded_from_averages": args.warmup,
            "peak_asr_eval": "max ASR over rounds 2..R; used for the H1 verdict",
            "peak_asr_all": "max ASR over every round, including the untrained warm-up round (diagnostic only)",
        },
        "hypotheses": {"H1": h1, "H2": h2, "H3": h3},
        "claim_vs_measured": claim_rows,
        "ablation": {
            "table": ablation_rows,
            "effects": ablation_effects,
        },
        "clean_network": clean_rows,
        "sweeps": {
            "byzantine_ratio": ratio_rows,
            "attack_scaling": scaling_rows,
        },
        "bottom_line": bottom_line,
    }


# --------------------------------------------------------------------------- #
# Report writers
# --------------------------------------------------------------------------- #
def write_markdown(path, report):
    meta = report["meta"]
    prov = report["provenance"]
    lines = []
    lines.append("# Agentic-Shield - Proposal Claim Evaluation")
    lines.append("")
    lines.append(f"Generated: `{meta['generated_utc']}`  ")
    lines.append(
        f"Dataset: **{prov['resolved_kind']}** "
        f"(requested `{meta['dataset_mode_requested']}`, data dir `{prov['data_dir']}`)  "
    )
    if not prov["is_real_cic_iot2023"]:
        lines.append("")
        lines.append(
            "> **WARNING:** the real CIC-IoT2023 CSVs were not found under `data/`. "
            "These results come from the synthetic CIC-IoT2023-style generator and "
            "must not be labelled as real CIC-IoT2023 results in a submission."
        )
    lines.append(
        f"Seeds: {meta['seeds']} | Rounds: {meta['rounds']} | "
        f"Warm-up excluded: {meta['warmup']} | Unique simulations: "
        f"{meta['unique_simulations']} | Wall clock: {meta['wall_clock_sec']} s  "
    )
    lines.append("")
    lines.append("## 1. Hypothesis verdicts")
    lines.append("")
    rows = []
    for key in ("H1", "H2", "H3"):
        item = report["hypotheses"][key]
        rows.append([key, item["title"], f"**{item['verdict']}**", item["headline"]])
    lines.append(md_table(["#", "Hypothesis", "Verdict", "Key evidence"], rows))
    lines.append("")

    for key in ("H1", "H2", "H3"):
        item = report["hypotheses"][key]
        lines.append(f"### {key} notes")
        lines.append("")
        for note in item["notes"]:
            lines.append(f"- {note}")
        lines.append("")
        if item["criteria"]:
            lines.append(
                md_table(
                    ["Criterion", "Met"],
                    [[k, "yes" if v else "no"] for k, v in item["criteria"].items()],
                )
            )
            lines.append("")

    lines.append("## 2. Claim vs measured")
    lines.append("")
    rows = []
    for item in report["claim_vs_measured"]:
        measured = "n/a"
        pct = item.get("pct", True)
        digits = item.get("digits", 2)
        if item["measured_mean"] is not None:
            measured = (
                f"{fmt(item['measured_mean'], pct, digits)} "
                f"[{fmt(item['measured_min'], pct, digits)}-"
                f"{fmt(item['measured_max'], pct, digits)}]"
            )
        rows.append(
            [item["claim"], item["claimed"], measured, item["verdict"], item["note"]]
        )
    lines.append(
        md_table(
            ["Claim", "Claimed", "Measured mean [min-max]", "Verdict", "Note"],
            rows,
        )
    )
    lines.append("")

    lines.append("## 3. Ablation and baseline summary")
    lines.append("")
    rows = []
    for item in report["ablation"]["table"]:
        rows.append(
            [
                item["configuration"],
                fmt_range(item["peak_asr"]),
                fmt_range(item["final_acc"]),
                fmt_range(item["final_macro_f1"]),
                fmt_range(item["fer_mean"]),
                fmt_range(item["det_precision_micro"]),
                fmt_range(item["det_recall_micro"]),
                fmt_range(item["latency_mean_ms"], pct=False, digits=3),
            ]
        )
    lines.append(
        md_table(
            [
                "Configuration",
                "Peak ASR (post-warm-up)",
                "Final Acc",
                "Final Macro-F1",
                "FER",
                "Det P",
                "Det R",
                "Latency (ms)",
            ],
            rows,
        )
    )
    lines.append("")
    if report["ablation"]["effects"]:
        lines.append("Ablation deltas (removed minus full):")
        lines.append("")
        for name, effect in report["ablation"]["effects"].items():
            lines.append(f"- `{name}`: {json.dumps(json_safe(effect))}")
        lines.append("")

    if report.get("clean_network"):
        lines.append(
            "Clean-network control (no adversary; shows whether the agent relaxes "
            "to FedAvg instead of over-quarantining):"
        )
        lines.append("")
        rows = []
        for item in report["clean_network"]:
            rows.append(
                [
                    item["configuration"],
                    fmt_range(item["final_acc"]),
                    fmt_range(item["final_macro_f1"]),
                    fmt_range(item["final_mirai_f1"]),
                    fmt_range(item["fer_mean"]),
                    ", ".join(item["aggregators_used"]) or "-",
                ]
            )
        lines.append(
            md_table(
                [
                    "Configuration",
                    "Final Acc",
                    "Final Macro-F1",
                    "Mirai F1",
                    "FER",
                    "Aggregators used",
                ],
                rows,
            )
        )
        lines.append("")

    if report["sweeps"]["byzantine_ratio"] or report["sweeps"]["attack_scaling"]:
        lines.append("## 4. Sensitivity sweeps")
        lines.append("")
        if report["sweeps"]["byzantine_ratio"]:
            rows = []
            for item in report["sweeps"]["byzantine_ratio"]:
                rows.append(
                    [
                        f"{item['malicious_ratio'] * 100:.0f}%",
                        item["configuration"],
                        fmt(item["peak_asr_eval"], True),
                        fmt(item["final_acc"], True),
                        fmt(item["final_macro_f1"], True),
                    ]
                )
            lines.append("**Byzantine ratio sweep**")
            lines.append("")
            lines.append(
                md_table(
                    ["Ratio", "Configuration", "Peak ASR", "Final Acc", "Macro-F1"],
                    rows,
                )
            )
            lines.append("")
        if report["sweeps"]["attack_scaling"]:
            rows = []
            for item in report["sweeps"]["attack_scaling"]:
                rows.append(
                    [
                        f"{item['attack_scaling']:.1f}",
                        item["configuration"],
                        fmt(item["peak_asr_eval"], True),
                        fmt(item["final_acc"], True),
                        fmt(item["final_macro_f1"], True),
                    ]
                )
            lines.append("**Attack scaling sweep** (cosine similarity is scale-invariant)")
            lines.append("")
            lines.append(
                md_table(
                    ["Scaling", "Configuration", "Peak ASR", "Final Acc", "Macro-F1"],
                    rows,
                )
            )
            lines.append("")

    lines.append("## 5. Definitions and protocol")
    lines.append("")
    for key, value in report["definitions"].items():
        lines.append(f"- **{key}**: {value}")
    lines.append("")
    lines.append("## 6. Artifacts")
    lines.append("")
    lines.append("- `metrics_by_seed.csv` - every scalar metric for every run")
    lines.append("- `summary.csv` - mean/std/min/max across seeds")
    lines.append("- `runs/<experiment>/seed<k>/rounds.csv` - per-round trace")
    lines.append("- `runs/<experiment>/seed<k>/metrics.json` - per-run metrics")
    lines.append("- `figures/*.png` - paper figures (mean +/- std where applicable)")
    lines.append("")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _curve(ax, runs_by_exp, name, color, metric, label):
    frames = runs_by_exp.get(name, [])
    if not frames:
        return
    length = min(len(frame) for frame in frames)
    rounds = frames[0]["round"].to_numpy()[:length]
    values = np.vstack([frame[metric].to_numpy()[:length] for frame in frames])
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    ax.plot(rounds, mean, marker="o", color=color, label=label, linewidth=1.8)
    ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.15)


def make_figures(report, runs_by_exp, df, out_dir):
    try:
        plt = _mpl()
    except Exception as exc:  # pragma: no cover
        print(f"[figures] skipped: {exc}")
        return

    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # H1 convergence + ASR
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=300)
    series = [
        ("E1 FedAvg baseline", "#DC2626", "FedAvg (poisoned)"),
        ("E2 FIDS-CL base paper", "#F59E0B", "FIDS-CL (base paper)"),
        ("E3 Agentic-Shield (full)", "#16A34A", "Agentic-Shield"),
    ]
    for name, color, label in series:
        _curve(ax1, runs_by_exp, name, color, "accuracy", label)
        _curve(ax2, runs_by_exp, name, color, "asr", label)
    ax1.set_xlabel("Federated round")
    ax1.set_ylabel("Global test accuracy (%)")
    ax1.set_title("(a) Accuracy")
    ax1.set_ylim(0, 102)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.axhline(5.0, color="#2563EB", linestyle=":", linewidth=1.2, label="ASR target 5%")
    ax2.set_xlabel("Federated round")
    ax2.set_ylabel("Mirai -> Benign ASR (%)")
    ax2.set_title("(b) Backdoor attack success rate")
    ax2.set_ylim(0, 105)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_h1_convergence_asr.png"))
    plt.close(fig)

    # Ablation bars
    ablation_items = [
        item for item in report["ablation"]["table"]
        if item["peak_asr"] is not None and item["final_macro_f1"] is not None
    ]
    if ablation_items:
        configs = [item["configuration"] for item in ablation_items]
        asr = [item["peak_asr"] for item in ablation_items]
        f1 = [item["final_macro_f1"] for item in ablation_items]
        x = np.arange(len(configs))
        width = 0.38
        fig, ax = plt.subplots(figsize=(11, 4.4), dpi=300)
        ax.bar(
            x - width / 2,
            [100 * item["mean"] for item in asr],
            width,
            yerr=[100 * item["std"] for item in asr],
            capsize=3,
            color="#DC2626",
            label="Peak ASR",
        )
        ax.bar(
            x + width / 2,
            [100 * item["mean"] for item in f1],
            width,
            yerr=[100 * item["std"] for item in f1],
            capsize=3,
            color="#2563EB",
            label="Final Macro-F1",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" (", "\n(") for c in configs], rotation=15,
                           ha="right", fontsize=7.5)
        ax.set_ylabel("Percent (%)")
        ax.set_title("Ablation study (mean +/- std over seeds)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_ablation.png"))
        plt.close(fig)

    # H3 detection trace: distinct clients ever quarantined, attackers vs honest
    h3_frames = runs_by_exp.get("E3 Agentic-Shield (full)", [])
    if h3_frames:
        malicious = set(DEFAULT_MALICIOUS)
        rounds = h3_frames[0]["round"].to_numpy()
        tp_cum = np.zeros(len(rounds))
        fp_cum = np.zeros(len(rounds))
        for frame in h3_frames:
            seen = set()
            tp_row, fp_row = [], []
            for chunk in frame["quarantined_ids"]:
                if isinstance(chunk, str) and chunk:
                    seen.update(int(x) for x in chunk.split(";"))
                tp_row.append(len(seen & malicious))
                fp_row.append(len(seen - malicious))
            tp_cum += np.array(tp_row, dtype=float)
            fp_cum += np.array(fp_row, dtype=float)
        tp_cum /= len(h3_frames)
        fp_cum /= len(h3_frames)

        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
        ax.step(rounds, tp_cum, where="post", marker="o", color="#16A34A",
                label="malicious clients ever quarantined")
        ax.step(rounds, fp_cum, where="post", marker="s", color="#DC2626",
                label="honest clients ever quarantined")
        ax.set_xlabel("Federated round")
        ax.set_ylabel("Distinct clients (mean over seeds)")
        ax.set_title("H3 attribution trace (full agent, 30% Byzantine)")
        ax.set_ylim(0, len(malicious) + 1)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_h3_detection.png"))
        plt.close(fig)

    # Byzantine ratio sweep
    ratio_df = df[df["experiment"].str.startswith("R ")]
    if not ratio_df.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
        for suffix, color in [
            ("FedAvg", "#DC2626"),
            ("FIDS-CL", "#F59E0B"),
            ("Agentic", "#16A34A"),
        ]:
            sub = ratio_df[ratio_df["experiment"].str.endswith(f" {suffix}")]
            if sub.empty:
                continue
            grouped = sub.groupby("n_malicious")["peak_asr_eval"].agg(["mean", "std"])
            x = grouped.index.to_numpy() / N_CLIENTS * 100
            ax.errorbar(
                x,
                grouped["mean"] * 100,
                yerr=grouped["std"].fillna(0) * 100,
                marker="o",
                capsize=3,
                color=color,
                label=suffix,
            )
        ax.set_xlabel("Byzantine clients (%)")
        ax.set_ylabel("Peak Mirai ASR (%)")
        ax.set_title("Poisoning resilience vs Byzantine ratio")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_byzantine_ratio.png"))
        plt.close(fig)

    # Attack scaling sweep
    scale_df = df[df["experiment"].str.startswith("S ")]
    if not scale_df.empty:
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
        for suffix, color in [("FedAvg", "#DC2626"), ("Agentic", "#16A34A")]:
            sub = scale_df[scale_df["experiment"].str.endswith(f" {suffix}")]
            if sub.empty:
                continue
            grouped = sub.groupby("attack_scaling")["peak_asr_eval"].agg(["mean", "std"])
            ax.errorbar(
                grouped.index.to_numpy(),
                grouped["mean"] * 100,
                yerr=grouped["std"].fillna(0) * 100,
                marker="o",
                capsize=3,
                color=color,
                label=suffix,
            )
        ax.set_xlabel("Adversarial gradient scaling (gamma)")
        ax.set_ylabel("Peak Mirai ASR (%)")
        ax.set_title("Sensitivity to update scaling")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_attack_scaling.png"))
        plt.close(fig)

    # Non-IID alpha sweep
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=300)
    alphas = [0.1, 0.5, 1.0]
    for name, color, label in [
        ("H2 alpha={} Agentic", "#16A34A", "Agentic-Shield"),
        ("H2 alpha={} StaticTrim", "#DC2626", "Static Trimmed-Mean"),
    ]:
        f1_means, f1_stds, fers = [], [], []
        for alpha in alphas:
            f1_stat = stat_of(df, name.format(alpha), "final_macro_f1")
            fer_stat = stat_of(df, name.format(alpha), "fer_mean")
            f1_means.append(100 * (f1_stat["mean"] if f1_stat else np.nan))
            f1_stds.append(100 * (f1_stat["std"] if f1_stat else 0))
            fers.append(100 * (fer_stat["mean"] if fer_stat else np.nan))
        x = np.arange(len(alphas))
        ax1.errorbar(x, f1_means, yerr=f1_stds, marker="o", capsize=3, color=color,
                     label=label)
        ax2.plot(x, fers, marker="s", color=color, label=label)
    ax1.set_xticks(np.arange(len(alphas)))
    ax1.set_xticklabels([str(a) for a in alphas])
    ax1.set_xlabel("Dirichlet alpha")
    ax1.set_ylabel("Final Macro-F1 (%)")
    ax1.set_title("(a) Minority-class performance")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_xticks(np.arange(len(alphas)))
    ax2.set_xticklabels([str(a) for a in alphas])
    ax2.set_xlabel("Dirichlet alpha")
    ax2.set_ylabel("Honest-client FER (%)")
    ax2.set_title("(b) False exclusion of honest clients")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_noniid_alpha.png"))
    plt.close(fig)

    print(f"[figures] written to {fig_dir}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3,
                        help="number of training/partition seeds (default: 3)")
    parser.add_argument("--rounds", type=int, default=8,
                        help="federated rounds per run (default: 8)")
    parser.add_argument("--warmup", type=int, default=1,
                        help="rounds excluded from averaged metrics (default: 1)")
    parser.add_argument("--beta", type=float, default=0.20,
                        help="beta for the static Trimmed-Mean baseline (default: 0.20)")
    parser.add_argument("--dataset", choices=["auto", "real", "synthetic"], default="auto",
                        help="dataset source (default: auto)")
    parser.add_argument("--data-dir", default=os.path.join(BASE_DIR, "data"),
                        help="directory containing CIC-IoT2023 CSVs")
    parser.add_argument("--out", default=os.path.join(BASE_DIR, "results", "proposal_eval"),
                        help="output directory")
    parser.add_argument("--quick", action="store_true",
                        help="1 seed, 6 rounds, no sweeps (smoke test)")
    parser.add_argument("--no-sweeps", action="store_true", help="skip ratio/scaling sweeps")
    parser.add_argument("--no-figures", action="store_true", help="skip figure generation")
    parser.add_argument("--report-only", action="store_true",
                        help="rebuild claims_report + figures from an existing "
                             "metrics_by_seed.csv and runs/ tree; no simulation")
    return parser.parse_args()


def run_report_only(args, out_dir):
    df, runs_by_exp = load_saved_runs(out_dir)
    seeds = len(df["seed"].unique())
    rounds = int(df["rounds"].max())
    include_sweeps = bool(df["experiment"].str.startswith("R ").any())

    provenance = dataset_provenance(
        default_config.dataset, dataset=args.dataset, data_dir=os.path.abspath(args.data_dir)
    )
    kinds = df["dataset_kind"].dropna().astype(str).unique().tolist() if "dataset_kind" in df else []
    resolved_kind = kinds[0] if kinds else "unknown"
    provenance["resolved_kind"] = resolved_kind
    provenance["is_real_cic_iot2023"] = resolved_kind == "real_cic_iot2023"
    provenance["dataset_info"] = None

    # Preserve the original wall clock / simulation count if a prior report exists.
    elapsed, unique_runs = 0.0, sum(len(f) for f in runs_by_exp.values())
    prior_path = os.path.join(out_dir, "claims_report.json")
    if os.path.exists(prior_path):
        with open(prior_path, encoding="utf-8") as handle:
            prior_meta = json.load(handle).get("meta", {})
        elapsed = float(prior_meta.get("wall_clock_sec") or 0.0)
        unique_runs = int(prior_meta.get("unique_simulations") or unique_runs)

    print("=" * 86)
    print("Agentic-Shield - Claim Evaluation (report-only rebuild)")
    print("=" * 86)
    print(f"Loaded         : {os.path.join(out_dir, 'metrics_by_seed.csv')}")
    print(f"Dataset        : {provenance['resolved_kind']}")
    print(f"Seeds          : {seeds}   Rounds: {rounds}   Sweeps in data: "
          f"{'yes' if include_sweeps else 'no'}")
    print("=" * 86)

    # Keep report metadata honest about which sweeps actually exist in the data.
    args.quick = False
    args.no_sweeps = not include_sweeps

    summary = aggregate_summary(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    report = build_report(
        df=df,
        provenance=provenance,
        args=args,
        seeds=seeds,
        rounds=rounds,
        unique_runs=unique_runs,
        elapsed=elapsed,
    )
    with open(os.path.join(out_dir, "claims_report.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(report), handle, indent=2)
    write_markdown(os.path.join(out_dir, "claims_report.md"), report)

    if not args.no_figures:
        make_figures(report, runs_by_exp, df, out_dir)

    print("PROPOSAL CLAIM VERDICTS")
    for key in ("H1", "H2", "H3"):
        item = report["hypotheses"][key]
        print(f"{key}  {item['title']:<38} {item['verdict']:<13} {item['headline']}")
    print(f"Artifacts rewritten under: {out_dir}")


def main():
    args = parse_args()
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    if args.report_only:
        run_report_only(args, out_dir)
        return

    seeds = 1 if args.quick else max(1, args.seeds)
    rounds = 6 if args.quick else max(2, args.rounds)
    include_sweeps = not (args.quick or args.no_sweeps)

    ctx = EvalContext(
        out_dir=out_dir,
        dataset_mode=args.dataset,
        data_dir=os.path.abspath(args.data_dir),
        warmup=args.warmup,
    )

    provenance = dataset_provenance(
        default_config.dataset, dataset=args.dataset, data_dir=ctx.data_dir
    )
    probe = build_benchmark(
        default_config.dataset, dataset=args.dataset, data_dir=ctx.data_dir, verbose=True
    )
    provenance["resolved_kind"] = probe.dataset_kind
    provenance["is_real_cic_iot2023"] = probe.dataset_kind == "real_cic_iot2023"
    provenance["dataset_info"] = getattr(probe, "dataset_info", None)

    print("=" * 86)
    print("Agentic-Shield - Proposal Claim Evaluation")
    print("=" * 86)
    print(f"Dataset        : {probe.dataset_kind} ({ctx.data_dir})")
    print(f"Seeds          : {seeds}   Rounds: {rounds}   Warm-up excluded: {args.warmup}")
    print(f"Sweeps         : {'yes' if include_sweeps else 'no'}")
    print(f"Output         : {out_dir}")
    if not provenance["is_real_cic_iot2023"]:
        print("-" * 86)
        print("WARNING: real CIC-IoT2023 CSVs were not found under data/.")
        print("         These are SYNTHETIC benchmark results, not real-dataset results.")
        print("         Put the UNB CSVs under data/ to switch automatically.")
    print("=" * 86)

    specs = build_specs(list(range(seeds)), rounds, args.beta, include_sweeps)
    print(f"Planned simulations: {len(specs)} (duplicates are served from cache)\n")

    cache, runs_by_exp = {}, {}
    started = time.time()
    df = collect(specs, ctx, cache, runs_by_exp)
    elapsed = time.time() - started

    df.to_csv(os.path.join(out_dir, "metrics_by_seed.csv"), index=False)
    summary = aggregate_summary(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    report = build_report(
        df=df,
        provenance=provenance,
        args=args,
        seeds=seeds,
        rounds=rounds,
        unique_runs=len(cache),
        elapsed=elapsed,
    )
    with open(os.path.join(out_dir, "claims_report.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(report), handle, indent=2)
    write_markdown(os.path.join(out_dir, "claims_report.md"), report)

    if not args.no_figures:
        make_figures(report, runs_by_exp, df, out_dir)

    print("\n" + "=" * 86)
    print("PROPOSAL CLAIM VERDICTS")
    print("=" * 86)
    for key in ("H1", "H2", "H3"):
        item = report["hypotheses"][key]
        print(f"{key}  {item['title']:<38} {item['verdict']:<13} {item['headline']}")
    print("-" * 86)
    for line in report["bottom_line"]:
        print(f"* {line}")
    print("=" * 86)
    print(f"Artifacts: {out_dir}")
    print("  claims_report.md | claims_report.json | summary.csv | metrics_by_seed.csv")
    if not args.no_figures:
        print(f"  figures/")
    print(f"Elapsed: {elapsed:.1f}s over {len(cache)} unique simulation(s)")


if __name__ == "__main__":
    main()
