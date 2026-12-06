"""Post-hoc analysis of saved runs (no retraining, no torch needed).

Outputs (results/posthoc/):
  norm_auroc.json            AUROC of the logged update-norm ratio, malicious vs honest
  aggregator_by_round.csv    selected aggregator and threat level per round, per config/seed
  fig_norm_separation.png    norm-ratio distribution, malicious vs honest (rounds 2..R)

Only the norm ratio is logged for every client every round (trajectory logs); cosine-to-median
and loss shift are logged only for flagged clients, so their AUROC needs a rerun with per-client
telemetry dumping enabled (see README of this script's output).
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(BASE, "results", "proposal_eval", "runs")
OUT = os.path.join(BASE, "results", "posthoc")
MAL = {0, 1, 2}
os.makedirs(OUT, exist_ok=True)

def auroc(pos, neg):
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))

rows, agg = [], []
for exp in sorted(os.listdir(RUNS)):
    if not re.match(r"^(e3|a[123]|c2)_", exp):
        continue
    for sd in sorted(glob.glob(os.path.join(RUNS, exp, "seed*"))):
        seed = int(sd.split("seed")[-1])
        f = pd.read_csv(os.path.join(sd, "rounds.csv"), dtype={"quarantined_ids": str})
        for _, r in f.iterrows():
            agg.append((exp, seed, int(r["round"]), r["selected_aggregator"], r["threat_level"],
                        float(r["asr"]), int(r["n_quarantined"])))
        log = os.path.join(sd, "logs", "agent_trajectories.jsonl")
        if not os.path.exists(log):
            continue
        for line in open(log):
            rec = json.loads(line)
            for t in rec["tool_invocations"]:
                for cid, v in t["outputs"].get("norm_ratios", {}).items():
                    rows.append((exp, seed, rec["round"], int(cid), float(v)))

pd.DataFrame(agg, columns=["experiment", "seed", "round", "aggregator", "threat", "asr",
                           "n_quarantined"]).to_csv(os.path.join(OUT, "aggregator_by_round.csv"), index=False)

d = pd.DataFrame(rows, columns=["experiment", "seed", "round", "client", "norm_ratio"])
d["malicious"] = d.client.isin(MAL)
res = {}
for exp, g in d.groupby("experiment"):
    g = g[g["round"] >= 2]
    res[exp] = {
        "auroc_pooled_rounds_2_to_R": auroc(g[g.malicious].norm_ratio, g[~g.malicious].norm_ratio),
        "n_client_rounds": int(len(g)),
        "malicious_median": float(g[g.malicious].norm_ratio.median()),
        "honest_median": float(g[~g.malicious].norm_ratio.median()),
        "malicious_min": float(g[g.malicious].norm_ratio.min()),
        "honest_max": float(g[~g.malicious].norm_ratio.max()),
        "frac_malicious_above_honest_max": float((g[g.malicious].norm_ratio > g[~g.malicious].norm_ratio.max()).mean()),
    }
e3 = d[(d.experiment.str.startswith("e3")) & (d["round"] >= 2)]
res["e3_per_round_auroc"] = {int(r): auroc(x[x.malicious].norm_ratio, x[~x.malicious].norm_ratio)
                             for r, x in e3.groupby("round")}
json.dump(res, open(os.path.join(OUT, "norm_auroc.json"), "w"), indent=2)
print(json.dumps(res, indent=2))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=300)
data = [e3[~e3.malicious].norm_ratio, e3[e3.malicious].norm_ratio]
ax.boxplot(data, widths=0.5, showfliers=True)
for i, v in enumerate(data, 1):
    ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(v)), v, s=6, alpha=0.35, color=["#2563EB", "#DC2626"][i - 1])
ax.set_xticks([1, 2]); ax.set_xticklabels(["honest", "malicious"])
ax.set_ylabel("update norm / median norm"); ax.set_title("Norm-ratio separation (E3, rounds 2-8)")
ax.grid(alpha=0.3); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_norm_separation.png")); plt.close(fig)
