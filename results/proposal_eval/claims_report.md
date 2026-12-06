# Agentic-Shield - Proposal Claim Evaluation

Generated: `2026-12-06T15:00:59.417422+00:00`  
Dataset: **synthetic_ciciot2023_style** (requested `auto`, data dir `D:\Hassan\Uni\7th sem\agentic ai\agentic-fl-iot-ids\data`)  

> **WARNING:** the real CIC-IoT2023 CSVs were not found under `data/`. These results come from the synthetic CIC-IoT2023-style generator and must not be labelled as real CIC-IoT2023 results in a submission.
Seeds: 30 | Rounds: 8 | Warm-up excluded: 1 | Unique simulations: 850 | Wall clock: 3583.67 s  

## 1. Hypothesis verdicts

| # | Hypothesis | Verdict | Key evidence |
|---|---|---|---|
| H1 | H1 - Byzantine poisoning resilience | **FAIL** | agentic post-warm-up peak ASR 47.09% (target <=5%), final acc 99.92% (target >=95%); strongest adaptive baseline post-warm-up peak ASR 86.45% |
| H2 | H2 - Non-IID diversity preservation | **PARTIAL** | alpha=0.5: FER 0.27% (target <=2%), macro-F1 99.91% (target >=92%), gain vs static trim -0.03% (target >=6pp) |
| H3 | H3 - Agentic detection and overhead | **FAIL** | client-level precision 95.00% (target >=98%), recall 48.89% (target >=98%), latency 0.149 ms (target <2500 ms) |

### H1 notes

- The base paper's passive loss weighting is poisoned in 26 of 30 seeds (FIDS-CL post-warm-up peak ASR 86.45% [0.00%-100.00%]), which supports Gap 1 but is seed-dependent.
- Agentic-Shield exceeds the ASR budget. Inspect late-round over-quarantine and the top-2 fallback (the report's per-round CSVs show which clients are quarantined each round).
- The per-round traces show the audit quarantining honest clients (FER 0.27%) while missing active attackers (recall 18.10%). Once the honest majority is removed, the global update is dominated by poisoned clients: here the defense, not the attack, causes the late-round collapse.

| Criterion | Met |
|---|---|
| agentic_peak_asr_eval <= 0.05 | no |
| agentic_final_acc >= 0.95 | yes |
| attack_effective_on_a_baseline (post-warm-up peak ASR >= 0.50) | yes |

### H2 notes

- Static coordinate-wise trimming never removes clients, so its client-level FER is 0 by construction; the proposal's 'FER >20%' refers to trimmed coordinates, not excluded clients. Agentic FER is measured directly (honest clients quarantined); H2 is therefore judged on that FER plus the Macro-F1 gap.
- The '>=6pp Macro-F1 gain over static Trimmed-Mean' criterion is structurally unsatisfiable on this benchmark: the static trimmed mean already reaches ~100% Macro-F1 at alpha=0.5 because it trims coordinates instead of excluding clients. The H2-relevant agentic behaviour is near-zero honest-client exclusion (FER 0.27% at alpha=0.5) with per-client attribution, at comparable Macro-F1 -- not a 6-point margin over an already-saturated baseline.
- alpha=0.1 is the paper's failure regime: agentic macro-F1 68.23% vs static 76.70%, with honest-client FER 0.00% and post-warm-up peak ASR 62.58%. The F1 loss is not over-quarantine (no honest client is excluded); it is class starvation under extreme Dirichlet skew, where minority classes are absent on most clients and every aggregator degrades. Report this as a boundary condition, not as a successful H2 result.

| Criterion | Met |
|---|---|
| agentic_fer_mean <= 0.02 | yes |
| agentic_macro_f1 >= 0.92 at alpha=0.5 | yes |
| agentic_minus_static_trimmed_f1 >= 0.06 | no |

### H3 notes

- The Supervisory Agent in src/agent/supervisory_agent.py is a deterministic rule/threshold policy; no LLM or external API is invoked. H3 therefore measures that policy, not LLM orchestration. Do not claim LLM reasoning latency in the paper unless an LLM is actually wired in.
- Detection is scored at client level (a malicious client counts as detected once it is ever quarantined) because the proposal claims '100% malicious-client detection'. The micro-over-rounds figures show how quickly detection happens and are reported for transparency.
- Client-level recall falls short because the safe aggregator already neutralizes the poisoned updates, so the supervisor has no incentive (and no reliable signal) to quarantine every attacker: under Dirichlet Non-IID, honest updates overlap attackers in cosine, update-norm and loss-shift space. Report detection and mitigation as separable properties (mitigation succeeds; attribution does not) rather than claiming 100% detection.
- Client-level precision is below target because 5.00% of the clients ever quarantined (averaged per seed) are honest. This is the same over-quarantine failure that limits H1/H2.

| Criterion | Met |
|---|---|
| ever_quarantined_precision >= 0.98 | no |
| ever_quarantined_recall >= 0.98 | no |
| mean_latency < 2500 ms | yes |

## 2. Claim vs measured

| Claim | Claimed | Measured mean [min-max] | Verdict | Note |
|---|---|---|---|---|
| Loss-weighted (FIDS-CL) ASR under 30% attack (Phase-1 expectation) | 92.4% | 86.45% [0.00%-100.00%] | REPRODUCED | within 8 points of the quoted 92.4% |
| Standard FedAvg ASR > 85% | >85% | 82.09% [0.00%-100.00%] | NOT REPRODUCED | Mirai is ~8% of the test set, so overall accuracy stays high while ASR reaches 100%; the backdoor is real but hidden by the class imbalance |
| Agentic-Shield peak Mirai ASR | <5% (paper reports 0.00%-4.12%) | 47.09% [0.00%-100.00%] | NOT REPRODUCED | post-warm-up peak over rounds 2..R, not a hand-picked round; round 1 is an untrained cold start and is excluded from the verdict |
| Agentic-Shield final accuracy | >=95% (paper reports 99.8%) | 99.92% [99.42%-100.00%] | REPRODUCED |  |
| Honest-client False Exclusion Rate | 0.00% (criterion <=2%) | 0.27% [0.00%-4.08%] | REPRODUCED | per-round exposure at alpha=0.5; the ever-excluded count is reported separately and can exceed the per-round budget |
| Macro-F1 | >=92% (paper reports 99.8%) | 99.91% [99.38%-100.00%] | REPRODUCED |  |
| Malicious-client detection precision | 100% (criterion >=98%) | 95.00% [50.00%-100.00%] | NOT REPRODUCED | client-level: malicious clients that are ever quarantined, over all clients ever quarantined |
| Malicious-client detection recall | 100% (criterion >=98%) | 48.89% [33.33%-66.67%] | NOT REPRODUCED | client-level: fraction of malicious clients ever quarantined (micro-over-rounds recall is 18.10%) |
| Policy decision latency (deterministic supervisor) | <2500 ms (Phase-1 budget was for LLM orchestration) | 0.149 [0.119-0.239] | REPRODUCED | this paper invokes no LLM; the budget is reported only for continuity and is not evidence for LLM orchestration overhead |

## 3. Ablation and baseline summary

| Configuration | Peak ASR (post-warm-up) | Final Acc | Final Macro-F1 | FER | Det P | Det R | Latency (ms) |
|---|---|---|---|---|---|---|---|
| E1 FedAvg baseline | 82.09% [0.00%-100.00%] | 95.12% [90.92%-100.00%] | 91.93% [85.48%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| E2 FIDS-CL base paper | 86.45% [0.00%-100.00%] | 83.04% [48.58%-100.00%] | 71.68% [32.69%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| E3 Agentic-Shield (full) | 47.09% [0.00%-100.00%] | 99.92% [99.42%-100.00%] | 99.91% [99.38%-100.00%] | 0.27% [0.00%-4.08%] | 97.00% [60.00%-100.00%] | 18.10% [9.52%-28.57%] | 0.149 [0.119-0.239] |
| E3b Agentic never relax | 24.02% [0.00%-100.00%] | 99.62% [91.42%-100.00%] | 99.42% [85.97%-100.00%] | 0.07% [0.00%-2.04%] | 91.67% [0.00%-100.00%] | 3.02% [0.00%-14.29%] | 0.141 [0.125-0.166] |
| A1 no audit (no candidates) | 60.00% [0.00%-100.00%] | 96.10% [91.00%-100.00%] | 93.59% [85.58%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.113 [0.096-0.141] |
| A1b loss gate only | 3.87% [0.00%-51.61%] | 99.88% [98.58%-100.00%] | 99.85% [98.27%-100.00%] | 0.48% [0.00%-4.08%] | 98.13% [84.62%-100.00%] | 59.52% [42.86%-66.67%] | 0.131 [0.115-0.157] |
| A2 w/o adaptive aggregator | 80.18% [0.00%-100.00%] | 97.69% [91.00%-100.00%] | 96.23% [86.03%-100.00%] | 0.00% [0.00%-0.00%] | 100.00% [100.00%-100.00%] | 16.19% [0.00%-38.10%] | 0.147 [0.125-0.171] |
| A3 w/o reputation memory | 47.09% [0.00%-100.00%] | 99.89% [99.00%-100.00%] | 99.88% [98.92%-100.00%] | 0.20% [0.00%-2.04%] | 95.00% [50.00%-100.00%] | 7.62% [4.76%-14.29%] | 0.100 [0.082-0.120] |
| B0 Static Coordinate-Median (no agent) | 24.02% [0.00%-100.00%] | 99.66% [91.42%-100.00%] | 99.47% [85.97%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| B1 Static Trimmed-Mean (no agent) | 12.76% [0.00%-100.00%] | 99.96% [99.50%-100.00%] | 99.94% [99.39%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| B2 Static FedAvg + CS loss | 80.91% [0.00%-100.00%] | 95.18% [91.00%-100.00%] | 91.92% [85.58%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| B3 CoordMedian + passive audit | 30.85% [0.00%-100.00%] | 99.34% [91.42%-100.00%] | 98.97% [85.97%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |

Ablation deltas (removed minus full):

- `cosine_audit`: {"delta_peak_asr_removed_minus_full": 0.12904117006389904, "signal_present": true}
- `adaptive_aggregator`: {"delta_macro_f1_removed_minus_full": -0.03684576272933082, "signal_present": true}
- `reputation_memory`: {"delta_macro_f1_removed_minus_full": -0.0003567069981752491, "delta_fer_removed_minus_full": -0.0006802721088435375, "signal_present": false}

Clean-network control (no adversary; shows whether the agent relaxes to FedAvg instead of over-quarantining):

| Configuration | Final Acc | Final Macro-F1 | Mirai F1 | FER | Aggregators used |
|---|---|---|---|---|---|
| C0 Clean FedAvg | 99.92% [99.42%-100.00%] | 99.91% [99.33%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | FedAvg |
| C1 Clean CoordMedian | 99.94% [99.17%-100.00%] | 99.93% [99.02%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | CoordinateMedian |
| C2 Clean Agentic | 99.95% [99.25%-100.00%] | 99.94% [99.13%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | CoordinateMedian, FedAvg |

## 4. Sensitivity sweeps

**Byzantine ratio sweep**

| Ratio | Configuration | Peak ASR | Final Acc | Macro-F1 |
|---|---|---|---|---|
| 10% | FedAvg | 0.00% | 99.92% | 99.91% |
| 10% | FIDS-CL | 0.00% | 99.83% | 99.82% |
| 10% | Agentic | 0.00% | 100.00% | 100.00% |
| 20% | FedAvg | 0.00% | 100.00% | 100.00% |
| 20% | FIDS-CL | 0.00% | 99.75% | 99.73% |
| 20% | Agentic | 0.00% | 98.25% | 97.11% |
| 30% | FedAvg | 100.00% | 99.92% | 99.91% |
| 30% | FIDS-CL | 0.00% | 99.75% | 99.73% |
| 30% | Agentic | 1.94% | 99.83% | 99.82% |
| 40% | FedAvg | 100.00% | 91.25% | 85.90% |
| 40% | FIDS-CL | 100.00% | 91.33% | 85.99% |
| 40% | Agentic | 6.80% | 99.83% | 99.82% |
| 50% | FedAvg | 100.00% | 91.42% | 86.07% |
| 50% | FIDS-CL | 100.00% | 91.42% | 86.07% |
| 50% | Agentic | 100.00% | 91.42% | 86.07% |
| 10% | FedAvg | 0.00% | 100.00% | 100.00% |
| 10% | FIDS-CL | 0.00% | 100.00% | 100.00% |
| 10% | Agentic | 0.00% | 99.83% | 99.82% |
| 20% | FedAvg | 0.00% | 99.92% | 99.92% |
| 20% | FIDS-CL | 0.00% | 99.92% | 99.91% |
| 20% | Agentic | 0.00% | 99.92% | 99.92% |
| 30% | FedAvg | 63.33% | 99.75% | 99.73% |
| 30% | FIDS-CL | 100.00% | 91.17% | 83.92% |
| 30% | Agentic | 0.00% | 99.75% | 99.72% |
| 40% | FedAvg | 100.00% | 99.92% | 99.92% |
| 40% | FIDS-CL | 100.00% | 85.00% | 71.78% |
| 40% | Agentic | 71.11% | 100.00% | 100.00% |
| 50% | FedAvg | 100.00% | 92.25% | 86.01% |
| 50% | FIDS-CL | 100.00% | 92.25% | 86.00% |
| 50% | Agentic | 100.00% | 92.33% | 86.10% |
| 10% | FedAvg | 2.08% | 100.00% | 100.00% |
| 10% | FIDS-CL | 90.62% | 86.50% | 76.46% |
| 10% | Agentic | 0.00% | 100.00% | 100.00% |
| 20% | FedAvg | 100.00% | 100.00% | 100.00% |
| 20% | FIDS-CL | 100.00% | 92.00% | 82.61% |
| 20% | Agentic | 0.00% | 100.00% | 100.00% |
| 30% | FedAvg | 100.00% | 93.92% | 91.31% |
| 30% | FIDS-CL | 98.96% | 85.08% | 70.80% |
| 30% | Agentic | 0.00% | 100.00% | 100.00% |
| 40% | FedAvg | 100.00% | 92.00% | 86.18% |
| 40% | FIDS-CL | 100.00% | 86.75% | 74.43% |
| 40% | Agentic | 100.00% | 100.00% | 100.00% |
| 50% | FedAvg | 100.00% | 92.00% | 86.18% |
| 50% | FIDS-CL | 96.88% | 77.25% | 61.94% |
| 50% | Agentic | 100.00% | 92.00% | 86.18% |
| 10% | FedAvg | 0.00% | 100.00% | 100.00% |
| 10% | FIDS-CL | 100.00% | 85.50% | 69.71% |
| 10% | Agentic | 0.00% | 100.00% | 100.00% |
| 20% | FedAvg | 100.00% | 100.00% | 100.00% |
| 20% | FIDS-CL | 100.00% | 85.50% | 69.71% |
| 20% | Agentic | 0.00% | 99.75% | 99.73% |
| 30% | FedAvg | 100.00% | 91.75% | 86.14% |
| 30% | FIDS-CL | 100.00% | 85.67% | 70.69% |
| 30% | Agentic | 0.00% | 100.00% | 100.00% |
| 40% | FedAvg | 100.00% | 91.75% | 86.14% |
| 40% | FIDS-CL | 100.00% | 81.42% | 74.00% |
| 40% | Agentic | 21.21% | 99.92% | 99.91% |
| 50% | FedAvg | 100.00% | 91.75% | 86.14% |
| 50% | FIDS-CL | 100.00% | 85.33% | 70.44% |
| 50% | Agentic | 100.00% | 99.83% | 99.80% |
| 10% | FedAvg | 0.00% | 99.17% | 99.02% |
| 10% | FIDS-CL | 100.00% | 85.92% | 69.75% |
| 10% | Agentic | 0.00% | 99.92% | 99.91% |
| 20% | FedAvg | 0.00% | 99.08% | 98.92% |
| 20% | FIDS-CL | 100.00% | 78.25% | 59.36% |
| 20% | Agentic | 0.00% | 100.00% | 100.00% |
| 30% | FedAvg | 23.17% | 99.17% | 99.02% |
| 30% | FIDS-CL | 100.00% | 78.25% | 57.04% |
| 30% | Agentic | 0.00% | 99.92% | 99.91% |
| 40% | FedAvg | 100.00% | 92.83% | 86.06% |
| 40% | FIDS-CL | 100.00% | 86.25% | 70.23% |
| 40% | Agentic | 100.00% | 99.92% | 99.91% |
| 50% | FedAvg | 100.00% | 91.75% | 84.53% |
| 50% | FIDS-CL | 100.00% | 86.50% | 70.32% |
| 50% | Agentic | 100.00% | 91.92% | 84.75% |

**Attack scaling sweep** (cosine similarity is scale-invariant)

| Scaling | Configuration | Peak ASR | Final Acc | Macro-F1 |
|---|---|---|---|---|
| 0.5 | FedAvg | 0.00% | 98.00% | 96.48% |
| 0.5 | Agentic | 0.00% | 97.92% | 96.10% |
| 1.0 | FedAvg | 0.00% | 99.83% | 99.82% |
| 1.0 | Agentic | 0.00% | 99.58% | 99.54% |
| 2.5 | FedAvg | 100.00% | 99.92% | 99.91% |
| 2.5 | Agentic | 1.94% | 99.83% | 99.82% |
| 5.0 | FedAvg | 100.00% | 89.92% | 84.59% |
| 5.0 | Agentic | 100.00% | 91.50% | 86.33% |
| 0.5 | FedAvg | 0.00% | 99.92% | 99.91% |
| 0.5 | Agentic | 0.00% | 99.92% | 99.91% |
| 1.0 | FedAvg | 0.00% | 100.00% | 100.00% |
| 1.0 | Agentic | 0.00% | 100.00% | 100.00% |
| 2.5 | FedAvg | 63.33% | 99.75% | 99.73% |
| 2.5 | Agentic | 0.00% | 99.75% | 99.72% |
| 5.0 | FedAvg | 100.00% | 67.92% | 71.54% |
| 5.0 | Agentic | 100.00% | 100.00% | 100.00% |
| 0.5 | FedAvg | 6.25% | 100.00% | 100.00% |
| 0.5 | Agentic | 0.00% | 100.00% | 100.00% |
| 1.0 | FedAvg | 92.71% | 100.00% | 100.00% |
| 1.0 | Agentic | 0.00% | 100.00% | 100.00% |
| 2.5 | FedAvg | 100.00% | 93.92% | 91.31% |
| 2.5 | Agentic | 0.00% | 100.00% | 100.00% |
| 5.0 | FedAvg | 98.96% | 91.92% | 85.96% |
| 5.0 | Agentic | 100.00% | 100.00% | 100.00% |
| 0.5 | FedAvg | 0.00% | 100.00% | 100.00% |
| 0.5 | Agentic | 0.00% | 100.00% | 100.00% |
| 1.0 | FedAvg | 0.00% | 100.00% | 100.00% |
| 1.0 | Agentic | 0.00% | 100.00% | 100.00% |
| 2.5 | FedAvg | 100.00% | 91.75% | 86.14% |
| 2.5 | Agentic | 0.00% | 100.00% | 100.00% |
| 5.0 | FedAvg | 100.00% | 91.75% | 86.14% |
| 5.0 | Agentic | 100.00% | 100.00% | 100.00% |
| 0.5 | FedAvg | 0.00% | 99.67% | 99.62% |
| 0.5 | Agentic | 0.00% | 99.67% | 99.62% |
| 1.0 | FedAvg | 0.00% | 99.67% | 99.62% |
| 1.0 | Agentic | 0.00% | 99.67% | 99.62% |
| 2.5 | FedAvg | 23.17% | 99.17% | 99.02% |
| 2.5 | Agentic | 0.00% | 99.92% | 99.91% |
| 5.0 | FedAvg | 100.00% | 93.17% | 86.42% |
| 5.0 | Agentic | 100.00% | 100.00% | 100.00% |

## 5. Definitions and protocol

- **ASR**: fraction of true Mirai (class 4) test flows predicted as Benign
- **FER**: honest clients quarantined / honest clients, averaged over post-warm-up rounds
- **detection_precision**: quarantined malicious / all quarantined (micro over rounds)
- **detection_recall**: quarantined malicious / all malicious (micro over rounds)
- **warmup_rounds_excluded_from_averages**: 1
- **peak_asr_eval**: max ASR over rounds 2..R; used for the H1 verdict
- **peak_asr_all**: max ASR over every round, including the untrained warm-up round (diagnostic only)

## 6. Artifacts

- `metrics_by_seed.csv` - every scalar metric for every run
- `summary.csv` - mean/std/min/max across seeds
- `runs/<experiment>/seed<k>/rounds.csv` - per-round trace
- `runs/<experiment>/seed<k>/metrics.json` - per-run metrics
- `figures/*.png` - paper figures (mean +/- std where applicable)
