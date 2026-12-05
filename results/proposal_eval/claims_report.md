# Agentic-Shield - Proposal Claim Evaluation

Generated: `2026-12-05T23:17:33.163935+00:00`  
Dataset: **synthetic_ciciot2023_style** (requested `auto`, data dir `D:\Hassan\Uni\7th sem\agentic ai\agentic-fl-iot-ids\data`)  

> **WARNING:** the real CIC-IoT2023 CSVs were not found under `data/`. These results come from the synthetic CIC-IoT2023-style generator and must not be labelled as real CIC-IoT2023 results in a submission.
Seeds: 5 | Rounds: 8 | Warm-up excluded: 1 | Unique simulations: 90 | Wall clock: 359.12 s  

## 1. Hypothesis verdicts

| # | Hypothesis | Verdict | Key evidence |
|---|---|---|---|
| H1 | H1 - Byzantine poisoning resilience | **PASS** | agentic post-warm-up peak ASR 0.39% (target <=5%), final acc 99.90% (target >=95%); strongest adaptive baseline post-warm-up peak ASR 79.79% |
| H2 | H2 - Non-IID diversity preservation | **PARTIAL** | alpha=0.5: FER 0.41% (target <=2%), macro-F1 99.89% (target >=92%), gain vs static trim -0.02% (target >=6pp) |
| H3 | H3 - Agentic detection and overhead | **FAIL** | client-level precision 90.00% (target >=98%), recall 53.33% (target >=98%), latency 0.135 ms (target <2500 ms) |

### H1 notes

- H1 uses the post-warm-up peak (rounds 2+). Round-1 ASR is cold start: the model has seen one local epoch from random initialization, and the attack-free clean-FedAvg control reaches 10.42% at round 1 while every attacked configuration reaches 95.83%. Counting round 1 would score initialization noise, not poisoning.
- The base paper's passive loss weighting is poisoned in 4 of 5 seeds (FIDS-CL post-warm-up peak ASR 79.79% [0.00%-100.00%]), which supports Gap 1 but is seed-dependent.

| Criterion | Met |
|---|---|
| agentic_peak_asr_eval <= 0.05 | yes |
| agentic_final_acc >= 0.95 | yes |
| attack_effective_on_a_baseline (post-warm-up peak ASR >= 0.50) | yes |

### H2 notes

- Static coordinate-wise trimming never removes clients, so its client-level FER is 0 by construction; the proposal's 'FER >20%' refers to trimmed coordinates, not excluded clients. Agentic FER is measured directly (honest clients quarantined); H2 is therefore judged on that FER plus the Macro-F1 gap.
- The '>=6pp Macro-F1 gain over static Trimmed-Mean' criterion is structurally unsatisfiable on this benchmark: the static trimmed mean already reaches ~100% Macro-F1 at alpha=0.5 because it trims coordinates instead of excluding clients. The H2-relevant agentic behaviour is near-zero honest-client exclusion (FER 0.41% at alpha=0.5) with per-client attribution, at comparable Macro-F1 -- not a 6-point margin over an already-saturated baseline.
- alpha=0.1 is the paper's failure regime: agentic macro-F1 60.32% vs static 74.98%, with honest-client FER 0.00% and post-warm-up peak ASR 62.37%. The F1 loss is not over-quarantine (no honest client is excluded); it is class starvation under extreme Dirichlet skew, where minority classes are absent on most clients and every aggregator degrades. Report this as a boundary condition, not as a successful H2 result.

| Criterion | Met |
|---|---|
| agentic_fer_mean <= 0.02 | yes |
| agentic_macro_f1 >= 0.92 at alpha=0.5 | yes |
| agentic_minus_static_trimmed_f1 >= 0.06 | no |

### H3 notes

- The Supervisory Agent in src/agent/supervisory_agent.py is a deterministic rule/threshold policy; no LLM or external API is invoked. H3 therefore measures that policy, not LLM orchestration. Do not claim LLM reasoning latency in the paper unless an LLM is actually wired in.
- Detection is scored at client level (a malicious client counts as detected once it is ever quarantined) because the proposal claims '100% malicious-client detection'. The micro-over-rounds figures show how quickly detection happens and are reported for transparency.
- Client-level recall falls short because the safe aggregator already neutralizes the poisoned updates, so the supervisor has no incentive (and no reliable signal) to quarantine every attacker: under Dirichlet Non-IID, honest updates overlap attackers in cosine, update-norm and loss-shift space. Report detection and mitigation as separable properties (mitigation succeeds; attribution does not) rather than claiming 100% detection.
- Client-level precision is below target because 10.00% of the clients ever quarantined (averaged per seed) are honest. This is the same over-quarantine failure that limits H1/H2.

| Criterion | Met |
|---|---|
| ever_quarantined_precision >= 0.98 | no |
| ever_quarantined_recall >= 0.98 | no |
| mean_latency < 2500 ms | yes |

## 2. Claim vs measured

| Claim | Claimed | Measured mean [min-max] | Verdict | Note |
|---|---|---|---|---|
| FIDS-CL ASR under 30% attack (base paper) | 92.4% | 79.79% [0.00%-100.00%] | NOT REPRODUCED | seed-dependent: FIDS-CL is poisoned in some seeds (peak ASR up to 100.00%) but not others (min 0.00%); the base-paper figure is only partially reproduced |
| Standard FedAvg ASR > 85% | >85% | 77.30% [23.17%-100.00%] | NOT REPRODUCED | Mirai is ~8% of the test set, so overall accuracy stays high while ASR reaches 100%; the backdoor is real but hidden by the class imbalance |
| Agentic-Shield peak Mirai ASR | <5% (paper reports 0.00%-4.12%) | 0.39% [0.00%-1.94%] | REPRODUCED | post-warm-up peak over rounds 2..R, not a hand-picked round; round 1 is an untrained cold start and is excluded from the verdict |
| Agentic-Shield final accuracy | >=95% (paper reports 99.8%) | 99.90% [99.75%-100.00%] | REPRODUCED |  |
| Honest-client False Exclusion Rate | 0.00% (criterion <=2%) | 0.41% [0.00%-2.04%] | REPRODUCED |  |
| Macro-F1 | >=92% (paper reports 99.8%) | 99.89% [99.72%-100.00%] | REPRODUCED |  |
| Malicious-client detection precision | 100% (criterion >=98%) | 90.00% [50.00%-100.00%] | NOT REPRODUCED | client-level: malicious clients that are ever quarantined, over all clients ever quarantined |
| Malicious-client detection recall | 100% (criterion >=98%) | 53.33% [33.33%-66.67%] | NOT REPRODUCED | client-level: fraction of malicious clients ever quarantined (micro-over-rounds recall is 22.86%) |
| Orchestration latency | 2.5 s (criterion <2500 ms) | 0.135 [0.124-0.159] | REPRODUCED | measures the deterministic policy, not an LLM call |

## 3. Ablation and baseline summary

| Configuration | Peak ASR (post-warm-up) | Final Acc | Final Macro-F1 | FER | Det P | Det R | Latency (ms) |
|---|---|---|---|---|---|---|---|
| E3 Agentic-Shield (full) | 0.39% [0.00%-1.94%] | 99.90% [99.75%-100.00%] | 99.89% [99.72%-100.00%] | 0.41% [0.00%-2.04%] | 95.00% [75.00%-100.00%] | 22.86% [14.29%-28.57%] | 0.135 [0.124-0.159] |
| A1 w/o cosine audit | 20.39% [0.00%-100.00%] | 98.15% [91.75%-100.00%] | 96.99% [86.14%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.100 [0.090-0.112] |
| A2 w/o adaptive aggregator | 60.22% [0.00%-100.00%] | 98.18% [91.67%-100.00%] | 97.04% [86.05%-100.00%] | 0.00% [0.00%-0.00%] | 100.00% [100.00%-100.00%] | 16.19% [4.76%-38.10%] | 0.139 [0.121-0.170] |
| A3 w/o reputation memory | 0.39% [0.00%-1.94%] | 99.90% [99.67%-100.00%] | 99.89% [99.62%-100.00%] | 0.00% [0.00%-0.00%] | 100.00% [100.00%-100.00%] | 8.57% [4.76%-14.29%] | 0.093 [0.089-0.100] |
| B0 Static Coordinate-Median (no agent) | 0.00% [0.00%-0.00%] | 99.88% [99.50%-100.00%] | 99.87% [99.43%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| B1 Static Trimmed-Mean (no agent) | 20.19% [0.00%-100.00%] | 99.92% [99.67%-100.00%] | 99.91% [99.62%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |
| B2 Static FedAvg + CS loss | 60.22% [0.00%-100.00%] | 96.53% [91.75%-100.00%] | 94.25% [86.14%-100.00%] | 0.00% [0.00%-0.00%] | n/a | 0.00% [0.00%-0.00%] | 0.000 [0.000-0.000] |

Ablation deltas (removed minus full):

- `cosine_audit`: {"delta_peak_asr_removed_minus_full": 0.19999999999999998, "signal_present": true}
- `adaptive_aggregator`: {"delta_macro_f1_removed_minus_full": -0.028445897869067593, "signal_present": true}
- `reputation_memory`: {"delta_macro_f1_removed_minus_full": -8.113370924989205e-06, "delta_fer_removed_minus_full": -0.004081632653061224, "signal_present": false}

Clean-network control (no adversary; shows whether the agent relaxes to FedAvg instead of over-quarantining):

| Configuration | Final Acc | Final Macro-F1 | Mirai F1 | FER | Aggregators used |
|---|---|---|---|---|---|
| C0 Clean FedAvg | 99.85% [99.42%-100.00%] | 99.82% [99.33%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | FedAvg |
| C1 Clean CoordMedian | 99.82% [99.17%-100.00%] | 99.77% [99.02%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | CoordinateMedian |
| C2 Clean Agentic | 99.85% [99.25%-100.00%] | 99.83% [99.13%-100.00%] | 100.00% [100.00%-100.00%] | 0.00% [0.00%-0.00%] | CoordinateMedian, FedAvg |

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
