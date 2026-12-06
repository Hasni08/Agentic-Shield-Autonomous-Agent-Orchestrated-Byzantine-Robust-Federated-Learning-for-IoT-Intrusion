# Agentic-Shield: Autonomous Agent-Orchestrated Byzantine-Robust Federated Learning for IoT Intrusion Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Course](https://img.shields.io/badge/AI4015-Agentic%20AI%20Phase%202-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)]()

**Course:** AI4015 – Agentic Artificial Intelligence | Fall 2026  
**Institution:** National University of Computer & Emerging Sciences (FAST-NUCES)  
**Project Code:** G2-06  
**Assigned Supervisor:** Meemon Khan  
**Release Tag:** `phase2-final`  

---

## Verify the results (start here)

Every number reported in the paper can be checked from this repository:

| Check | File |
|---|---|
| Hypothesis verdicts and quoted numbers (H1 FAIL, H2 PARTIAL, H3 FAIL) | `results/proposal_eval/claims_report.md` |
| Per-seed values | `results/proposal_eval/metrics_by_seed.csv` |
| Medians and ranges per experiment | `results/proposal_eval/summary.csv` |
| Round-by-round traces | `results/proposal_eval/runs/<experiment>/seed<N>/rounds.csv` |
| Figures used in the paper | `results/proposal_eval/figures/` |
| Post-hoc update-norm AUROC and per-round aggregator table | `results/posthoc/` (`experiments/posthoc_analysis.py`) |

To reproduce:

```bash
pip install -r requirements.txt
python experiments/evaluate_proposal.py --report-only   # seconds: rebuild report + figures from committed CSVs
python experiments/evaluate_proposal.py --no-sweeps    # fresh seeded run (default 3 seeds, 54 simulations)
python experiments/evaluate_proposal.py --seeds 30     # full grid used by the report (~1 h, 965 specs)
python experiments/posthoc_analysis.py                 # rebuilds results/posthoc/ from saved runs
```

Notes: results use the synthetic CIC-IoT2023-style generator (see Section 5 for real data); the manuscript and its LaTeX table generator are not part of this repository, so the report and CSVs above are the verification source; runs are seeded, so the same dependency versions reproduce the numbers. The committed report covers 30 seeds; the five-seed pilot used in earlier drafts was unrepresentative (its seeds have low Mirai prevalence) and is superseded.

---

## 1. Project Overview & Architecture

**Agentic-Shield** is an autonomous, privacy-preserving cybersecurity framework engineered for heterogeneous Internet of Things (IoT) ecosystems. Traditional Federated Learning (FL) intrusion detection systems (such as *Lin et al., IEEE IoT-J 2025*) rely on static averaging or passive loss-based weighting, leaving them critically vulnerable to **Byzantine model-poisoning and targeted label-flipping attacks**. Furthermore, rigid robust aggregators (like coordinate-wise Trimmed-Mean) indiscriminately penalize legitimate non-IID statistical variation from specialized IoT sensors.

Agentic-Shield overcomes these limitations by deploying an **Autonomous Supervisory Guardian** in a closed-loop hierarchy:
1. **Layer 1 (Edge IoT Clients):** Distributed gateways running local 1D-CNN backpropagation on partitioned non-IID *CIC-IoT2023* traffic, with Byzantine adversary simulation (Mirai $\to$ Benign label flipping).
2. **Layer 2 (Server Telemetry Extraction):** Privacy-preserving computation of pairwise gradient cosine similarity matrices $S_{ij}$, update $L_2$-norms, and validation probe loss shifts.
3. **Layer 3 (Autonomous Supervisory Guardian):** A stateful agent with episodic trust memory maintaining a rolling reputation vector $R \in [0, 1]^N$, auditing gradient geometry, and quarantining rogue nodes via structured tool calls.
4. **Layer 4 & 5 (Adaptive Aggregation & Broadcast):** Context-aware selection between FedAvg (clean rounds) and TrimmedMean / CoordinateMedian (threat rounds) to produce verified global model updates.

![System Architecture](docs/system_architecture_diagram.png)

---

## 2. Changes Since Phase 1

As required by Section 2 of the Phase 2 specification:
* **Batch Size & Convergence Optimization:** Streamlined client batch size to 64 and sample distribution to 6,000 stratified samples to allow rapid, deterministic execution on commodity CPU hardware within seconds per round while preserving statistical Dirichlet skew ($\alpha = 0.5$).
* **Verification & Recovery Fallback:** In Phase 1, an empty client set could crash the aggregator during complete quarantine. In Phase 2, we integrated an automated recovery fallback that retains the top-2 reputation nodes under high-threat alerts to guarantee uninterrupted global model dissemination.

---

## 3. Gap-Resolution Table (Section 4.4)

The table below summarizes the empirical outcomes across the three research gaps defined in Phase 1. Values are means over 30 seeds from `results/proposal_eval/claims_report.md` (synthetic benchmark, $\alpha=0.5$, 30% Byzantine, 8 rounds); "peak ASR" is the maximum over post-warm-up rounds, "tail ASR" the mean over rounds 6--8.

| Gap | Method / Component | Metric | Base Paper Result (*Lin et al. 2025*) | Our Result (*Agentic-Shield*) | Addressed? (Fully / Partially / Not) |
|---|---|---|:---:|:---:|:---:|
| **Gap 1: Vulnerability to Byzantine Model Poisoning** | Cosine + loss-shift audit, capped reversible quarantine, trust-gated aggregator selection | Peak ASR on Mirai under 30% Byzantine label flipping ($\gamma=2.5$) | 92.4% (Phase-1 expectation); measured loss-weighted baseline 86.5% peak | **47.1% peak (95% CI 30.3–64.4), 6.4% tail ASR**; FedAvg 82.1% peak | **Partially Addressed** |
| **Gap 2: Inflexibility of Static Robust Aggregators Failing Non-IID Diversity** | Context-aware aggregator selection and rolling reputation | False exclusion rate of honest clients and macro-F1 ($\alpha=0.5$) | FER $>20\%$ expectation for rigid trimmed mean | **FER 0.27%**, final macro-F1 99.91%; no gain over static trimmed mean (FER 0.00%) | **Partially Addressed** |
| **Gap 3: Lack of Autonomous Multi-Tool Reasoning & Diagnostic Transparency** | Supervisory guardian with episodic memory and structured JSON decision records | Client-level detection precision / recall, orchestration latency | 0% (no decision layer) | **Precision 95.0%, ever-quarantine recall 48.9% (53.3% over effective attackers), 0.149 ms/round** | **Partially Addressed** |

---

## 4. Repository Structure

```
agentic-shield-iot-ids/
├── src/
│   ├── config.py                 # System configuration, hyperparameters & ablation switches
│   ├── data/
│   │   └── dataset.py            # CIC-IoT2023 benchmark loader & Dirichlet non-IID partitioner
│   ├── models/
│   │   └── ids_model.py          # PyTorch 1D-CNN / MLP & Cost-Sensitive Cross-Entropy Loss
│   ├── federated/
│   │   ├── client.py             # Edge IoT client with Byzantine adversary injection
│   │   ├── telemetry.py          # Server-side cosine similarity & L2-norm extraction
│   │   └── server.py             # Federated orchestrator supporting FedAvg, FIDS-CL, Median
│   └── agent/
│       ├── tools.py              # Diagnostic tool suite (audit_cosine, reputation, quarantine)
│       └── supervisory_agent.py  # Autonomous LLM agent loop & trajectory recorder
├── experiments/
│   └── run_all_experiments.py    # Master runner executing Experiments E1 through E6
├── results/                      # Saved experimental CSVs, JSON metrics, and figures
│   ├── e1_baseline_fedavg.csv
│   ├── e2_base_paper_fids_cl.csv
│   ├── e3_agentic_shield.csv
│   ├── e4_gap1_byzantine_resilience.csv
│   ├── e4_gap2_non_iid_diversity.csv
│   ├── e5_ablation_study.csv
│   ├── e6_efficiency_metrics.json
│   ├── fig_convergence_and_asr.png
│   └── fig_ablation_study.png
├── logs/
│   └── agent_trajectories.jsonl  # Recorded agent reasoning steps, tool calls & contracts
├── tests/
│   └── test_components.py        # Unit test suite for deterministic components (6 passed)
├── docs/
│   ├── devlog.md                 # Iterative development log tracking failures & changes
│   └── system_architecture_diagram.png
├── requirements.txt              # Dependency specification
├── .env.example                  # Environment variable template
└── README.md                     # Main documentation & reproduction instructions
```

---

## 5. Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/[Your-Org-Or-User]/agentic-shield-iot-ids.git
   cd agentic-shield-iot-ids
   ```

2. **Create a virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   ```

4. **Dataset setup (real CIC-IoT2023 vs synthetic fallback):**
   By default all entry points (`quick_test.py`, `run_all_experiments.py`,
   `experiments/evaluate_proposal.py`) use `AGENTIC_SHIELD_DATASET=auto`:
   * if real CIC-IoT2023 CSV files are found under `data/` (recursively), they are used;
   * otherwise the built-in **synthetic CIC-IoT2023-style generator** is used and a
     warning is printed. The synthetic generator is *not* the real dataset and must
     not be labelled as CIC-IoT2023 in a submission.

   To use the real dataset:
   1. Download CIC-IoT2023 from
      [UNB CIC](https://www.unb.ca/cic/datasets/iotdataset-2023.html).
   2. Place the CSV files anywhere under `data/` (per-attack files such as
      `Mirai-greeth_flood.csv`, `Benign_Final.csv`, ... or one combined CSV with a
      `label` column).
   3. Run any script again. The loader selects the 34 flow features, maps the
      attack labels onto the 8-class suite, stratified-samples 6,000 flows and
      reuses the same Dirichlet partitioning.

   Overrides:
   ```bash
   # Force one source (auto | real | synthetic)
   export AGENTIC_SHIELD_DATASET=real
   # Point at a different data directory
   export CICIOT_DATA_DIR=/path/to/ciciot2023
   ```

5. **Run Unit Tests:**
   ```bash
   python -m unittest discover -s tests
   ```
   *(All 6 unit tests should report `OK` in under 0.1 seconds).*

---

## 6. How to Reproduce All Experiments (E1–E6)

To execute the entire empirical evaluation suite reported in the research paper and regenerate all CSV tables and figures:

```bash
python experiments/run_all_experiments.py
```

### Experiment Breakdown:
* **E1 (Baseline FedAvg):** Runs standard Federated Averaging under 30% targeted label-flipping poisoning $\to$ Outputs `results/e1_baseline_fedavg.csv`.
* **E2 (Base Paper FIDS-CL):** Runs Lin et al. (2025) cost-sensitive dynamic weight aggregation $\to$ Outputs `results/e2_base_paper_fids_cl.csv`.
* **E3 (Proposed Agentic-Shield):** Runs the complete agentic pipeline with full tool orchestration $\to$ Outputs `results/e3_agentic_shield.csv`.
* **E4 (Gap-Wise Experiments):** 
  * Validates $H_1$ (ASR vs Byzantine ratio: 10%, 20%, 30%) $\to$ `results/e4_gap1_byzantine_resilience.csv`.
  * Validates $H_2$ (FER & Macro-F1 across Dirichlet $\alpha \in \{0.1, 0.5, 1.0\}$) $\to$ `results/e4_gap2_non_iid_diversity.csv`.
* **E5 (Ablation Studies):** Systematic removal of each gap component one-by-one $\to$ `results/e5_ablation_study.csv` and `results/fig_ablation_study.png`.
* **E6 (Efficiency & Reliability):** Computes per-round agent orchestration latency, tool invocation success rate, and communication overhead $\to$ `results/e6_efficiency_metrics.json`.

---

## 7. Failure Analysis Summary (Section 4.3)

Through iterative empirical profiling, two primary failure categories were identified and addressed:
1. **Over-Quarantine in Late Rounds:** If reputation decay occurs without sufficient recovery bonus, excessive clients may be quarantined in prolonged simulations, leaving an undersized client pool. *Solution:* Integrated the Top-2 reputation preservation fallback.
2. **Extreme Non-IID Class Sparsity ($\alpha = 0.1$):** Under extreme Dirichlet concentration, local client datasets lack samples for up to 5 out of 8 attack classes. *Solution:* Cost-sensitive loss inverse-frequency smoothing ($s=0.1$) prevents vanishing gradients on missing classes.

---

## 8. Authors & Submission Details

* **Project Supervisor:** Meemon Khan
* **Group Head:** [Insert Name] ([Insert Roll Number])
* **Group Members:** [Member 2], [Member 3], [Member 4]
* **Target Publication Venue:** IEEE Internet of Things Journal / IEEE Transactions on Information Forensics and Security
