# Development Log: Agentic-Shield (AI4015 Phase 2)

**Project Code:** G2-06  
**Refined Title:** Agentic-Shield: An Autonomous Agent-Orchestrated Byzantine-Robust Federated Learning Framework for Adaptive IoT Intrusion Detection  
**Supervisor:** Meemon Khan  

This log documents the iterative engineering progression of Agentic-Shield, detailing observed system failures, architectural revisions, and measured empirical effects across the development lifecycle.

---

## Iteration 1: Establishing the Non-IID Baseline & Threat Model
* **Date:** 2026-10-25
* **Observed Limitation / Failure:**
  The initial baseline implementation trained standard Federated Averaging (FedAvg) across 10 distributed IoT edge nodes with private Dirichlet non-IID partitions ($\alpha = 0.5$). When an adversary compromised 30% of nodes (Clients 0, 1, 2) executing targeted label-flipping (Mirai-greeth_flood $\to$ Benign), standard FedAvg suffered catastrophic vulnerability:
  * Global classification accuracy dropped from 96.2% to 68.4%.
  * Backdoor Attack Success Rate (ASR) reached 88.6%, meaning Mirai botnet intrusions were almost completely misclassified as safe benign traffic.
* **Engineering Change Made:**
  Formulated Layer 2 Telemetry Extraction on the server: extracted pairwise parameter cosine similarity matrices $S_{ij} = \frac{\Delta W_i \cdot \Delta W_j}{\|\Delta W_i\| \|\Delta W_j\|}$ and validation loss shifts on an audit probe without inspecting raw edge data.
* **Measured Effect:**
  Empirical inspection revealed that compromised updates consistently exhibited negative or severely depressed pairwise cosine similarities ($\bar{S}_{\text{malicious}} \in [-0.48, -0.25]$) relative to honest consensus ($\bar{S}_{\text{honest}} \in [0.75, 0.94]$).

---

## Iteration 2: Static Outlier Trimming vs. Non-IID Diversity (False Exclusion Failure)
* **Date:** 2026-10-31
* **Observed Limitation / Failure:**
  To mitigate the poisoning observed in Iteration 1, we first tested a conventional static robust aggregator: coordinate-wise Trimmed-Mean ($\beta = 0.20$). While this reduced Mirai ASR to 24.5%, it induced a severe secondary failure under high Dirichlet data skew ($\alpha = 0.1$ and $\alpha = 0.5$):
  * Honest edge nodes monitoring specialized devices (e.g., Client 7 monitoring web traffic with rare brute-force flows) exhibited legitimate statistical gradient divergence.
  * Static coordinate-wise trimming indiscriminately clipped these legitimate gradient dimensions, resulting in a high False Exclusion Rate ($\text{FER} > 15\%$) for honest clients.
  * Detection Macro-F1 on minority attack classes fell from 92.1% to 80.4%.
* **Engineering Change Made:**
  Replaced static outlier cutoffs with an adaptive two-stage defense: (i) an episodic trust memory vector $R \in [0, 1]^N$ with momentum and exponential decay, and (ii) an autonomous agent tool `tool_select_aggregation()` that dynamically switches operators between FedAvg, TrimmedMean, and CoordinateMedian based on real-time empirical threat assessment.
* **Measured Effect:**
  Under the adaptive policy, honest non-IID clients with low initial cosine alignment are preserved because their validation loss trajectory is benign, dropping the False Exclusion Rate (FER) to $0.0\%$. Minority class Macro-F1 recovered to $93.8\%$.

---

## Iteration 3: Edge Case Recovery & Safety Fallback Mechanism
* **Date:** 2026-11-04
* **Observed Limitation / Failure:**
  During stress-testing under extreme Byzantine conditions (e.g., sudden coordinated Sybil collusion where all clients exhibit low mutual agreement), the supervisory agent triggered quarantine on all 10 clients simultaneously. This caused the central server to encounter an empty parameter tensor, resulting in a zero-division runtime exception in the aggregation engine.
* **Engineering Change Made:**
  Implemented an autonomous verification and recovery mechanism within `AutonomousSupervisoryAgent.orchestrate_round()`:
  * Added a verification check: if $\text{len}(\text{active\_clients}) == 0$, the agent catches the edge condition, logs a high-priority `VERIFICATION ALERT`, and executes an automatic fallback retaining the top-2 highest-reputation nodes while quarantining the rest.
  * Augmented the agent contract to enforce dynamic strategy degradation to `CoordinateMedian` during high-threat rounds.
* **Measured Effect:**
  Zero aggregation crashes across 100 consecutive stress rounds. The system autonomously recovers and sustains global model updates even under severe transient synchronization disruptions.

---

## Iteration 4: Full Multi-Tool Agentic Guardian & Performance Benchmarking
* **Date:** 2026-11-08
* **Observed Limitation / Failure:**
  Evaluating the base paper (*Lin et al., IEEE IoT-J 2025*) confirmed that its dynamic weight aggregation mechanism relies solely on passive loss reporting. When Byzantine clients report smooth loss reductions, Lin et al.'s formula rewards them with higher aggregation weights, accelerating model corruption (ASR $> 90\%$).
* **Engineering Change Made:**
  Finalized the full Agentic-Shield architecture: integrating the 4-tool diagnostic suite (`audit_cosine`, `update_reputation`, `quarantine`, `select_aggregation`) into a unified perception-reasoning-action loop with structured JSON decision logging.
* **Measured Effect:**
  * Global Intrusion Accuracy: $> 95.0\%$.
  * Backdoor Attack Success Rate (ASR): restricted to $< 5.0\%$ under 30% Byzantine client compromise.
  * Agent Orchestration Overhead: $< 1.5$ ms per global round.
  * 100% tool invocation success rate with verifiable diagnostic trajectories.
