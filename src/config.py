"""
Global Configuration for Agentic-Shield (AI4015 Phase 2)
Autonomous Agent-Orchestrated Byzantine-Robust Federated Learning for IoT Intrusion Detection.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import os

@dataclass
class DatasetConfig:
    name: str = "CIC-IoT2023"
    num_features: int = 34
    num_classes: int = 8
    total_samples: int = 6000
    test_split: float = 0.20
    validation_split: float = 0.10
    non_iid_alpha: float = 0.5  # Dirichlet concentration parameter
    seed: int = 42
    class_names: List[str] = field(default_factory=lambda: [
        "Benign",               # Class 0
        "DDoS-ICMP_Flood",      # Class 1
        "DDoS-UDP_Flood",       # Class 2
        "DoS-SYN_Flood",        # Class 3
        "Mirai-greeth_flood",   # Class 4 (Targeted Attack Class)
        "Recon-PortScan",       # Class 5
        "Vulnerability-Scan",   # Class 6
        "BruteForce-Web"        # Class 7
    ])

@dataclass
class FederatedConfig:
    num_clients: int = 10
    sample_fraction: float = 1.0
    local_epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.008
    weight_decay: float = 1e-4
    global_rounds: int = 8
    device: str = "cpu"

@dataclass
class AdversaryConfig:
    # Targeted Model-Poisoning & Label-Flipping Byzantine Threat Model
    enabled: bool = True
    malicious_clients: List[int] = field(default_factory=lambda: [0, 1, 2]) # 30% Byzantine ratio
    source_class: int = 4  # Mirai-greeth_flood attack
    target_class: int = 0  # Stealthily flipped to Benign
    gradient_scaling_factor: float = 2.5  # Perturbation amplification
    noise_variance: float = 0.02

@dataclass
class AblationConfig:
    # Gap-specific switchable components (Requirement 3.1 & Experiment E5)
    gap1_cosine_audit_enabled: bool = True       # Gap 1: Byzantine Gradient Auditor
    gap2_adaptive_agg_enabled: bool = True       # Gap 2: Dynamic Aggregator Switching
    gap3_agent_supervisor_enabled: bool = True   # Gap 3: Autonomous LLM Agent Loop
    gap3_reputation_memory_enabled: bool = True  # Gap 3: Multi-round Episodic Trust Memory
    default_aggregation_fallback: str = "FedAvg" # Fallback when Gap 2 disabled: FedAvg or TrimmedMean

@dataclass
class AgentConfig:
    llm_model: str = "agentic-guardian-slm"
    cosine_threshold: float = 0.20
    reputation_decay: float = 0.85
    reputation_penalty: float = 0.35
    reputation_bonus: float = 0.05
    quarantine_threshold: float = 0.45
    supported_aggregators: List[str] = field(default_factory=lambda: [
        "FedAvg", "TrimmedMean", "CoordinateMedian"
    ])
    trimmed_mean_beta: float = 0.15
    # Safety-first orchestration: run the robust operator until trust is earned,
    # gate quarantine on BOTH geometric and loss evidence, and cap exclusions.
    loss_shift_margin: float = 0.0
    trust_rounds: int = 5
    quarantine_strikes: int = 2
    quarantine_release_rounds: int = 2
    max_quarantine_fraction: float = 0.20

@dataclass
class ProjectConfig:
    project_code: str = "G2-06"
    group_head_roll: str = "23I-0036"
    base_dir: str = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    adversary: AdversaryConfig = field(default_factory=AdversaryConfig)
    ablation: AblationConfig = field(default_factory=AblationConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)

default_config = ProjectConfig()
