"""
Autonomous Supervisory Guardian (LLM Agent Loop)
AI4015 Phase 2: Complete Agentic Workflow with Tool Calling,
Episodic Memory, Trajectory Logging, and Verifiable Failure Recovery.
"""

import os
import json
import time
from typing import Dict, List, Optional
from src.config import AgentConfig, AblationConfig
from src.agent.tools import (
    tool_audit_cosine_similarity,
    tool_update_client_reputation,
    tool_quarantine_client,
    tool_select_aggregation
)

class AutonomousSupervisoryAgent:
    def __init__(self, config: AgentConfig, ablation: AblationConfig,
                 num_clients: int = 10, log_path: Optional[str] = None):
        self.config = config
        self.ablation = ablation
        self.num_clients = num_clients
        self.log_path = log_path
        
        # Episodic Trust Memory: Rolling reputation vector R in [0, 1]^N
        self.reputation_vector: Dict[int, float] = {i: 1.0 for i in range(num_clients)}
        self.trajectory_history: List[Dict[str, any]] = []
        self.quarantine_history: Dict[int, List[int]] = {i: [] for i in range(num_clients)}

    def orchestrate_round(self, round_num: int, telemetry: Dict[str, any]) -> Dict[str, any]:
        start_time = time.time()
        
        # State tracking for trajectory logging
        trajectory_step = {
            "round": round_num,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "input_telemetry_summary": {
                "active_client_count": len(telemetry["client_ids"]),
                "global_val_loss": round(telemetry["global_val_loss"], 4)
            },
            "reasoning_steps": [],
            "tool_invocations": [],
            "state_transitions": {},
            "decision_contract": {}
        }
        
        # 1. Perception & Alignment Auditing (Addresses Gap 1)
        if self.ablation.gap1_cosine_audit_enabled:
            audit_result = tool_audit_cosine_similarity(
                mean_peer_similarities=telemetry["mean_peer_similarities"],
                threshold=self.config.cosine_threshold
            )
            suspicious_cids = [item["client_id"] for item in audit_result["suspicious_clients"]]
            trajectory_step["tool_invocations"].append({
                "tool": "tool_audit_cosine_similarity",
                "inputs": {"threshold": self.config.cosine_threshold},
                "outputs": audit_result
            })
            trajectory_step["reasoning_steps"].append(
                f"Audited cross-client cosine similarity. Found {len(suspicious_cids)} anomalous updates pointing opposite consensus."
            )
        else:
            suspicious_cids = []
            trajectory_step["reasoning_steps"].append("Gap 1 ablation active: Cosine similarity audit disabled.")

        # 2. Episodic Reputation Management (Addresses Gap 2 & Gap 3)
        old_reps = dict(self.reputation_vector)
        if self.ablation.gap3_reputation_memory_enabled:
            self.reputation_vector = tool_update_client_reputation(
                current_reputations=self.reputation_vector,
                suspicious_ids=suspicious_cids,
                loss_shifts=telemetry["val_loss_shifts"],
                decay=self.config.reputation_decay,
                penalty=self.config.reputation_penalty,
                bonus=self.config.reputation_bonus
            )
            trajectory_step["tool_invocations"].append({
                "tool": "tool_update_client_reputation",
                "inputs": {"suspicious_ids": suspicious_cids},
                "outputs": {cid: round(val, 3) for cid, val in self.reputation_vector.items()}
            })
            trajectory_step["state_transitions"]["reputation_delta"] = {
                cid: round(self.reputation_vector[cid] - old_reps[cid], 3) for cid in old_reps
            }
        else:
            # Memory disabled: instantaneous thresholding
            for cid in telemetry["client_ids"]:
                self.reputation_vector[cid] = 0.0 if cid in suspicious_cids else 1.0
            trajectory_step["reasoning_steps"].append("Gap 3 ablation active: Episodic reputation memory disabled.")

        # 3. Client Isolation & Quarantine (Addresses Gap 1)
        active_clients, quarantined_clients = tool_quarantine_client(
            reputations=self.reputation_vector,
            threshold=self.config.quarantine_threshold
        )
        trajectory_step["tool_invocations"].append({
            "tool": "tool_quarantine_client",
            "inputs": {"threshold": self.config.quarantine_threshold},
            "outputs": {"active": active_clients, "quarantined": quarantined_clients}
        })
        
        # Robustness & Recovery verification: Never allow zero clients
        if len(active_clients) == 0:
            trajectory_step["reasoning_steps"].append(
                "VERIFICATION ALERT: All clients quarantined. Triggering safety fallback: retaining top-2 reputation nodes."
            )
            sorted_by_rep = sorted(self.reputation_vector.items(), key=lambda x: x[1], reverse=True)
            active_clients = [sorted_by_rep[0][0], sorted_by_rep[1][0]]
            quarantined_clients = [c for c in telemetry["client_ids"] if c not in active_clients]

        # 4. Adaptive Aggregator Selection (Addresses Gap 2)
        threat_count = len(quarantined_clients) + len(suspicious_cids)
        if threat_count >= 3:
            threat_level = "HIGH"
        elif threat_count >= 1:
            threat_level = "MODERATE"
        else:
            threat_level = "LOW"
            
        agg_decision = tool_select_aggregation(
            threat_level=threat_level,
            supported_aggregators=self.config.supported_aggregators,
            ablation_enabled=self.ablation.gap2_adaptive_agg_enabled,
            fallback_operator=self.ablation.default_aggregation_fallback
        )
        trajectory_step["tool_invocations"].append({
            "tool": "tool_select_aggregation",
            "inputs": {"threat_level": threat_level},
            "outputs": agg_decision
        })
        
        # 5. Formulate Structured Decision Contract
        latency = time.time() - start_time
        decision_contract = {
            "round": round_num,
            "threat_assessment": threat_level,
            "vetted_client_ids": active_clients,
            "quarantined_client_ids": quarantined_clients,
            "aggregation_strategy": agg_decision["selected_strategy"],
            "aggregation_params": agg_decision["params"],
            "decision_latency_sec": round(latency, 4),
            "audit_justification": f"Assessed threat level as {threat_level}. {agg_decision['reason']}. Vetted {len(active_clients)}/{self.num_clients} nodes."
        }
        
        trajectory_step["decision_contract"] = decision_contract
        self.trajectory_history.append(trajectory_step)
        
        # Append to log file if specified
        if self.log_path:
            self._save_log_step(trajectory_step)
            
        return decision_contract

    def _save_log_step(self, step: Dict[str, any]):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(step) + "\n")
