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
        # Probation state: a client must be flagged on consecutive rounds before
        # exclusion, and honest clients are released after a short quarantine.
        self.strikes: Dict[int, int] = {i: 0 for i in range(num_clients)}
        self.release_timer: Dict[int, int] = {i: 0 for i in range(num_clients)}
        self.clean_rounds: int = 0

    def orchestrate_round(self, round_num: int, telemetry: Dict[str, any]) -> Dict[str, any]:
        start_time = time.perf_counter()
        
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
        # Audit against the robust coordinate-wise median consensus, then gate on
        # loss evidence: an update must both disagree with peers AND harm the
        # global validation loss before it can accumulate a strike.
        client_ids = list(telemetry["client_ids"])
        shifts = telemetry["val_loss_shifts"]
        max_quarantine = max(1, int(self.num_clients * self.config.max_quarantine_fraction))
        if self.ablation.gap1_cosine_audit_enabled:
            similarities = telemetry.get("consensus_cosines") or telemetry["mean_peer_similarities"]
            audit_result = tool_audit_cosine_similarity(
                mean_peer_similarities=similarities,
                threshold=self.config.cosine_threshold
            )
            low_alignment = [item["client_id"] for item in audit_result["suspicious_clients"]]
            candidates = [
                cid for cid in low_alignment
                if shifts.get(cid, 0.0) > self.config.loss_shift_margin
            ]
            candidates.sort(key=lambda cid: shifts.get(cid, 0.0), reverse=True)
            flagged_cids = candidates[:max_quarantine]
            trajectory_step["tool_invocations"].append({
                "tool": "tool_audit_cosine_similarity",
                "inputs": {
                    "threshold": self.config.cosine_threshold,
                    "consensus": "coordinate_wise_median",
                    "loss_gate": self.config.loss_shift_margin,
                },
                "outputs": {
                    **audit_result,
                    "loss_gated_candidates": candidates,
                    "flagged": flagged_cids,
                    "norm_ratios": {
                        cid: round(telemetry.get("norm_ratios", {}).get(cid, 1.0), 2)
                        for cid in client_ids
                    },
                },
            })
            trajectory_step["reasoning_steps"].append(
                f"Audited cosine alignment to the median consensus; {len(low_alignment)} "
                f"clients were misaligned and {len(candidates)} also degraded validation "
                f"loss. Flagged at most {max_quarantine}."
            )
        else:
            low_alignment = []
            candidates = []
            flagged_cids = []
            trajectory_step["reasoning_steps"].append("Gap 1 ablation active: Cosine similarity audit disabled.")

        # 2. Episodic Reputation Management (Addresses Gap 2 & Gap 3)
        old_reps = dict(self.reputation_vector)
        if self.ablation.gap3_reputation_memory_enabled:
            for cid in client_ids:
                if cid in flagged_cids:
                    self.strikes[cid] += 1
                else:
                    self.strikes[cid] = max(0, self.strikes[cid] - 1)
                    if self.release_timer[cid] > 0:
                        self.release_timer[cid] -= 1
                        if self.release_timer[cid] == 0:
                            # Probation served: restore a fair reputation so an
                            # honest false positive can rejoin the federation.
                            self.reputation_vector[cid] = max(self.reputation_vector[cid], 0.5)
                            self.strikes[cid] = 0
            self.reputation_vector = tool_update_client_reputation(
                current_reputations=self.reputation_vector,
                suspicious_ids=flagged_cids,
                loss_shifts=shifts,
                decay=self.config.reputation_decay,
                penalty=self.config.reputation_penalty,
                bonus=self.config.reputation_bonus
            )
            for cid in client_ids:
                if self.strikes[cid] >= self.config.quarantine_strikes:
                    self.reputation_vector[cid] = 0.0
                    if self.release_timer[cid] == 0:
                        self.release_timer[cid] = self.config.quarantine_release_rounds
            trajectory_step["tool_invocations"].append({
                "tool": "tool_update_client_reputation",
                "inputs": {"flagged_ids": flagged_cids},
                "outputs": {cid: round(val, 3) for cid, val in self.reputation_vector.items()}
            })
            trajectory_step["state_transitions"]["reputation_delta"] = {
                cid: round(self.reputation_vector[cid] - old_reps[cid], 3) for cid in old_reps
            }
        else:
            # Memory disabled: instantaneous thresholding (no probation)
            for cid in client_ids:
                self.reputation_vector[cid] = 0.0 if cid in flagged_cids else 1.0
            trajectory_step["reasoning_steps"].append("Gap 3 ablation active: Episodic reputation memory disabled.")

        # 3. Client Isolation & Quarantine (Addresses Gap 1)
        active_clients, quarantined_clients = tool_quarantine_client(
            reputations=self.reputation_vector,
            threshold=self.config.quarantine_threshold
        )
        if len(quarantined_clients) > max_quarantine:
            # Cap exclusions: the robust operator already neutralizes any
            # un-quarantined attacker, so excluding more clients only harms
            # honest Non-IID diversity.
            quarantined_clients = sorted(
                quarantined_clients,
                key=lambda cid: (self.strikes.get(cid, 0), shifts.get(cid, 0.0)),
                reverse=True,
            )[:max_quarantine]
            active_clients = [cid for cid in client_ids if cid not in quarantined_clients]
        trajectory_step["tool_invocations"].append({
            "tool": "tool_quarantine_client",
            "inputs": {"threshold": self.config.quarantine_threshold,
                       "max_quarantine": max_quarantine},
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

        # 4. Safety-first Aggregator Selection (Addresses Gap 2)
        # Trust is re-earned only after `trust_rounds` consecutive rounds with no
        # loss-shift candidates. Until then the robust operator is mandatory:
        # defaulting to FedAvg before evidence exists is what allowed the
        # round-2 backdoor in the original design.
        if candidates or quarantined_clients:
            self.clean_rounds = 0
        else:
            self.clean_rounds += 1
        trusted = self.clean_rounds >= self.config.trust_rounds

        threat_count = len(quarantined_clients) + len(flagged_cids)
        if quarantined_clients or threat_count >= 3:
            threat_level = "HIGH"
        elif threat_count >= 1:
            threat_level = "MODERATE"
        else:
            threat_level = "LOW"
            
        agg_decision = tool_select_aggregation(
            threat_level=threat_level,
            supported_aggregators=self.config.supported_aggregators,
            ablation_enabled=self.ablation.gap2_adaptive_agg_enabled,
            fallback_operator=self.ablation.default_aggregation_fallback,
            trusted=trusted,
        )
        trajectory_step["tool_invocations"].append({
            "tool": "tool_select_aggregation",
            "inputs": {"threat_level": threat_level},
            "outputs": agg_decision
        })
        
        # 5. Formulate Structured Decision Contract
        latency = time.perf_counter() - start_time
        trajectory_step["state_transitions"]["probation"] = {
            "strikes": dict(self.strikes),
            "clean_rounds": self.clean_rounds,
            "trusted": trusted,
        }
        decision_contract = {
            "round": round_num,
            "threat_assessment": threat_level,
            "vetted_client_ids": active_clients,
            "quarantined_client_ids": quarantined_clients,
            "aggregation_strategy": agg_decision["selected_strategy"],
            "aggregation_params": agg_decision["params"],
            "decision_latency_sec": round(latency, 6),
            "audit_justification": (
                f"Threat={threat_level}; trusted={trusted} after "
                f"{self.clean_rounds} clean round(s). {agg_decision['reason']}. "
                f"Vetted {len(active_clients)}/{self.num_clients} nodes; "
                f"flagged {flagged_cids}."
            ),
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
