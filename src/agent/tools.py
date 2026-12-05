"""
Agentic Diagnostic Tool Suite (AI4015 Phase 2)
Provides deterministic tools for the Supervisory Agent to audit telemetry,
manage reputation, quarantine compromised nodes, and select aggregation rules.
"""

from typing import Dict, List, Tuple
import numpy as np

def tool_audit_cosine_similarity(mean_peer_similarities: Dict[int, float],
                                 threshold: float = 0.20) -> Dict[str, any]:
    """
    Tool 1: Audits geometric alignment of client gradient updates against peer consensus.
    Addresses Gap 1: Catastrophic Byzantine Poisoning Vulnerability.
    """
    suspicious_clients = []
    normal_clients = []
    
    for cid, sim in mean_peer_similarities.items():
        if sim < threshold:
            suspicious_clients.append({
                "client_id": cid,
                "mean_similarity": float(sim),
                "reason": f"Cosine similarity {sim:.3f} is below safety threshold {threshold:.3f}"
            })
        else:
            normal_clients.append(cid)
            
    return {
        "status": "success",
        "suspicious_count": len(suspicious_clients),
        "suspicious_clients": suspicious_clients,
        "aligned_clients": normal_clients
    }

def tool_update_client_reputation(current_reputations: Dict[int, float],
                                  suspicious_ids: List[int],
                                  loss_shifts: Dict[int, float],
                                  decay: float = 0.85,
                                  penalty: float = 0.35,
                                  bonus: float = 0.05) -> Dict[int, float]:
    """
    Tool 2: Stateful trust management updating rolling client reputation vector.
    Addresses Gap 2: Balances Poisoning Defense against Non-IID Diversity.
    """
    updated_reputations = {}
    for cid, rep in current_reputations.items():
        if cid in suspicious_ids:
            # Check if loss shift is unusually positive (degrading global model)
            loss_spike = max(0.0, loss_shifts.get(cid, 0.0))
            active_penalty = penalty * (1.0 + min(loss_spike * 2.0, 1.0))
            new_rep = max(0.0, rep * decay - active_penalty)
        else:
            # Reward honest consistent convergence
            new_rep = min(1.0, rep + bonus)
        updated_reputations[cid] = float(new_rep)
    return updated_reputations

def tool_quarantine_client(reputations: Dict[int, float],
                           threshold: float = 0.45) -> Tuple[List[int], List[int]]:
    """
    Tool 3: Isolates rogue nodes whose trust score falls below safety threshold.
    Addresses Gap 1: Neutralizes poisoned model injection.
    """
    quarantined = []
    active = []
    for cid, rep in reputations.items():
        if rep < threshold:
            quarantined.append(cid)
        else:
            active.append(cid)
    return active, quarantined

def tool_select_aggregation(threat_level: str,
                            supported_aggregators: List[str],
                            ablation_enabled: bool = True,
                            fallback_operator: str = "FedAvg",
                            trusted: bool = True) -> Dict[str, any]:
    """
    Tool 4: Dynamically selects aggregation algorithm based on active threat environment.
    Addresses Gap 2: Adaptive Operator Selection.
    """
    if not ablation_enabled:
        return {
            "selected_strategy": fallback_operator,
            "params": {"beta": 0.15 if fallback_operator == "TrimmedMean" else 0.0},
            "reason": f"Ablation mode active: using fixed default operator {fallback_operator}"
        }

    if not trusted:
        selected = "CoordinateMedian" if "CoordinateMedian" in supported_aggregators else "TrimmedMean"
        return {
            "selected_strategy": selected,
            "params": {"beta": 0.20},
            "reason": "Trust not yet established: safety-first robust aggregation before relaxing"
        }

    if threat_level == "HIGH":
        selected = "CoordinateMedian" if "CoordinateMedian" in supported_aggregators else "TrimmedMean"
        params = {"beta": 0.20}
        reason = "Severe Byzantine drift detected: dispatching Coordinate-wise Median for maximum resilience"
    elif threat_level == "MODERATE":
        selected = "TrimmedMean" if "TrimmedMean" in supported_aggregators else "FedAvg"
        params = {"beta": 0.15}
        reason = "Moderate outlier deviation: dispatching Trimmed-Mean (beta=0.15) to filter residual noise"
    else:
        selected = "FedAvg"
        params = {"beta": 0.0}
        reason = "Low or zero threat detected: dispatching standard FedAvg for optimal non-IID diversity preservation"
        
    return {
        "selected_strategy": selected,
        "params": params,
        "reason": reason
    }
