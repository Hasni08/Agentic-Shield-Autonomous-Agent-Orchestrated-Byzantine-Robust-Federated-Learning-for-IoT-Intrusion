"""
Federated Learning Server & Multi-Operator Aggregation Engine
Implements FedAvg, Base Paper (FIDS-CL), Trimmed-Mean, Coordinate-wise Median,
and closed-loop integration with the Autonomous Supervisory Agent.
"""

import os
import copy
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple
from src.models.ids_model import IoT_IDS_Net, evaluate_model
from src.federated.client import IoTClient
from src.federated.telemetry import ServerTelemetryAuditor
from src.agent.supervisory_agent import AutonomousSupervisoryAgent
from src.config import ProjectConfig

class FederatedServer:
    def __init__(self, config: ProjectConfig, test_loader, validation_loader):
        self.config = config
        self.test_loader = test_loader
        self.validation_loader = validation_loader
        self.device = config.federated.device
        
        # Initialize Global Model
        self.global_model = IoT_IDS_Net(
            in_features=config.dataset.num_features,
            num_classes=config.dataset.num_classes
        ).to(self.device)
        
        # Telemetry Auditor
        self.telemetry_auditor = ServerTelemetryAuditor(validation_loader, device=self.device)
        
        # Supervisory Agent (if enabled)
        log_file = os.path.join(config.base_dir, "logs", "agent_trajectories.jsonl")
        self.agent = AutonomousSupervisoryAgent(
            config=config.agent,
            ablation=config.ablation,
            num_clients=config.federated.num_clients,
            log_path=log_file
        ) if config.ablation.gap3_agent_supervisor_enabled else None

        self.round_history: List[Dict[str, any]] = []

    def aggregate_updates(self, client_updates: Dict[int, torch.Tensor],
                          client_weights: Optional[Dict[int, float]] = None,
                          strategy: str = "FedAvg",
                          params: Optional[Dict[str, any]] = None) -> torch.Tensor:
        """
        Executes dynamic or baseline aggregation across vetted client updates.
        """
        cids = sorted(list(client_updates.keys()))
        if len(cids) == 0:
            return torch.zeros_like(next(iter(client_updates.values())))
            
        stacked = torch.stack([client_updates[cid] for cid in cids]) # (N_vetted, num_params)
        
        if strategy == "CoordinateMedian":
            # Coordinate-wise Median
            aggregated = torch.median(stacked, dim=0).values
            
        elif strategy == "TrimmedMean":
            # Coordinate-wise Trimmed Mean
            beta = params.get("beta", 0.15) if params else 0.15
            k = int(stacked.shape[0] * beta)
            if k > 0 and stacked.shape[0] > 2 * k:
                sorted_stacked, _ = torch.sort(stacked, dim=0)
                trimmed = sorted_stacked[k:-k, :]
                aggregated = torch.mean(trimmed, dim=0)
            else:
                aggregated = torch.mean(stacked, dim=0)
                
        elif strategy == "FIDS_CL_Dynamic":
            # Base Paper (Lin et al. 2025): Passive loss-based dynamic weighting
            losses = params.get("reported_losses", {}) if params else {}
            # Base paper awards higher weights to clients with lower reported losses
            raw_weights = [1.0 / (losses.get(cid, 1.0) + 1e-4) for cid in cids]
            norm_weights = np.array(raw_weights) / sum(raw_weights)
            aggregated = sum(w * client_updates[cid] for w, cid in zip(norm_weights, cids))
            
        else: # Standard FedAvg
            if client_weights:
                weights = [client_weights.get(cid, 1.0) for cid in cids]
                norm_weights = np.array(weights) / sum(weights)
                aggregated = sum(w * client_updates[cid] for w, cid in zip(norm_weights, cids))
            else:
                aggregated = torch.mean(stacked, dim=0)
                
        return aggregated

    def run_round(self, round_num: int, clients: Dict[int, IoTClient],
                  enforce_mode: Optional[str] = None) -> Dict[str, any]:
        """
        Runs one synchronous federated learning round.
        enforce_mode can be: 'baseline_fedavg', 'base_paper_fids_cl', 'agentic'
        """
        # 1. Distribute current global weights to edge clients & train
        client_updates = {}
        client_losses = {}
        
        for cid, client in clients.items():
            use_cs = (enforce_mode == "base_paper_fids_cl" or enforce_mode == "agentic")
            delta_w, avg_loss = client.train(self.global_model, use_cost_sensitive=use_cs)
            client_updates[cid] = delta_w
            client_losses[cid] = avg_loss
            
        # 2. Extract Server Telemetry
        telemetry = self.telemetry_auditor.audit_updates(
            global_model=self.global_model,
            client_updates=client_updates,
            client_reported_losses=client_losses
        )
        
        # 3. Decision & Aggregation Selection
        if enforce_mode == "baseline_fedavg":
            # Baseline E1: Unconditional FedAvg (No agent, no filtering)
            vetted_cids = list(client_updates.keys())
            quarantined_cids = []
            selected_aggregator = "FedAvg"
            agg_params = {}
            decision_latency = 0.0
            threat_level = "UNAUDITED"
            
        elif enforce_mode == "base_paper_fids_cl":
            # Baseline E2: Lin et al. FIDS-CL (Dynamic loss weighting, no Byzantine defense)
            vetted_cids = list(client_updates.keys())
            quarantined_cids = []
            selected_aggregator = "FIDS_CL_Dynamic"
            agg_params = {"reported_losses": client_losses}
            decision_latency = 0.0
            threat_level = "UNAUDITED"
            
        elif self.agent is not None:
            # Full Agentic Loop (E3/E4/E5)
            decision = self.agent.orchestrate_round(round_num, telemetry)
            vetted_cids = decision["vetted_client_ids"]
            quarantined_cids = decision["quarantined_client_ids"]
            selected_aggregator = decision["aggregation_strategy"]
            agg_params = decision["aggregation_params"]
            decision_latency = decision["decision_latency_sec"]
            threat_level = decision["threat_assessment"]
            
        else:
            # Fallback if agent is ablated
            vetted_cids = list(client_updates.keys())
            quarantined_cids = []
            selected_aggregator = self.config.ablation.default_aggregation_fallback
            agg_params = {"beta": self.config.agent.trimmed_mean_beta}
            decision_latency = 0.0
            threat_level = "ABLATED"

        # 4. Filter updates and aggregate
        vetted_updates = {cid: client_updates[cid] for cid in vetted_cids}
        global_delta = self.aggregate_updates(
            client_updates=vetted_updates,
            strategy=selected_aggregator,
            params=agg_params
        )
        
        # 5. Apply aggregated update to Global Model
        current_flat = self.global_model.get_flattened_parameters()
        self.global_model.set_flattened_parameters(current_flat + global_delta)
        
        # 6. Global Holdout Evaluation
        eval_metrics = evaluate_model(self.global_model, self.test_loader, device=self.device)
        
        round_summary = {
            "round": round_num,
            "threat_level": threat_level,
            "vetted_clients": vetted_cids,
            "quarantined_clients": quarantined_cids,
            "selected_aggregator": selected_aggregator,
            "decision_latency_sec": decision_latency,
            **eval_metrics
        }
        self.round_history.append(round_summary)
        return round_summary
