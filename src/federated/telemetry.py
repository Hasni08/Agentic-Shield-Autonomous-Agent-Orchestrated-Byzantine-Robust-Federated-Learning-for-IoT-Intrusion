"""
Server Telemetry Extraction Layer (Privacy-Preserving)
Computes geometric alignment, gradient norms, and validation loss shifts
without inspecting raw client data.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple
from src.models.ids_model import IoT_IDS_Net

class ServerTelemetryAuditor:
    def __init__(self, validation_loader, device: str = "cpu"):
        self.validation_loader = validation_loader
        self.device = device
        self.criterion = nn.CrossEntropyLoss()

    def audit_updates(self, global_model: IoT_IDS_Net,
                      client_updates: Dict[int, torch.Tensor],
                      client_reported_losses: Dict[int, float]) -> Dict[str, any]:
        client_ids = sorted(list(client_updates.keys()))
        n_clients = len(client_ids)

        # 1. Stack flattened updates
        stacked_updates = torch.stack([client_updates[cid] for cid in client_ids])

        # 2. Pairwise Cosine Similarity Matrix S_ij
        normed_updates = F.normalize(stacked_updates, p=2, dim=1)
        cosine_matrix = torch.mm(normed_updates, normed_updates.t()).cpu().numpy()

        # 3. L2-Norm Vector ||Delta W_i||
        l2_norms = torch.norm(stacked_updates, p=2, dim=1).cpu().numpy()

        # 4. Probe-based validation loss shift Delta L_i
        # Evaluate global model validation loss
        global_val_loss = self._evaluate_loss(global_model)
        val_loss_shifts = {}

        for cid in client_ids:
            # Temporary test model with this client's update
            temp_model = copy.deepcopy(global_model)
            current_flat = temp_model.get_flattened_parameters()
            temp_model.set_flattened_parameters(current_flat + client_updates[cid])
            client_val_loss = self._evaluate_loss(temp_model)
            val_loss_shifts[cid] = float(client_val_loss - global_val_loss)

        # Average cosine similarity with peers
        mean_peer_similarities = {}
        for i, cid in enumerate(client_ids):
            # Exclude self-similarity (diagonal)
            peer_sims = [cosine_matrix[i, j] for j in range(n_clients) if i != j]
            mean_peer_similarities[cid] = float(np.mean(peer_sims)) if peer_sims else 1.0

        # Robust consensus direction: coordinate-wise median update.
        # Cosine to the median is not dragged by a scaled poisoning minority,
        # unlike the mean of pairwise similarities above.
        median_update = stacked_updates.median(dim=0).values
        median_unit = median_update / (torch.norm(median_update, p=2) + 1e-12)
        consensus_cosines = {}
        for i, cid in enumerate(client_ids):
            update_unit = stacked_updates[i] / (torch.norm(stacked_updates[i], p=2) + 1e-12)
            consensus_cosines[cid] = float(torch.dot(update_unit, median_unit).item())

        # Update magnitude relative to the median client. A scaled-gradient
        # poisoning attack inflates ||Delta W_i|| well above its peers.
        median_norm = float(np.median(l2_norms)) + 1e-12
        norm_ratios = {
            cid: float(l2_norms[i] / median_norm) for i, cid in enumerate(client_ids)
        }

        return {
            "client_ids": client_ids,
            "cosine_matrix": cosine_matrix,
            "mean_peer_similarities": mean_peer_similarities,
            "consensus_cosines": consensus_cosines,
            "l2_norms": {cid: float(l2_norms[i]) for i, cid in enumerate(client_ids)},
            "norm_ratios": norm_ratios,
            "reported_losses": client_reported_losses,
            "val_loss_shifts": val_loss_shifts,
            "global_val_loss": float(global_val_loss)
        }

    def _evaluate_loss(self, model: IoT_IDS_Net) -> float:
        model.eval()
        total_loss = 0.0
        steps = 0
        with torch.no_grad():
            for bx, by in self.validation_loader:
                bx, by = bx.to(self.device), by.to(self.device)
                logits = model(bx)
                loss = self.criterion(logits, by)
                total_loss += loss.item()
                steps += 1
        return total_loss / max(steps, 1)
