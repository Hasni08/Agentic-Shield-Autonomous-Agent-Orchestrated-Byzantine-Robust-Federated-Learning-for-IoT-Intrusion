"""
Unit Tests for Deterministic Components of Agentic-Shield
Tests telemetry extraction, diagnostic tools, reputation dynamics, and robust aggregators.
"""

import sys
import os
import unittest
import torch
import numpy as np

# Add base directory to path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

from src.config import default_config
from src.models.ids_model import IoT_IDS_Net, CostSensitiveLoss
from src.agent.tools import (
    tool_audit_cosine_similarity,
    tool_update_client_reputation,
    tool_quarantine_client,
    tool_select_aggregation
)
from src.federated.server import FederatedServer

class TestAgenticShieldComponents(unittest.TestCase):

    def test_model_flattening_and_loading(self):
        """Verifies that model parameter serialization and restoration are mathematically lossless."""
        model = IoT_IDS_Net(in_features=34, num_classes=8)
        flat = model.get_flattened_parameters()
        self.assertGreater(flat.numel(), 0)
        
        # Perturb and restore
        perturbed = flat + 0.5
        model.set_flattened_parameters(perturbed)
        new_flat = model.get_flattened_parameters()
        self.assertTrue(torch.allclose(perturbed, new_flat, atol=1e-6))

    def test_cost_sensitive_loss_weighting(self):
        """Verifies that rare attack classes receive proportionally higher penalty weights."""
        counts = torch.tensor([1000.0, 500.0, 300.0, 200.0, 50.0, 100.0, 80.0, 60.0])
        criterion = CostSensitiveLoss(counts)
        # Class 4 (Mirai, 50 samples) should have higher weight than Class 0 (Benign, 1000 samples)
        self.assertGreater(criterion.weights[4].item(), criterion.weights[0].item())

    def test_tool_audit_cosine_similarity(self):
        """Verifies that directional outliers pointing opposite peer consensus are flagged."""
        similarities = {
            0: -0.45, # Malicious
            1: -0.38, # Malicious
            2: -0.42, # Malicious
            3: 0.88,  # Honest
            4: 0.92,  # Honest
            5: 0.85   # Honest
        }
        res = tool_audit_cosine_similarity(similarities, threshold=0.20)
        suspicious_ids = [s["client_id"] for s in res["suspicious_clients"]]
        self.assertEqual(sorted(suspicious_ids), [0, 1, 2])
        self.assertEqual(sorted(res["aligned_clients"]), [3, 4, 5])

    def test_tool_update_reputation_dynamics(self):
        """Verifies that suspicious clients decay in reputation while honest clients gain trust."""
        initial_reputations = {0: 1.0, 1: 1.0, 2: 1.0}
        suspicious = [0]
        loss_shifts = {0: 0.5, 1: -0.05, 2: -0.02}
        
        updated = tool_update_client_reputation(initial_reputations, suspicious, loss_shifts)
        # Client 0 should be penalized below initial 1.0
        self.assertLess(updated[0], 1.0)
        # Client 1 and 2 should remain at max 1.0 or increase
        self.assertEqual(updated[1], 1.0)

    def test_tool_quarantine_thresholding(self):
        """Verifies that clients below the safety threshold are partitioned into quarantine."""
        reps = {0: 0.20, 1: 0.35, 2: 0.85, 3: 0.95}
        active, quarantined = tool_quarantine_client(reps, threshold=0.45)
        self.assertEqual(sorted(quarantined), [0, 1])
        self.assertEqual(sorted(active), [2, 3])

    def test_tool_select_aggregation_strategy(self):
        """Verifies context-aware strategy switching based on empirical threat levels."""
        ops = ["FedAvg", "TrimmedMean", "CoordinateMedian"]
        
        # High threat -> CoordinateMedian
        d_high = tool_select_aggregation("HIGH", ops)
        self.assertEqual(d_high["selected_strategy"], "CoordinateMedian")
        
        # Moderate threat -> TrimmedMean
        d_mod = tool_select_aggregation("MODERATE", ops)
        self.assertEqual(d_mod["selected_strategy"], "TrimmedMean")
        
        # Low threat -> FedAvg
        d_low = tool_select_aggregation("LOW", ops)
        self.assertEqual(d_low["selected_strategy"], "FedAvg")

if __name__ == "__main__":
    unittest.main()
