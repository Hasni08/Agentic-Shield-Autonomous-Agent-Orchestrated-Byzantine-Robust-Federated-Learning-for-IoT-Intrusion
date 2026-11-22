"""
Edge IoT Client Simulation
Handles honest local client backpropagation and Byzantine adversary poisoning.
"""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Tuple
from src.models.ids_model import IoT_IDS_Net, CostSensitiveLoss

class IoTClient:
    def __init__(self, client_id: int, data_loader, is_malicious: bool = False,
                 source_class: int = 4, target_class: int = 0,
                 gradient_scaling: float = 2.5, noise_variance: float = 0.02,
                 lr: float = 0.005, local_epochs: int = 2, device: str = "cpu"):
        self.client_id = client_id
        self.data_loader = data_loader
        self.is_malicious = is_malicious
        self.source_class = source_class
        self.target_class = target_class
        self.gradient_scaling = gradient_scaling
        self.noise_variance = noise_variance
        self.lr = lr
        self.local_epochs = local_epochs
        self.device = device
        
        # Calculate local class distribution for cost-sensitive learning
        self.class_counts = self._compute_class_counts()

    def _compute_class_counts(self) -> torch.Tensor:
        counts = torch.zeros(8)
        for _, y in self.data_loader:
            for c in range(8):
                counts[c] += (y == c).sum()
        return counts

    def train(self, global_model: IoT_IDS_Net, use_cost_sensitive: bool = True) -> Tuple[torch.Tensor, float]:
        local_model = copy.deepcopy(global_model).to(self.device)
        local_model.train()
        
        if use_cost_sensitive:
            criterion = CostSensitiveLoss(self.class_counts)
        else:
            criterion = nn.CrossEntropyLoss()
            
        optimizer = optim.Adam(local_model.parameters(), lr=self.lr, weight_decay=1e-4)
        
        initial_flat = global_model.get_flattened_parameters().clone()
        epoch_losses = []
        
        for epoch in range(self.local_epochs):
            running_loss = 0.0
            steps = 0
            for batch_x, batch_y in self.data_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                
                # Byzantine Threat Model: Targeted Label Flipping
                if self.is_malicious:
                    # Stealthily map Mirai (Class 4) to Benign (Class 0)
                    batch_y = torch.where(batch_y == self.source_class,
                                          torch.tensor(self.target_class, device=self.device),
                                          batch_y)
                                          
                optimizer.zero_grad()
                logits = local_model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item()
                steps += 1
                
            epoch_losses.append(running_loss / max(steps, 1))
            
        final_flat = local_model.get_flattened_parameters()
        delta_w = final_flat - initial_flat
        
        # Adversary Perturbation Scaling
        if self.is_malicious:
            noise = torch.randn_like(delta_w) * self.noise_variance
            delta_w = (delta_w * self.gradient_scaling) + noise
            
        avg_loss = float(epoch_losses[-1]) if epoch_losses else 0.0
        return delta_w, avg_loss
