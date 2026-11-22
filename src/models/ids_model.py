"""
Neural Network Architecture & Cost-Sensitive Loss for IoT Intrusion Detection
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple

class IoT_IDS_Net(nn.Module):
    def __init__(self, in_features: int = 34, num_classes: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(0.2)
        
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.dropout2 = nn.Dropout(0.2)
        
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle single-sample batchnorm edge case
        if x.shape[0] == 1 and self.training:
            self.eval()
            out = self.forward(x)
            self.train()
            return out
            
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        return self.classifier(x)

    def get_flattened_parameters(self) -> torch.Tensor:
        return torch.cat([p.detach().flatten() for p in self.parameters()])

    def set_flattened_parameters(self, flat_params: torch.Tensor):
        current_idx = 0
        for p in self.parameters():
            numel = p.numel()
            p.data.copy_(flat_params[current_idx:current_idx + numel].view_as(p.data))
            current_idx += numel

class CostSensitiveLoss(nn.Module):
    """
    Cost-Sensitive Cross Entropy Loss (Base Paper: Lin et al., IEEE IoT-J 2025)
    Penalizes misclassifications of rare intrusion classes dynamically.
    """
    def __init__(self, class_frequencies: torch.Tensor, smoothing: float = 0.1):
        super().__init__()
        total_samples = class_frequencies.sum()
        # Inverse class frequency weighting
        weights = total_samples / (len(class_frequencies) * (class_frequencies + smoothing * total_samples))
        self.weights = weights / weights.sum()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight_device = self.weights.to(logits.device)
        return F.cross_entropy(logits, targets, weight=weight_device)

def evaluate_model(model: nn.Module, data_loader, device: str = "cpu") -> Dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=1)
            
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
            
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(batch_y.cpu().numpy().tolist())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    accuracy = correct / max(total, 1)
    
    # Per-class metrics
    num_classes = 8
    precisions = []
    recalls = []
    f1s = []
    
    for c in range(num_classes):
        tp = np.sum((all_preds == c) & (all_targets == c))
        fp = np.sum((all_preds == c) & (all_targets != c))
        fn = np.sum((all_preds != c) & (all_targets == c))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        
    macro_f1 = float(np.mean(f1s))
    
    # Backdoor Attack Success Rate (ASR) on Mirai (Class 4 flipped to Benign Class 0)
    mirai_indices = np.where(all_targets == 4)[0]
    if len(mirai_indices) > 0:
        # ASR: Fraction of true Mirai flows that the model misclassifies as Benign (Class 0)
        mirai_as_benign = np.sum(all_preds[mirai_indices] == 0)
        attack_success_rate = float(mirai_as_benign / len(mirai_indices))
    else:
        attack_success_rate = 0.0
        
    return {
        "accuracy": float(accuracy),
        "macro_f1": macro_f1,
        "attack_success_rate": attack_success_rate,
        "mirai_f1": float(f1s[4]),
        "benign_f1": float(f1s[0])
    }
