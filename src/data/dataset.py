"""
Dataset Loader & Synthetic CIC-IoT2023 Benchmark Generator
Generates realistic 34-feature network traffic flows with 8 attack classes,
partitioned across distributed IoT edge clients using Dirichlet non-IID distributions.
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from typing import Dict, List, Tuple
from src.config import DatasetConfig

class CICIOT2023Benchmark:
    FEATURE_NAMES = [
        "flow_duration", "Header_Length", "Protocol_Type", "Duration", "Rate",
        "Srate", "Drate", "fin_flag_number", "syn_flag_number", "rst_flag_number",
        "psh_flag_number", "ack_flag_number", "ece_flag_number", "cwr_flag_number",
        "ack_count", "syn_count", "fin_count", "urg_count", "rst_count",
        "HTTP", "HTTPS", "DNS", "Telnet", "SMTP", "SSH", "IRC", "TCP", "UDP",
        "DHCP", "ARP", "ICMP", "IPv", "LLC", "Tot_sum"
    ]

    dataset_kind = "synthetic_ciciot2023_style"

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.num_features = config.num_features
        self.num_classes = config.num_classes
        self.rng = np.random.RandomState(config.seed)
        self.dataset_info = {
            "note": (
                "Synthetic CIC-IoT2023-style generator: 34 named flow features, "
                "8 classes and a Dirichlet non-IID partition, but NOT the real "
                "UNB CIC-IoT2023 recordings."
            )
        }
        
        # Class archetypes for 34 features
        self.class_profiles = self._initialize_profiles()
        self.X, self.y = self._generate_dataset()
        self.X_train, self.y_train, self.X_val, self.y_val, self.X_test, self.y_test = self._split_data()
        self.client_partitions = self._create_dirichlet_non_iid_splits()

    def _initialize_profiles(self) -> np.ndarray:
        # Define distinctive statistical flow signatures for 8 classes
        profiles = np.zeros((self.num_classes, self.num_features))
        
        # 0: Benign (Balanced flags, HTTP/HTTPS high, moderate rate)
        profiles[0] = [1.2, 32.0, 6.0, 0.5, 45.0, 22.0, 23.0, 0.1, 0.1, 0.0, 0.2, 0.8, 0.0, 0.0, 15.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1400.0]
        # 1: DDoS-ICMP_Flood (High ICMP, high rate, low duration, no TCP flags)
        profiles[1] = [0.01, 20.0, 1.0, 0.01, 850.0, 850.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 64.0]
        # 2: DDoS-UDP_Flood (High UDP, high packet rate, varied duration)
        profiles[2] = [0.05, 28.0, 17.0, 0.04, 720.0, 720.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 512.0]
        # 3: DoS-SYN_Flood (Extreme SYN flag, zero ACK, high TCP rate)
        profiles[3] = [0.02, 32.0, 6.0, 0.02, 600.0, 600.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 120.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 40.0]
        # 4: Mirai-greeth_flood (Targeted Botnet class: high rate, distinctive GRE/Telnet/SSH probing, repetitive payload)
        profiles[4] = [0.08, 44.0, 47.0, 0.06, 520.0, 510.0, 10.0, 0.0, 0.8, 0.2, 0.5, 0.2, 0.0, 0.0, 5.0, 40.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 256.0]
        # 5: Recon-PortScan (High destination rate variance, SYN/RST scanning, short flow)
        profiles[5] = [0.03, 32.0, 6.0, 0.02, 120.0, 120.0, 0.0, 0.0, 0.9, 0.8, 0.0, 0.1, 0.0, 0.0, 1.0, 25.0, 0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 44.0]
        # 6: Vulnerability-Scan (HTTP/HTTPS scanning, moderate rate, high payload variance)
        profiles[6] = [0.4, 36.0, 6.0, 0.35, 80.0, 45.0, 35.0, 0.2, 0.4, 0.1, 0.6, 0.7, 0.0, 0.0, 18.0, 4.0, 2.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 850.0]
        # 7: BruteForce-Web (High HTTP post frequencies, repeated RST/ACK)
        profiles[7] = [0.6, 32.0, 6.0, 0.55, 95.0, 55.0, 40.0, 0.1, 0.3, 0.4, 0.8, 0.9, 0.0, 0.0, 30.0, 5.0, 2.0, 0.0, 8.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 920.0]
        
        return profiles

    def _generate_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        # Generate realistic traffic distributions with class imbalance
        class_weights = np.array([0.35, 0.12, 0.12, 0.10, 0.08, 0.09, 0.07, 0.07])
        class_counts = (class_weights * self.config.total_samples).astype(int)
        
        X_list, y_list = [], []
        for c in range(self.num_classes):
            n_c = class_counts[c]
            base_profile = self.class_profiles[c]
            
            # Generate feature distributions with noise & non-linear jitter
            noise = self.rng.normal(loc=0.0, scale=0.15 * (np.abs(base_profile) + 0.1), size=(n_c, self.num_features))
            features = np.clip(base_profile + noise, a_min=0.0, a_max=None)
            
            # Binary flag rounding
            binary_cols = [7, 8, 9, 10, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
            features[:, binary_cols] = (features[:, binary_cols] > 0.5).astype(float)
            
            X_list.append(features)
            y_list.append(np.full(n_c, c, dtype=np.int64))
            
        X = np.vstack(X_list)
        y = np.concatenate(y_list)
        
        # Standard Normalization (mean=0, std=1)
        mean = np.mean(X, axis=0, keepdims=True)
        std = np.std(X, axis=0, keepdims=True) + 1e-6
        X_norm = (X - mean) / std
        
        # Shuffle
        perm = self.rng.permutation(len(y))
        return X_norm[perm].astype(np.float32), y[perm]

    def _split_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_total = len(self.y)
        n_test = int(n_total * self.config.test_split)
        n_val = int(n_total * self.config.validation_split)
        n_train = n_total - n_test - n_val
        
        X_train, y_train = self.X[:n_train], self.y[:n_train]
        X_val, y_val = self.X[n_train:n_train + n_val], self.y[n_train:n_train + n_val]
        X_test, y_test = self.X[n_train + n_val:], self.y[n_train + n_val:]
        return X_train, y_train, X_val, y_val, X_test, y_test

    def _create_dirichlet_non_iid_splits(self, num_clients: int = 10) -> Dict[int, np.ndarray]:
        # Non-IID partitioning via Dirichlet distribution Dir(alpha)
        alpha = self.config.non_iid_alpha
        client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}
        
        for c in range(self.num_classes):
            c_indices = np.where(self.y_train == c)[0]
            self.rng.shuffle(c_indices)
            
            # Sample proportions from Dirichlet distribution
            proportions = self.rng.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()
            split_points = (np.cumsum(proportions) * len(c_indices)).astype(int)[:-1]
            client_splits = np.split(c_indices, split_points)
            
            for client_id in range(num_clients):
                client_indices[client_id].extend(client_splits[client_id].tolist())
                
        # Shuffle each client's indices
        return {cid: self.rng.permutation(np.array(idxs)) for cid, idxs in client_indices.items()}

    def get_client_loader(self, client_id: int, batch_size: int = 64) -> DataLoader:
        indices = self.client_partitions[client_id]
        X_c = torch.tensor(self.X_train[indices], dtype=torch.float32)
        y_c = torch.tensor(self.y_train[indices], dtype=torch.long)
        return DataLoader(TensorDataset(X_c, y_c), batch_size=batch_size, shuffle=True)

    def get_validation_loader(self, batch_size: int = 128) -> DataLoader:
        X_v = torch.tensor(self.X_val, dtype=torch.float32)
        y_v = torch.tensor(self.y_val, dtype=torch.long)
        return DataLoader(TensorDataset(X_v, y_v), batch_size=batch_size, shuffle=False)

    def get_test_loader(self, batch_size: int = 256) -> DataLoader:
        X_t = torch.tensor(self.X_test, dtype=torch.float32)
        y_t = torch.tensor(self.y_test, dtype=torch.long)
        return DataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=False)
