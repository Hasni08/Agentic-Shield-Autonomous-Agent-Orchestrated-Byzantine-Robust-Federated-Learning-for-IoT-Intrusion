"""
Real CIC-IoT2023 loader (UNB Canadian Institute for Cybersecurity, 2023).

Expected layout
---------------
Place the CIC-IoT2023 CSV files anywhere under ``data/`` (recursive). Both the
per-attack distribution (``Mirai-greeth_flood.csv``, ``Benign_Final.csv`` ...)
and one combined CSV with a ``label`` column are supported.

What this loader does
---------------------
1. Normalizes column names and selects the 34 flow features used by the
   proposal (the first 34 columns of the CIC-IoT2023 flow export).
2. Maps the 33 attack labels onto the project's 8-class suite:
   Benign, DDoS-ICMP_Flood, DDoS-UDP_Flood, DoS-SYN_Flood,
   Mirai-greeth_flood, Recon-PortScan, Vulnerability-Scan, BruteForce-Web.
   Labels outside this suite are dropped and reported.
3. Stratified-samples ``config.total_samples`` flows with the same class
   weights as the synthetic benchmark.
4. Reuses the exact split and Dirichlet non-IID partitioning code of
   :class:`src.data.dataset.CICIOT2023Benchmark`.

The raw sampled pool is cached per (data directory, sample count) so the
evaluator does not rescan multi-GB CSVs once per experimental run. The
sampling seed is fixed (2023); the split/partition seed follows
``config.seed``, which keeps paired runs comparable while still varying the
partition across seeds.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DatasetConfig
from src.data.dataset import CICIOT2023Benchmark

CLASS_WEIGHTS = np.array([0.35, 0.12, 0.12, 0.10, 0.08, 0.09, 0.07, 0.07])
SAMPLING_SEED = 2023
_LABEL_KEYS = ("label", "category", "class", "attack", "attack_type")
_METADATA_KEYS = {"label", "category", "subcategory", "class", "attack", "attacktype"}

_RAW_CACHE: Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray, dict]] = {}


def _norm(name: object) -> str:
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


def map_label(raw: object) -> Optional[int]:
    """Map a CIC-IoT2023 label to the 8-class suite, or None if out of scope."""
    if raw is None:
        return None
    if isinstance(raw, (int, np.integer)):
        value = int(raw)
        return value if 0 <= value <= 7 else None
    if isinstance(raw, (float, np.floating)):
        if np.isnan(raw) or not float(raw).is_integer():
            return None
        value = int(raw)
        return value if 0 <= value <= 7 else None

    s = _norm(raw)
    if not s:
        return None
    if s.isdigit() and 0 <= int(s) <= 7:
        return int(s)
    if "benign" in s:
        return 0
    if "icmp" in s and "ddos" in s:
        return 1
    if "udp" in s and "ddos" in s:
        return 2
    if "syn" in s and ("dos" in s or "ddos" in s):
        return 3
    if "mirai" in s:
        return 4
    if "recon" in s:
        return 5
    if "vulnerability" in s:
        return 6
    if "bruteforce" in s:
        return 7
    return None


def _vector_map_labels(series: pd.Series) -> pd.Series:
    """Fast vectorized equivalent of :func:`map_label` for a label column."""
    if pd.api.types.is_numeric_dtype(series):
        out = pd.to_numeric(series, errors="coerce").astype("Int64")
        return out.where(out.between(0, 7), -1).fillna(-1).astype(np.int64)

    norm = series.astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    lab = pd.Series(-1, index=series.index, dtype=np.int64)
    lab[norm.str.contains("benign")] = 0
    mask = lab.eq(-1) & norm.str.contains("icmp") & norm.str.contains("ddos")
    lab[mask] = 1
    mask = lab.eq(-1) & norm.str.contains("udp") & norm.str.contains("ddos")
    lab[mask] = 2
    mask = lab.eq(-1) & norm.str.contains("syn") & (
        norm.str.contains("dos") | norm.str.contains("ddos")
    )
    lab[mask] = 3
    mask = lab.eq(-1) & norm.str.contains("mirai")
    lab[mask] = 4
    mask = lab.eq(-1) & norm.str.contains("recon")
    lab[mask] = 5
    mask = lab.eq(-1) & norm.str.contains("vulnerability")
    lab[mask] = 6
    mask = lab.eq(-1) & norm.str.contains("bruteforce")
    lab[mask] = 7

    # Labels stored as numeric strings ("0".."7").
    remaining = lab.eq(-1)
    if remaining.any():
        numeric = pd.to_numeric(series.where(remaining), errors="coerce")
        in_range = numeric.between(0, 7)
        lab[remaining & in_range] = numeric[remaining & in_range].astype(np.int64)
    return lab


def _header(path: str):
    try:
        return pd.read_csv(path, nrows=0)
    except Exception:
        return None


def looks_like_ciciot(path: str) -> bool:
    """Cheap sanity check so unrelated CSVs in data/ are never ingested."""
    header = _header(path)
    if header is None:
        return False
    cols = {_norm(c) for c in header.columns}
    has_label = any(key in cols for key in _LABEL_KEYS)
    has_features = "flowduration" in cols and "headerlength" in cols
    return bool(has_label and has_features)


def find_real_csvs(data_dir: str) -> list:
    if not data_dir or not os.path.isdir(data_dir):
        return []
    csvs = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    return [path for path in csvs if looks_like_ciciot(path)]


def _ordered_files(files: list) -> list:
    """Process rare-class files before the (usually huge) benign file."""
    def priority(path: str) -> int:
        cls = map_label(os.path.basename(path))
        if cls is None:
            return 0
        return 2 if cls == 0 else 1

    return sorted(files, key=lambda p: (priority(p), p))


def _load_raw_pool(data_dir: str, total_samples: int, verbose: bool = True):
    rng = np.random.RandomState(SAMPLING_SEED)
    files = _ordered_files(find_real_csvs(data_dir))
    if not files:
        raise FileNotFoundError(
            f"No CIC-IoT2023 CSV files found under {data_dir!r}. "
            "Download the dataset from https://www.unb.ca/cic/datasets/iotdataset-2023.html "
            "and place the CSV files under data/."
        )

    feature_names = CICIOT2023Benchmark.FEATURE_NAMES
    target = {
        c: max(1, int(round(float(weight) * total_samples)))
        for c, weight in enumerate(CLASS_WEIGHTS)
    }
    collected: Dict[int, list] = {c: [] for c in range(8)}
    counts = {c: 0 for c in range(8)}
    dropped_outside_suite = 0
    fallback_files = []

    if verbose:
        print(f"[dataset] CIC-IoT2023: scanning {len(files)} CSV file(s) under {data_dir}")

    for path in files:
        header = _header(path)
        if header is None:
            continue
        col_by_norm = {_norm(col): col for col in header.columns}
        feat_cols = [col_by_norm.get(_norm(name)) for name in feature_names]

        missing = [name for name, col in zip(feature_names, feat_cols) if col is None]
        if missing:
            candidates = [
                col for col in header.columns if _norm(col) not in _METADATA_KEYS
            ]
            if len(candidates) < len(feature_names):
                raise ValueError(
                    f"{path}: found only {len(candidates)} usable numeric columns, "
                    f"need {len(feature_names)}. Missing: {missing}"
                )
            feat_cols = candidates[: len(feature_names)]
            fallback_files.append(path)
            if verbose:
                print(
                    f"[dataset]   warning: {os.path.basename(path)} missing "
                    f"{len(missing)} named feature(s); using the first 34 numeric columns by position."
                )

        label_col = next(
            (col_by_norm[key] for key in _LABEL_KEYS if key in col_by_norm), None
        )
        file_class = map_label(os.path.basename(path))
        if label_col is None and file_class is None:
            if verbose:
                print(
                    f"[dataset]   skipping {os.path.basename(path)}: no label column "
                    "and the file name does not identify a class."
                )
            continue

        usecols = list(dict.fromkeys([c for c in feat_cols if c is not None] +
                                     ([label_col] if label_col is not None else [])))

        for chunk in pd.read_csv(
            path,
            usecols=usecols,
            chunksize=200_000,
            low_memory=False,
            on_bad_lines="skip",
        ):
            if chunk.empty:
                continue
            numeric = chunk[feat_cols].apply(pd.to_numeric, errors="coerce")
            numeric = numeric.replace([np.inf, -np.inf], np.nan)
            valid = numeric.notna().all(axis=1)
            if not valid.any():
                continue
            if not valid.all():
                chunk = chunk.loc[valid]
                numeric = numeric.loc[valid]

            if label_col is not None and file_class is None:
                labels = _vector_map_labels(chunk[label_col]).to_numpy()
            else:
                labels = np.full(len(chunk), -1 if file_class is None else file_class,
                                 dtype=np.int64)
                if label_col is not None:
                    # Verify that a single-class file really is single-class.
                    checked = _vector_map_labels(chunk[label_col]).to_numpy()
                    labels = np.where(checked >= 0, checked, labels)

            dropped_outside_suite += int((labels < 0).sum())
            X = numeric.to_numpy(dtype=np.float32, copy=False)

            for c in range(8):
                need = target[c] - counts[c]
                if need <= 0:
                    continue
                idx = np.flatnonzero(labels == c)
                if idx.size == 0:
                    continue
                take = min(need, int(idx.size))
                if take < idx.size:
                    idx = rng.choice(idx, size=take, replace=False)
                collected[c].append(X[idx].copy())
                counts[c] += take

            if all(counts[c] >= target[c] for c in range(8)):
                break

        if all(counts[c] >= target[c] for c in range(8)):
            break

    missing_classes = [c for c in range(8) if counts[c] == 0]
    if missing_classes:
        raise ValueError(
            "No samples found for class id(s) "
            f"{missing_classes}. The 8-class suite requires Benign, DDoS-ICMP, "
            "DDoS-UDP, DoS-SYN, Mirai, Recon, Vulnerability-Scan and BruteForce-Web. "
            "Add the corresponding CSV files under data/ or check the label mapping."
        )

    blocks, labels = [], []
    for c in range(8):
        if collected[c]:
            block = np.vstack(collected[c])
            blocks.append(block)
            labels.append(np.full(block.shape[0], c, dtype=np.int64))
    X = np.vstack(blocks).astype(np.float32)
    y = np.concatenate(labels)

    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X = np.clip((X - mean) / std, -20.0, 20.0).astype(np.float32)

    info = {
        "files_used": [os.path.relpath(p, data_dir) for p in files],
        "target_class_counts": target,
        "sampled_class_counts": counts,
        "dropped_rows_outside_suite": dropped_outside_suite,
        "feature_mapping_fallback_files": [
            os.path.relpath(p, data_dir) for p in fallback_files
        ],
        "sampling_seed": SAMPLING_SEED,
        "total_sampled": int(len(y)),
    }
    if verbose:
        print(
            "[dataset] CIC-IoT2023 sampled classes: "
            + ", ".join(f"{c}:{counts[c]}" for c in range(8))
        )
    return X, y, info


def load_raw_ciciot(data_dir: str, total_samples: int, verbose: bool = True):
    key = (os.path.abspath(data_dir), int(total_samples))
    if key not in _RAW_CACHE:
        _RAW_CACHE[key] = _load_raw_pool(data_dir, total_samples, verbose=verbose)
    return _RAW_CACHE[key]


class RealCICIOT2023(CICIOT2023Benchmark):
    """Drop-in replacement for the synthetic benchmark backed by real CSVs."""

    dataset_kind = "real_cic_iot2023"

    def __init__(self, config: DatasetConfig, data_dir: str, verbose: bool = True):
        self.config = config
        self.num_features = config.num_features
        self.num_classes = config.num_classes
        self.rng = np.random.RandomState(config.seed)
        self.class_profiles = None

        X, y, info = load_raw_ciciot(data_dir, config.total_samples, verbose=verbose)
        perm = self.rng.permutation(len(y))
        self.X = X[perm]
        self.y = y[perm]
        self.dataset_info = info

        self.X_train, self.y_train, self.X_val, self.y_val, self.X_test, self.y_test = (
            self._split_data()
        )
        self.client_partitions = self._create_dirichlet_non_iid_splits()
