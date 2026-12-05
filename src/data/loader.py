"""
Dataset factory for Agentic-Shield.

Resolution order for ``dataset="auto"``:
  1. real CIC-IoT2023 CSVs found under ``data/``  ->  RealCICIOT2023
  2. otherwise                                   ->  synthetic CIC-IoT2023-style generator

The resolved benchmark is cached per (seed, alpha, sample count, data dir, mode)
so the evaluator does not rebuild/reload data once per federated run.
"""

from __future__ import annotations

import os
from typing import Optional

from src.config import DatasetConfig
from src.data.dataset import CICIOT2023Benchmark
from src.data.real_dataset import RealCICIOT2023, find_real_csvs

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DATA_DIR = os.path.join(PROJECT_ROOT, "data")

_CACHE = {}


def resolve_mode(mode: Optional[str], data_dir: str):
    mode = (mode or os.environ.get("AGENTIC_SHIELD_DATASET", "auto")).strip().lower()
    if mode not in {"auto", "real", "synthetic"}:
        raise ValueError(
            f"Unknown dataset mode {mode!r}; choose auto, real or synthetic."
        )

    files = [] if mode == "synthetic" else find_real_csvs(data_dir)
    if mode == "real" and not files:
        raise FileNotFoundError(
            f"dataset='real' requested but no CIC-IoT2023 CSVs were found under "
            f"{data_dir!r}. Download them from "
            "https://www.unb.ca/cic/datasets/iotdataset-2023.html and place the "
            "CSV files under data/ (or set CICIOT_DATA_DIR)."
        )
    return ("real" if files else "synthetic"), files


def build_benchmark(
    config: DatasetConfig,
    dataset: Optional[str] = "auto",
    data_dir: Optional[str] = None,
    verbose: bool = True,
):
    data_dir = os.path.abspath(
        data_dir or os.environ.get("CICIOT_DATA_DIR") or DEFAULT_DATA_DIR
    )
    kind, files = resolve_mode(dataset, data_dir)
    key = (
        kind,
        int(config.seed),
        float(config.non_iid_alpha),
        int(config.total_samples),
        int(config.num_features),
        int(config.num_classes),
        data_dir,
    )
    if key in _CACHE:
        return _CACHE[key]

    if kind == "real":
        bench = RealCICIOT2023(config, data_dir, verbose=verbose)
    else:
        bench = CICIOT2023Benchmark(config)
        if verbose:
            print(
                "[dataset] WARNING: no real CIC-IoT2023 CSVs found under "
                f"{data_dir}; using the SYNTHETIC CIC-IoT2023-style generator.\n"
                "[dataset]          Results are not real-dataset results. Put the "
                "UNB CSVs under data/ (see README 'Dataset setup') to switch automatically."
            )

    _CACHE[key] = bench
    return bench


def dataset_provenance(
    config: DatasetConfig,
    dataset: Optional[str] = "auto",
    data_dir: Optional[str] = None,
) -> dict:
    data_dir = os.path.abspath(
        data_dir or os.environ.get("CICIOT_DATA_DIR") or DEFAULT_DATA_DIR
    )
    kind, files = resolve_mode(dataset, data_dir)
    return {
        "requested_mode": (dataset or os.environ.get("AGENTIC_SHIELD_DATASET", "auto")),
        "data_dir": data_dir,
        "real_csv_files_found": files,
        "resolved_kind": kind,
        "is_real_cic_iot2023": kind == "real",
    }
