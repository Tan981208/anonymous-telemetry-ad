# PS-GTF-AD Anonymous Code Package

This repository contains an anonymous research implementation of **Protocol-Semantic Graph-Enhanced Time--Frequency Anomaly Detection and Diagnosis (PS-GTF-AD)** for cross-layer wireless telemetry anomaly detection and diagnosis.

## Scope

The package contains source code, tests, configuration files, graph metadata templates, and two reproducibility datasets/subsets: SMD `machine-1-1` and SWaT A12. Generated results, figures, checkpoints, local cache files, and author-identifying information are intentionally excluded.

WCD is not redistributed here. WCD can be provided through a data-access request procedure subject to release approval. The WCD loader and configuration template are included.

## Installation

```bash
pip install -e .
```

If dependencies are already installed and network access is unavailable:

```bash
pip install -e . --no-deps
```

## Quick Checks

```bash
python -m compileall src scripts
python -m pytest -q
```

If `pytest` is not installed, individual scripts can still be run directly.

## Synthetic Smoke Test

```bash
python scripts/run_pipeline.py --config configs/synthetic.yaml
python scripts/plot_results.py --run-dir results/synthetic_smoke
```

Synthetic metrics are for code validation only and must not be reported as paper results.

## SMD Machine-1-1

```bash
python scripts/run_pipeline.py --config configs/smd_machine_1_1.yaml
python scripts/plot_results.py --run-dir results/smd_machine_1_1
```

SMD uses a homogeneous/self-loop graph template because the public SMD data do not include a protocol-semantic KG.

## SWaT A12 with Process-Control KG

```bash
python scripts/run_pipeline.py --config configs/swat_a12_project10.yaml
python scripts/plot_results.py --run-dir results/swat_a12_project10
```

The SWaT graph metadata is converted from the included `kg_source/nodes.csv` and `kg_source/edges_all.csv`. This benchmark uses process-control graph semantics and should not be described as wireless protocol semantics.

## WCD

Place WCD files in a local data directory and update `configs/wcd.yaml`. The stalling label column must be configured as `label_column` or `stalling_label_column`; the loader prevents it from entering input features.

## Anonymity

This package does not include author names, personal paths, generated plots, checkpoints, or previous experiment work directories.