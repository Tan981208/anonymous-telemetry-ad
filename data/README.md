# Data

This anonymous code package includes two reproducibility datasets/subsets:

1. `data/public/smd/ServerMachineDataset/`
   - Included machine: `machine-1-1`.
   - Directory layout follows the public Server Machine Dataset format: `train/`, `test/`, `test_label/`.
   - The bundled metadata `data/metadata_templates/smd_38_no_edge_graph.yaml` is a homogeneous/self-loop graph template for SMD because SMD does not provide a protocol-semantic KG.

2. `data/public/swat_a12/`
   - File: `swat2026_a12.csv`.
   - KG provenance files: `kg_source/nodes.csv` and `kg_source/edges_all.csv`.
   - Converted PS-GTF-AD graph metadata: `data/metadata_templates/swat_a12_project10_graph.yaml`.
   - This is SWaT process-control graph semantics. It is provided as an auxiliary public telemetry benchmark, not as wireless protocol telemetry.

WCD is not redistributed in this anonymous package. WCD is a wireless cross-layer telemetry dataset and can be made available through a data-access request procedure after release approval. The loader and `configs/wcd.yaml` are included, and WCD stalling labels are treated strictly as evaluation annotations, not input features, graph nodes, training signals, or threshold-calibration data.

No generated result files, plots, checkpoints, or cached embeddings are included.