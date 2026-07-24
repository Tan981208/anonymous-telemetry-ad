# WCD Access Note

WCD is a cross-layer wireless telemetry dataset used by PS-GTF-AD. It is not redistributed in this anonymous package.

The dataset can be made available through a data-access request procedure after release approval. The included code provides:

- `src/ps_gtf_ad/data/wcd.py`
- `configs/wcd.yaml`
- `data/metadata_templates/wcd_graph.yaml`

The WCD service-layer stalling annotation is treated only as ground truth for evaluation. It must not be included as an input feature, graph node, training signal, spectral-regime selection signal, fusion calibration signal, or threshold-selection signal.

When preparing WCD locally, configure one of:

- `feature_columns`: explicit telemetry feature columns; or
- `label_column` / `stalling_label_column`: label column to remove from numeric feature loading.