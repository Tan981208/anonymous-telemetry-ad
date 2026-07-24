from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, List
import numpy as np
from ps_gtf_ad.graph.schema import GraphMetadata

@dataclass
class TelemetryData:
    train_values: np.ndarray
    val_values: np.ndarray
    test_values: np.ndarray
    test_labels: np.ndarray
    feature_names: List[str]
    graph_metadata: GraphMetadata
    timestamps: Optional[np.ndarray] = None
    dataset_name: str = 'unknown'
    synthetic: bool = False
