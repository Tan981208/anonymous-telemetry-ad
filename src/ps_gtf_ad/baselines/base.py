from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
import pickle


class BaseAnomalyDetector(ABC):
    """Common baseline interface.

    Concrete baseline implementations must declare their architecture and
    threshold protocol explicitly. This abstract class intentionally does not
    impersonate DAGMM/LSTM-VAE/OmniAnomaly/AT/MTAD-GAT when those full models
    are not provided.
    """

    @abstractmethod
    def fit(self, train, val):
        """Fit on training data and calibrate only on validation data."""
        return self

    @abstractmethod
    def score(self, test):
        """Return one anomaly score per aligned test item."""
        return None

    def save(self, path):
        with open(Path(path), 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path):
        with open(Path(path), 'rb') as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f'Loaded object is {type(obj).__name__}, expected {cls.__name__}')
        return obj