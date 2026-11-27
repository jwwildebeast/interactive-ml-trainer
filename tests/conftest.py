import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def synthetic_df():
    """Two contiguous blocks per class so sequence windowing has room to work."""
    rng = np.random.default_rng(0)
    rows = []
    t = pd.Timestamp("2024-01-01")
    for label, center in [("fault_a", 0.0), ("fault_b", 5.0)]:
        for _block in range(2):
            for _ in range(20):
                rows.append({
                    "timestamp": t,
                    "feature_1": center + rng.normal(0, 0.1),
                    "feature_2": center * 2 + rng.normal(0, 0.1),
                    "status": label,
                })
                t += pd.Timedelta(seconds=1)
    return pd.DataFrame(rows)
