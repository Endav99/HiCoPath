from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold


def make_patient_folds(strata: Sequence[int], n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(strata)
    x = np.arange(len(y))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train_idx, val_idx) for train_idx, val_idx in splitter.split(x, y)]
