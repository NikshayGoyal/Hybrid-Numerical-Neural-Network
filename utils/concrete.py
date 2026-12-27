"""UCI Concrete Compressive Strength, I. Yeh (1998), DOI 10.24432/C5PK67.
CC BY 4.0. Original numeric cells, exported in original order with short headers.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

DIGEST = "c71a77e33d0c29497d5db0cdadc24203d22f2eb1ecdbf1e1e6ae670d5dc82efe"
CSV = Path(__file__).with_name("concrete_data.csv")


def groups_for(X, tolerance=1.0):
    """Use single-linkage components in raw ingredient space, ignoring age."""
    if X.ndim != 2 or X.shape[1] < 7 or not 0 <= tolerance < np.inf:
        raise ValueError("Expected seven ingredient columns and a finite tolerance")
    tree = cKDTree(X[:, :7])
    adj = tree.sparse_distance_matrix(tree, tolerance + 1e-10, p=np.inf,
                                      output_type="coo_matrix")
    _, groups = connected_components(adj, directed=False)
    # Number each group by first occurrence for consistent row identifiers.
    _, first, inv = np.unique(groups, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inv]


def load_data(path=CSV):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected change to the concrete dataset")
    data = np.loadtxt(raw.splitlines(), delimiter=",", skiprows=1)
    if data.shape != (1030, 9) or not np.isfinite(data).all():
        raise ValueError("Unexpected observations")
    keep = np.sort(np.unique(data, axis=0, return_index=True)[1])
    clean = data[keep]
    X, y = clean[:, :8].copy(), clean[:, 8].copy()
    groups = groups_for(X)
    return X, y, groups, keep + 2  # Original 1-based worksheet row, including header


def partition(groups):
    """Return sorted development and test IDs and folds indexed ONLY within development."""
    split = GroupShuffleSplit(test_size=.2, random_state=2026, n_splits=1)
    dev, test = next(split.split(groups, groups=groups))
    g = groups[dev]
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=5601).split(g, groups=g))
    if (np.intersect1d(g, groups[test]).size or
            any(np.intersect1d(g[a], g[b]).size for a, b in folds) or
            not np.array_equal(np.sort(np.concatenate([b for _, b in folds])),
                               np.arange(len(dev)))):
        raise ValueError("Group overlap or invalid folds")
    return dev, test, folds


def transformed(X):
    x = np.asarray(X, dtype=float).copy()
    if x.shape[1] != 8 or np.any(x[:, 7] <= 0):
        raise ValueError("Invalid input width or age")
    x[:, 7] = np.log1p(x[:, 7])
    return x


class Preprocess:
    """Fit on the current training rows only. Convert all scores back to MPa."""
    def __init__(self, X, y):
        self.features = StandardScaler().fit(transformed(X))
        self.targets = StandardScaler().fit(y.reshape(-1, 1))

    def x(self, X):
        return self.features.transform(transformed(X))

    def y(self, y):
        return self.targets.transform(y.reshape(-1, 1))

    def inverse(self, y):
        return self.targets.inverse_transform(y.reshape(-1, 1)).ravel()
