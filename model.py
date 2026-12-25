"""The data loading, the preprocessing and the classifier. Training only ever sees the rows it is given."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "archive" / "diabetes.csv"
MODEL_PATH = ROOT / "docs" / "model.json"

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
# A living person cannot have a value of 0 here, so 0 means "not measured".
CAN_BE_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# Most values are small and a few are very large. The log makes the shape closer to a bell curve.
LOGGED = ["Pregnancies", "Insulin"]


def load_data():
    """Return the measurements, with NaN for "not measured", and the 0/1 labels."""
    table = pd.read_csv(DATA_PATH)
    X = table[FEATURES].astype(float)
    X[CAN_BE_MISSING] = X[CAN_BE_MISSING].replace(0, np.nan)
    return X.to_numpy(), table["Outcome"].to_numpy()


def split_data(X, y):
    """The same 537 / 231 split that the first version of this project used."""
    return train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)


class Preprocessor:
    """Log two columns, fill missing values, put all columns on one scale."""

    def __init__(self, fill="mean"):
        self.fill = fill

    def fit(self, X):
        X = self._log(X)
        average = np.nanmean if self.fill == "mean" else np.nanmedian
        self.fill_values = average(X, axis=0)
        X = self._fill(X)
        self.centre = X.mean(axis=0)
        self.scale = X.std(axis=0)
        return self

    def transform(self, X):
        return (self._fill(self._log(X)) - self.centre) / self.scale

    def _log(self, X):
        X = np.array(X, dtype=float)
        columns = [FEATURES.index(name) for name in LOGGED]
        X[:, columns] = np.log1p(X[:, columns])  # log(1 + x), because x can be 0
        return X

    def _fill(self, X):
        return np.where(np.isnan(X), self.fill_values, X)


class GaussianBayes:
    """One bell-shaped cloud (mean and covariance) per group, then Bayes' rule. Also called QDA."""

    def __init__(self, fill="mean", shrink=0.0):
        self.fill = fill
        self.shrink = shrink

    def fit(self, X, y):
        self.prep = Preprocessor(self.fill).fit(X)
        Z = self.prep.transform(X)
        self.means, self.choleskys, self.log_priors = [], [], []
        for group in (0, 1):
            rows = Z[y == group]
            covariance = np.cov(rows, rowvar=False)
            # Pull the covariance towards a plain round cloud. 0 leaves it as measured.
            covariance = (1 - self.shrink) * covariance + self.shrink * np.eye(Z.shape[1])
            self.means.append(rows.mean(axis=0))
            self.choleskys.append(np.linalg.cholesky(covariance))
            self.log_priors.append(np.log(len(rows) / len(Z)))
        return self

    def log_joint(self, X):
        """log(prior x density) for each row and group."""
        Z = self.prep.transform(X)
        columns = []
        for mean, L, log_prior in zip(self.means, self.choleskys, self.log_priors):
            # covariance = L L'. Solving L w = (z - mean) avoids inverting the covariance,
            # and the log determinant is twice the sum of the logs on L's diagonal.
            w = np.linalg.solve(L, (Z - mean).T)
            log_det = 2 * np.log(np.diag(L)).sum()
            log_density = -0.5 * ((w**2).sum(axis=0) + log_det + len(mean) * np.log(2 * np.pi))
            columns.append(log_prior + log_density)
        return np.column_stack(columns)

    def predict_proba(self, X):
        """The probability of the diabetes group for each row."""
        joint = self.log_joint(X)
        # Densities can be too small for a float, so subtract the largest log first (log-sum-exp).
        largest = joint.max(axis=1, keepdims=True)
        log_total = largest[:, 0] + np.log(np.exp(joint - largest).sum(axis=1))
        return np.exp(joint[:, 1] - log_total)

    def to_dict(self):
        """Only the trained numbers. docs/model.js needs nothing else."""
        return {
            "fill": self.fill,
            "shrink": self.shrink,
            "fill_values": self.prep.fill_values.tolist(),
            "centre": self.prep.centre.tolist(),
            "scale": self.prep.scale.tolist(),
            "log_priors": [float(p) for p in self.log_priors],
            "means": [m.tolist() for m in self.means],
            "choleskys": [L.tolist() for L in self.choleskys],
        }

    @classmethod
    def from_dict(cls, saved):
        model = cls(saved["fill"], saved["shrink"])
        model.prep = Preprocessor(saved["fill"])
        model.prep.fill_values = np.array(saved["fill_values"])
        model.prep.centre = np.array(saved["centre"])
        model.prep.scale = np.array(saved["scale"])
        model.log_priors = saved["log_priors"]
        model.means = [np.array(m) for m in saved["means"]]
        model.choleskys = [np.array(L) for L in saved["choleskys"]]
        return model


def load_saved():
    """Return the trained model and the decision cut-off from docs/model.json."""
    saved = json.loads(MODEL_PATH.read_text())
    return GaussianBayes.from_dict(saved), saved["cutoff"]
