"""Is the maths right, and does training ever see the test patients?"""

import json

import numpy as np
import pytest
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

import train
from model import FEATURES, MODEL_PATH, GaussianBayes, load_data, split_data

X, y = load_data()
X_train, X_test, y_train, y_test = split_data(X, y)


@pytest.mark.parametrize("shrink", [0.0, 0.6])
def test_same_probabilities_as_scikit_learn(shrink):
    ours = GaussianBayes("median", shrink).fit(X_train, y_train)
    reference = QuadraticDiscriminantAnalysis(reg_param=shrink)
    reference.fit(ours.prep.transform(X_train), y_train)
    # scikit-learn 1.9 divides the covariance by n, this project by n - 1. Put both on n - 1 to compare.
    sizes = [(y_train == group).sum() for group in (0, 1)]
    reference.scalings_ = [(s - shrink) * n / (n - 1) + shrink for s, n in zip(reference.scalings_, sizes)]
    expected = reference.predict_proba(ours.prep.transform(X_test))[:, 1]
    np.testing.assert_allclose(ours.predict_proba(X_test), expected, atol=1e-9)


def test_train_py_never_uses_the_test_rows(monkeypatch):
    # Run what train.py runs, on a table with nonsense in the test rows. It must give the published model.
    marked = np.column_stack([X, np.arange(len(X))])
    _, test_part, _, _ = split_data(marked, y)
    spoiled = X.copy()
    spoiled[test_part[:, -1].astype(int)] = 9999.0
    new_train, new_test, new_y, _ = split_data(spoiled, y)
    assert (new_test == 9999.0).all()
    assert np.array_equal(new_train, X_train, equal_nan=True) and np.array_equal(new_y, y_train)
    monkeypatch.setattr(train, "load_data", lambda: (spoiled, y))
    rebuilt, published = train.build(), json.loads(MODEL_PATH.read_text())
    assert rebuilt.keys() == published.keys()
    for key, value in published.items():
        if isinstance(value, str) or key in ("features", "can_be_missing", "logged"):
            assert rebuilt[key] == value, key
        else:
            np.testing.assert_allclose(rebuilt[key], value, rtol=0, atol=1e-9, err_msg=key)


def test_scoring_does_not_change_the_model():
    model = GaussianBayes("mean", 0.1).fit(X_train, y_train)
    before = json.dumps(model.to_dict())
    model.predict_proba(X_test)
    assert json.dumps(model.to_dict()) == before


@pytest.mark.parametrize("name", ["Glucose", "Insulin"])
def test_a_missing_value_acts_like_the_training_median(name):
    # Insulin is the case that went wrong in the first web form: its fill value was logged twice.
    column = FEATURES.index(name)
    model = GaussianBayes("median", 0.6).fit(X_train, y_train)
    patient = np.array([[3, 138, 74, 30, 120, 33.5, 0.45, 38]])
    missing, filled = patient.copy(), patient.copy()
    missing[0, column] = np.nan
    logs = np.log1p(X_train[:, column]) if name == "Insulin" else X_train[:, column]
    median = np.nanmedian(logs)
    filled[0, column] = np.expm1(median) if name == "Insulin" else median
    assert model.predict_proba(missing) == pytest.approx(model.predict_proba(filled), abs=1e-12)


def test_only_impossible_zeros_count_as_missing():
    counts = dict(zip(FEATURES, np.isnan(X).sum(axis=0)))
    assert counts["Insulin"] == 374 and counts["Glucose"] == 5
    assert counts["Pregnancies"] == 0 and (X[:, 0] == 0).sum() == 111


def test_extreme_patient_gives_a_real_probability():
    # Both densities round to 0 as plain numbers here. The version with logs must still answer.
    model = GaussianBayes("median", 0.0).fit(X_train, y_train)
    far_away = np.array([[17, 5000, 5000, 5000, 1e6, 5000, 500, 5000]])
    assert np.exp(model.log_joint(far_away)).max() == 0
    probability = model.predict_proba(far_away)[0]
    assert np.isfinite(probability) and 0 <= probability <= 1
