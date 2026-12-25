"""Choose the settings by cross-validation on the training rows, fit, and write docs/model.json.

The 231 test rows are split off first and are not used here at all.
"""

import json

import numpy as np
from sklearn.metrics import log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

from model import CAN_BE_MISSING, FEATURES, LOGGED, MODEL_PATH, GaussianBayes, load_data, split_data

FILLS = ["mean", "median"]
SHRINKS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
CUTOFFS = np.arange(4, 37) / 40  # 0.1, 0.125, ... 0.9


def cross_validate(make_model, X, y):
    """Fit on four fifths, score the other fifth, 50 times. Returns 50 pairs (labels, scores).

    make_model() gives a fresh model each time, so its averages come from that fold's training rows only.
    """
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    return [(y[held_out], make_model().fit(X[rest], y[rest]).predict_proba(X[held_out]))
            for rest, held_out in folds.split(X, y)]


def best_cutoff(folds):
    """The cut-off with a good average of sensitivity and specificity.

    Accuracy would favour "no", because about two thirds of the patients do not have diabetes.
    The average is almost level over a wide range, so the single highest point is mostly luck.
    This takes the middle of all cut-offs that come within half a percentage point of the best.
    """
    labels = np.concatenate([y for y, _ in folds])
    scores = np.concatenate([p for _, p in folds])
    balanced = np.array([((scores[labels == 1] >= c).mean() + (scores[labels == 0] < c).mean()) / 2
                         for c in CUTOFFS])
    close = CUTOFFS[balanced >= balanced.max() - 0.005]
    return float(close[len(close) // 2])


def choose_settings(X, y):
    """Try every setting. Lowest log loss wins: it punishes confident wrong answers."""
    best = None
    print("fill    shrink  log loss (50 folds)")
    for fill in FILLS:
        for shrink in SHRINKS:
            folds = cross_validate(lambda: GaussianBayes(fill, shrink), X, y)
            loss = float(np.mean([log_loss(labels, scores) for labels, scores in folds]))
            print(f"{fill:7} {shrink:<7} {loss:.4f}")
            if best is None or loss < best["log_loss"]:
                best = {"fill": fill, "shrink": shrink, "log_loss": loss, "cutoff": best_cutoff(folds)}
    return best


def build():
    """Split, choose, fit. Returns everything that goes into docs/model.json."""
    X, y = load_data()
    X_train, _, y_train, _ = split_data(X, y)
    best = choose_settings(X_train, y_train)
    model = GaussianBayes(best["fill"], best["shrink"]).fit(X_train, y_train)
    return {
        "features": FEATURES,
        "can_be_missing": CAN_BE_MISSING,
        "logged": LOGGED,
        "training_rows": len(y_train),
        "ranges": np.column_stack([np.nanmin(X_train, axis=0), np.nanmax(X_train, axis=0)]).tolist(),
        "cutoff": best["cutoff"],
        **model.to_dict(),
    }


def main():
    saved = build()
    MODEL_PATH.write_text(json.dumps(saved, indent=1) + "\n")
    print(f"\nChosen: fill={saved['fill']}, shrink={saved['shrink']}, cut-off={saved['cutoff']}")
    print(f"Wrote {MODEL_PATH.name} from {saved['training_rows']} training rows")


if __name__ == "__main__":
    main()
