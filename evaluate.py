"""Score the trained model on the 231 held-out rows, next to three baselines.

Writes results.json (every number in the README), docs/test_scores.json and docs/game.json (for the web page).
"""

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from model import FEATURES, ROOT, GaussianBayes, Preprocessor, load_data, load_saved, split_data
from train import best_cutoff, cross_validate

GLUCOSE = [FEATURES.index("Glucose")]
ALL = list(range(len(FEATURES)))


class Logistic:
    """Logistic regression with the same preprocessing. It can use all columns or only some."""

    def __init__(self, fill, columns):
        self.columns = columns
        self.prep = Preprocessor(fill)
        self.model = LogisticRegression()

    def fit(self, X, y):
        self.model.fit(self.prep.fit(X).transform(X)[:, self.columns], y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(self.prep.transform(X)[:, self.columns])[:, 1]


def at_cutoff(y, scores, cutoff):
    """Counts and rates when a score at or above the cut-off means "diabetes"."""
    said_yes = scores >= cutoff
    found, missed = int((said_yes & (y == 1)).sum()), int((~said_yes & (y == 1)).sum())
    false_alarms, cleared = int((said_yes & (y == 0)).sum()), int((~said_yes & (y == 0)).sum())
    return {
        "cutoff": cutoff, "found": found, "missed": missed,
        "false_alarms": false_alarms, "cleared": cleared,
        "accuracy": (found + cleared) / len(y),
        "sensitivity": found / (found + missed),
        "specificity": cleared / (cleared + false_alarms),
        # With no "yes" answers at all, precision has no value.
        "precision": found / (found + false_alarms) if found + false_alarms else None,
    }


def bootstrap(y, scores, cutoff, statistics, rounds=2000):
    """95% intervals: draw the test patients again with replacement and see how far each number moves."""
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(rounds):
        pick = rng.integers(0, len(y), len(y))
        draws.append(statistics(y[pick], *[s[pick] for s in scores], cutoff))
    return {name: np.percentile([d[name] for d in draws], [2.5, 97.5]).tolist() for name in draws[0]}


def main_statistics(y, scores, cutoff):
    cut = at_cutoff(y, scores, cutoff)
    return {"auc": roc_auc_score(y, scores), "brier": brier_score_loss(y, scores),
            **{k: cut[k] for k in ("accuracy", "sensitivity", "specificity", "precision")}}


def auc_gap(y, bayes, logistic, _cutoff):
    return {"auc": roc_auc_score(y, logistic) - roc_auc_score(y, bayes)}


def calibration(y, scores, groups=5):
    """Sort the patients by score, cut into equal groups, compare the average score with what happened."""
    return [{"patients": len(part), "mean_score": float(scores[part].mean()), "had_diabetes": float(y[part].mean())}
            for part in np.array_split(np.argsort(scores), groups)]


def evaluate():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    bayes, cutoff = load_saved()
    makers = {
        "bayes": lambda: GaussianBayes(bayes.fill, bayes.shrink),
        "logistic": lambda: Logistic(bayes.fill, ALL),
        "glucose_only": lambda: Logistic(bayes.fill, GLUCOSE),
    }
    results = {
        "rows": len(y), "had_diabetes": int(y.sum()),
        "train_rows": len(y_train), "test_rows": len(y_test),
        "test_had_diabetes": int(y_test.sum()),
        "missing": {name: int(n) for name, n in zip(FEATURES, np.isnan(X).sum(axis=0))},
        "settings": {"fill": bayes.fill, "shrink": bayes.shrink, "cutoff": cutoff},
        "cross_validation": {}, "test": {},
    }
    test_scores = {}
    for name, make in makers.items():
        folds = cross_validate(make, X_train, y_train)
        aucs = [roc_auc_score(labels, scores) for labels, scores in folds]
        own_cutoff = cutoff if name == "bayes" else best_cutoff(folds)
        results["cross_validation"][name] = {
            "auc_mean": float(np.mean(aucs)), "auc_sd": float(np.std(aucs)),
            "log_loss_mean": float(np.mean([log_loss(labels, scores) for labels, scores in folds])),
            "cutoff": own_cutoff,
        }
        model = bayes if name == "bayes" else make().fit(X_train, y_train)
        scores = test_scores[name] = model.predict_proba(X_test)
        results["test"][name] = {
            "auc": float(roc_auc_score(y_test, scores)),
            "brier": float(brier_score_loss(y_test, scores)),
            "at_chosen_cutoff": at_cutoff(y_test, scores, own_cutoff),
            "at_half": at_cutoff(y_test, scores, 0.5),
        }
    always_no = np.full(len(y_test), y_train.mean())  # the same score for everyone, always below 0.5
    results["test"]["always_no"] = {
        "auc": 0.5, "brier": float(brier_score_loss(y_test, always_no)),
        "at_half": at_cutoff(y_test, always_no, 0.5),
    }
    results["test"]["bayes"]["interval_95"] = bootstrap(y_test, [test_scores["bayes"]], cutoff, main_statistics)
    results["test"]["bayes"]["calibration"] = calibration(y_test, test_scores["bayes"])
    results["logistic_minus_bayes_auc"] = {
        "difference": results["test"]["logistic"]["auc"] - results["test"]["bayes"]["auc"],
        "interval_95": bootstrap(y_test, [test_scores["bayes"], test_scores["logistic"]], cutoff, auc_gap)["auc"],
    }
    return results, test_scores["bayes"], y_test


def pick_game_rows(X, y, model, cutoff, size=10):
    """Ten test patients for "You vs the model", drawn at random with a fixed seed.

    The mix copies the whole test set: as many found, missed, false alarms and cleared per ten patients.
    So the ten are not picked to flatter the model or the player.
    """
    _, rows, _, labels = split_data(np.arange(len(y)), y)  # the same split, but of row numbers
    scores = model.predict_proba(X[rows])
    yes = scores >= cutoff
    kinds = [yes & (labels == 1), ~yes & (labels == 1), yes & (labels == 0), ~yes & (labels == 0)]
    exact = np.array([size * kind.sum() / len(rows) for kind in kinds])
    counts = np.floor(exact).astype(int)
    # Rounding down leaves a few places. They go to the kinds that lost the largest part.
    counts[np.argsort(counts - exact)[:size - counts.sum()]] += 1
    rng = np.random.default_rng(42)
    picked = np.concatenate([rng.choice(np.flatnonzero(kind), n, replace=False) for kind, n in zip(kinds, counts)])
    return [{
        "csv_line": int(rows[i]) + 2,  # line 1 is the header
        "values": [None if np.isnan(value) else float(value) for value in X[rows[i]]],
        "label": int(labels[i]),
        "score": float(scores[i]),
    } for i in rng.permutation(picked)]


def write_page_data(scores, y, game):
    """For the crowd only scores and labels go to the page, sorted by score. Measurements go only for the ten."""
    order = np.argsort(scores)
    test = {"scores": scores[order].tolist(), "labels": y[order].tolist()}
    docs = ROOT / "docs"
    (docs / "test_scores.json").write_text(json.dumps(test) + "\n")
    (docs / "game.json").write_text(json.dumps(game, indent=1) + "\n")
    # The page loads one script instead of fetching JSON, so it also works from a file or a sandboxed frame.
    model = json.loads((docs / "model.json").read_text())
    (docs / "data.js").write_text(
        "// Written by evaluate.py from model.json, test_scores.json and game.json. Do not edit.\n"
        f"const MODEL = {json.dumps(model)};\nconst TEST = {json.dumps(test)};\n"
        f"const GAME = {json.dumps(game)};\n")


def show(results, path=""):
    for key, value in results.items():
        if isinstance(value, dict):
            show(value, f"{path}{key}.")
        else:
            print(f"{path}{key} = {value}")


def main():
    results, scores, y_test = evaluate()
    (ROOT / "results.json").write_text(json.dumps(results, indent=1) + "\n")
    X, y = load_data()
    write_page_data(scores, y_test, pick_game_rows(X, y, *load_saved()))
    show(results)


if __name__ == "__main__":
    main()
