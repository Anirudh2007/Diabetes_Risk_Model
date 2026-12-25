"""Are the published numbers the ones the code gives? Everything is worked out again here."""

import json

import pytest

from evaluate import evaluate
from model import ROOT

README = (ROOT / "README.md").read_text()
PAGE = (ROOT / "docs" / "index.html").read_text()


def pct(x):
    return f"{x * 100:.1f}%"


@pytest.fixture(scope="module")
def results():
    return evaluate()[0]


def test_results_file_is_up_to_date(results):
    def close(a, b):
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        return a == b or a == pytest.approx(b, abs=1e-6)
    assert close(json.loads((ROOT / "results.json").read_text()), results)


def test_main_table(results):
    bayes = results["test"]["bayes"]
    for label, key in [("Sensitivity", "sensitivity"), ("Specificity", "specificity"),
                       ("Precision", "precision"), ("Accuracy", "accuracy")]:
        low, high = bayes["interval_95"][key]
        assert f"| {label} | {pct(bayes['at_chosen_cutoff'][key])} | {pct(low)} to {pct(high)} |" in README
    for label, key in [("ROC AUC", "auc"), ("Brier score", "brier")]:
        low, high = bayes["interval_95"][key]
        assert f"| {label} | {bayes[key]:.3f} | {low:.3f} to {high:.3f} |" in README


def test_comparison_table(results):
    for label, name in [("This model", "bayes"), ("Logistic regression", "logistic"),
                        ("Glucose alone", "glucose_only"), ('Always "no diabetes"', "always_no")]:
        row = results["test"][name]
        cut = row.get("at_chosen_cutoff", row["at_half"])
        cutoff = "none" if name == "always_no" else pct(cut["cutoff"])
        assert (f"| {label} | {row['auc']:.3f} | {row['brier']:.3f} | {cutoff} | {cut['missed']} | "
                f"{cut['false_alarms']} | {pct(cut['accuracy'])} | {pct(row['at_half']['accuracy'])} |") in README


def test_sentences(results):
    bayes = results["test"]["bayes"]
    cut, half, top = bayes["at_chosen_cutoff"], bayes["at_half"], bayes["calibration"][-1]
    gap = results["logistic_minus_bayes_auc"]
    losses = {name: row["log_loss_mean"] for name, row in results["cross_validation"].items()}
    for sentence in [
        f"finds {cut['found']} of the {results['test_had_diabetes']} who have diabetes, "
        f"misses {cut['missed']} and raises {cut['false_alarms']} false alarms",
        f"trains on {results['train_rows']} patients. The other {results['test_rows']}",
        f"gap to logistic regression is {gap['difference']:.3f}, with an interval from "
        f"{gap['interval_95'][0]:.3f} to {gap['interval_95'][1]:.3f}",
        f"log loss {losses['bayes']:.3f} here and {losses['logistic']:.3f} for logistic regression",
        f"average output was {top['mean_score']:.0%}, but {top['had_diabetes']:.0%} had diabetes",
        f"do not move together ({results['settings']['shrink']:.0%})",
        f"It misses {cut['missed']} of 81 cases at its own cut-off, and {half['missed']} of 81 at 50%",
        f"{results['missing']['Insulin']} of the {results['rows']} insulin values",
    ]:
        assert sentence in README, sentence


def test_numbers_written_into_the_page(results):
    cut, top = results["test"]["bayes"]["at_chosen_cutoff"], results["test"]["bayes"]["calibration"][-1]
    for sentence in [
        f"cut-off of {pct(cut['cutoff'])} the model misses {cut['missed']} of the 81 test patients",
        f"raises {cut['false_alarms']} false alarms",
        f"average output was {top['mean_score']:.0%}, but {top['had_diabetes']:.0%} had diabetes",
        f"{results['train_rows']} patients are used for training",
        f"one of {results['test_rows']} real patients",
        f"not measured for {results['missing']['Insulin']} of the {results['rows']} patients",
    ]:
        assert sentence in PAGE, sentence


def test_warning_comes_first_in_the_readme_and_on_the_page():
    warning = "nothing here is advice or a diagnosis. Do not enter your own results. Talk to a doctor about your health."
    assert warning in README[:400]
    assert warning in PAGE[PAGE.index("<body>"):][:400]
