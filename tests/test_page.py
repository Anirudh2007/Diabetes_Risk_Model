"""Does the web page compute exactly what Python computes? Needs Node."""

import json
import subprocess

import numpy as np
import pytest
from scipy.stats import norm

from evaluate import pick_game_rows
from model import DATA_PATH, FEATURES, LOGGED, ROOT, load_data, load_saved, split_data

X, y = load_data()
# The made-up patient that the page opens with (EXAMPLE in docs/app.js).
EXAMPLE = [4, 129, 74, 32, None, 36.5, 0.6, 45]


def ask_js(**questions):
    done = subprocess.run(["node", str(ROOT / "tests" / "run_js.js")], input=json.dumps(questions),
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def as_list(row):
    return [None if np.isnan(value) else float(value) for value in row]


def test_same_probability_for_all_768_patients():
    model, _ = load_saved()
    in_js = ask_js(predict=[[as_list(row)] for row in X])["predict"]
    assert np.isnan(X).any(axis=1).sum() == 376  # rows with a missing value are part of this check
    assert len(in_js) == 768
    np.testing.assert_allclose(in_js, model.predict_proba(X), rtol=0, atol=1e-9)


def test_same_probability_when_every_optional_value_is_missing():
    model, _ = load_saved()
    row = [2.0, None, None, None, None, None, 0.3, 30.0]
    expected = model.predict_proba(np.array([row], dtype=float))[0]
    assert ask_js(predict=[[row]])["predict"][0] == pytest.approx(expected, abs=1e-9)


def test_curve_heights_give_the_models_output():
    age = FEATURES.index("Age")
    answers = ask_js(predict=[[EXAMPLE]], logHeightsTogether=[[EXAMPLE, age, 45]])
    no, yes = answers["logHeightsTogether"][0]
    assert 1 / (1 + np.exp(no - yes)) == pytest.approx(answers["predict"][0], abs=1e-9)


def test_curves_for_one_measurement_are_the_models_marginals():
    # A marginal of a Gaussian is a bell curve with that measurement's own mean and variance (scipy's norm).
    # The page leaves out one constant, the same for both groups, so page / expected must be flat.
    model, _ = load_saved()
    for i, name in enumerate(FEATURES):
        low, high = np.nanmin(X[:, i]), np.nanmax(X[:, i])
        grid = np.linspace(low, high, 50)
        page = np.array(ask_js(heightsAlone=[[i, x] for x in grid.tolist()])["heightsAlone"])
        logged = name in LOGGED
        z = ((np.log1p(grid) if logged else grid) - model.prep.centre[i]) / model.prep.scale[i]
        expected = []
        for mean, L, log_prior in zip(model.means, model.choleskys, model.log_priors):
            sd = np.sqrt((L @ L.T)[i, i])
            expected.append(np.exp(log_prior) * norm.pdf(z, mean[i], sd) / (1 + grid if logged else 1))
        ratio = page / np.array(expected).T
        np.testing.assert_allclose(ratio, ratio[0, 0], rtol=1e-9, err_msg=name)


def test_counts_match_python_at_every_cutoff():
    model, _ = load_saved()
    _, X_test, _, y_test = split_data(X, y)
    scores = model.predict_proba(X_test)
    published = json.loads((ROOT / "docs" / "test_scores.json").read_text())
    np.testing.assert_allclose(published["scores"], np.sort(scores), rtol=0, atol=1e-9)
    cutoffs = [k / 40 for k in range(41)]
    for cutoff, js in zip(cutoffs, ask_js(countAt=[[c] for c in cutoffs])["countAt"]):
        yes = scores >= cutoff
        assert js == {"found": (yes & (y_test == 1)).sum(), "missed": (~yes & (y_test == 1)).sum(),
                      "false_alarms": (yes & (y_test == 0)).sum(), "cleared": (~yes & (y_test == 0)).sum()}


@pytest.mark.parametrize("name, text, ok", [
    ("Glucose", "138", True), ("Glucose", "129.5", False), ("Glucose", "", False), ("Glucose", "  ", False), ("Glucose", "abc", False),
    ("Glucose", "-5", False), ("Glucose", "0", False), ("Glucose", "1e9", False), ("Glucose", "Infinity", False),
    ("Glucose", "NaN", False), ("Pregnancies", "0", True), ("Pregnancies", "2.5", False), ("BMI", "33.5", True), ("BMI", "33.55", False),
    ("DiabetesPedigreeFunction", "0.084", True), ("DiabetesPedigreeFunction", "0.6274", False),
])
def test_typed_values_are_checked(name, text, ok):
    answer = ask_js(checkValue=[[FEATURES.index(name), text]])["checkValue"][0]
    assert ("value" in answer) == ok and ("error" in answer) != ok


def test_page_data_is_a_copy_of_the_json_files():
    docs = ROOT / "docs"
    lines = (docs / "data.js").read_text().splitlines()
    for line, start, name in zip(lines[1:], ["const MODEL = ", "const TEST = ", "const GAME = "],
                                 ["model.json", "test_scores.json", "game.json"]):
        assert json.loads(line.removeprefix(start).rstrip(";")) == json.loads((docs / name).read_text())
    assert set(json.loads((docs / "test_scores.json").read_text())) == {"scores", "labels"}


def test_example_patient_is_not_in_the_dataset():
    assert "const EXAMPLE = [4, 129, 74, 32, null, 36.5, 0.6, 45];" in (ROOT / "docs" / "app.js").read_text()
    measured = [i for i, value in enumerate(EXAMPLE) if value is not None]
    same = (X[:, measured] == np.array([EXAMPLE[i] for i in measured])).sum(axis=1)
    assert same.max() < 4


def test_the_ten_game_rows_come_from_the_test_part_and_match_the_csv_and_the_model():
    game = json.loads((ROOT / "docs" / "game.json").read_text())
    model, cutoff = load_saved()
    lines = DATA_PATH.read_text().splitlines()
    test_rows = split_data(np.arange(len(y)), y)[1]
    assert len({row["csv_line"] for row in game}) == 10
    for row in game:
        in_file = [float(cell) for cell in lines[row["csv_line"] - 1].split(",")]
        missing_as_zero = [0.0 if value is None else value for value in row["values"]]
        assert missing_as_zero + [row["label"]] == in_file
        assert row["csv_line"] - 2 in test_rows
        assert row["score"] == pytest.approx(model.predict_proba(X[[row["csv_line"] - 2]])[0], abs=1e-9)
    # The same mix as the test set (64 found, 17 missed, 45 false alarms, 105 cleared), rounded to ten.
    kinds = [(row["label"], row["score"] >= cutoff) for row in game]
    assert [kinds.count(kind) for kind in [(1, True), (1, False), (0, True), (0, False)]] == [3, 1, 2, 4]


def test_the_game_rows_are_what_the_fixed_seed_gives():
    game = json.loads((ROOT / "docs" / "game.json").read_text())
    fresh = pick_game_rows(X, y, *load_saved())
    assert [row["csv_line"] for row in game] == [row["csv_line"] for row in fresh]
