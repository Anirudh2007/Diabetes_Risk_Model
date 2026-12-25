"""Does the page itself say what the model says? Opens it in Chromium, if Playwright is installed."""

import json
import os
import re

import numpy as np
import pytest

from model import ROOT, load_saved
from test_page import EXAMPLE

if not os.environ.get("CI"):  # on GitHub a missing browser must be an error, not a skip
    pytest.importorskip("playwright")
from playwright.sync_api import sync_playwright


@pytest.fixture(scope="module")
def browser():
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    tab = browser.new_page(viewport={"width": 390, "height": 844}, reduced_motion="reduce")
    errors = []
    tab.on("pageerror", lambda error: errors.append(str(error)))
    tab.goto((ROOT / "docs" / "index.html").as_uri())
    yield tab
    tab.close()
    assert errors == []


@pytest.mark.parametrize("glucose", [60, 129, 190])
def test_output_and_sentence_match_the_model(page, glucose):
    page.fill("#number-1", str(glucose))
    patient = [glucose if i == 1 else value for i, value in enumerate(EXAMPLE)]
    model, cutoff = load_saved()
    p = model.predict_proba(np.array([patient], dtype=float))[0]
    shown = f"{p:.0%}"
    side, group = ("At or above", "diabetes") if p >= cutoff else ("Below", "no diabetes")
    assert page.inner_text("#output") == shown
    assert f'{side} the cut-off of 27.5%, so the model says "{group}".' in page.inner_text("#output-text")
    # The picture that opens first must agree with the big number.
    assert page.inner_text("#curves-text").endswith(f"output: {shown}.")


def test_curve_for_glucose_alone_counts_the_group_sizes(page):
    model, _ = load_saved()
    page.check("[value=alone]")
    z = (129 - model.prep.centre[1]) / model.prep.scale[1]
    heights = []
    for mean, L, log_prior in zip(model.means, model.choleskys, model.log_priors):
        variance = (L @ L.T)[1, 1]
        heights.append(np.exp(log_prior - (z - mean[1]) ** 2 / (2 * variance)) / np.sqrt(variance))
    assert page.inner_text("#curves-text").endswith(f"would be {heights[1] / sum(heights):.0%}.")


def test_a_bad_value_gives_no_output(page):
    page.fill("#number-1", "500")
    assert page.inner_text("#output") == "none"
    assert "Use 57 to 198" in page.inner_text("#message-1")
    page.click("#reset")
    assert re.fullmatch(r"\d+%", page.inner_text("#output"))


def test_slider_and_box_always_show_the_same_value(page):
    for i, value in [(5, "33.7"), (6, "0.627"), (6, "2.329"), (5, "18.2")]:
        page.fill(f"#number-{i}", value)
        slider = page.locator("#inputs input[type=range]").nth(i)
        assert float(slider.input_value()) == float(value)
    page.focus("[aria-label='Family history, slider']")
    page.keyboard.press("ArrowLeft")  # 0.01 less, although the slider can stand on thousandths
    assert page.input_value("#number-6") == "2.319"


def test_ranges_are_ranked_and_match_the_model(page):
    model, _ = load_saved()
    names = page.locator("#moves .name").all_inner_texts()
    reach = page.locator("#moves .reach").all_inner_texts()
    glucose = np.linspace(57, 198, 101)
    rows = np.array([[x if i == 1 else value for i, value in enumerate(EXAMPLE)] for x in glucose], dtype=float)
    outputs = model.predict_proba(rows)
    assert (names[0], reach[0]) == ("Glucose", f"{outputs.min():.0%} to {outputs.max():.0%}")
    widths = [bar["width"] for bar in map(lambda b: b.bounding_box(), page.locator("#moves .range").all())]
    assert len(widths) == 8 and widths == sorted(widths, reverse=True)


def test_cutoff_counts_and_crowd(page):
    half = json.loads((ROOT / "results.json").read_text())["test"]["bayes"]["at_half"]
    page.click("#cutoff-half")
    for name in ("found", "missed", "false_alarms", "cleared"):
        assert page.inner_text(f"#{name}") == str(half[name])
    people = page.locator("#people .person")
    assert people.count() == 231
    assert page.locator("#people .person.on").count() == half["found"] + half["false_alarms"]
    assert page.locator("#with .person.wrong").count() == half["missed"]
    assert page.locator("#without .person.wrong").count() == half["false_alarms"]


def test_phone_width_and_reduced_motion(page):
    assert page.evaluate("document.documentElement.scrollWidth") == 390
    page.select_option("#measure", "7")
    assert page.evaluate("document.getAnimations().length") == 0


GAME = json.loads((ROOT / "docs" / "game.json").read_text())


def play(tab, answers):
    """Play with the keyboard only: from the heading, Tab reaches the first answer, Enter gives it."""
    for i, yes in enumerate(answers):
        tab.keyboard.press("Tab")
        if not yes:
            tab.keyboard.press("Tab")
        tab.keyboard.press("Enter")
        yield i
        tab.keyboard.press("Enter")  # the focus is on "Next woman"


def test_game_score_with_the_keyboard(page):
    _, cutoff = load_saved()
    you = model = 0
    page.focus("#turn")
    answers = [True, False] * 5
    for i in play(page, answers):
        row = GAME[i]
        said = row["score"] >= cutoff
        you += answers[i] == bool(row["label"])
        model += said == bool(row["label"])
        assert page.inner_text("#record") == f"Recorded {'with' if row['label'] else 'without'} diabetes."
        assert f"{row['score']:.0%}, so it says \"{'diabetes' if said else 'no diabetes'}\"" in page.inner_text("#verdict")
        assert page.inner_text("#score") == f"You {you}, model {model}"
        # A screen reader hears the record, the verdict and the score.
        assert page.inner_text("#said").endswith(f"You {you}, model {model}.")
        person = page.locator("#queue .step .person").nth(i)
        assert ("yes" if row["label"] else "no") in person.get_attribute("class").split()
    assert page.inner_text("#turn") == f"You {you}, model {model}"
    assert model == 7
    assert "is wrong for 62" in page.inner_text("#end-text")
    page.click("#again")
    assert page.inner_text("#turn") == "Woman 1 of 10" and page.inner_text("#score") == ""


def test_game_shows_the_row_and_takes_no_values(page):
    shown = page.locator("#facts strong").all_inner_texts()
    assert [None if text == "not measured" else float(text) for text in shown] == GAME[0]["values"]
    assert page.locator("#card input").count() == 0
    assert "It does not teach diagnosis." in page.inner_text(".rows-note")


def test_posts_under_her_feet_have_the_heights_of_the_curves(page):
    model, _ = load_saved()
    for glucose in (90, 150):
        page.fill("#number-1", str(glucose))
        patient = np.array([[glucose if i == 1 else value for i, value in enumerate(EXAMPLE)]], dtype=float)
        no, yes = [float(page.get_attribute(f"#post-{group}", "height")) for group in ("no", "yes")]
        assert yes / (no + yes) == pytest.approx(model.predict_proba(patient)[0], abs=1e-6)


def test_she_walks_and_does_not_jump(browser):
    tab = browser.new_page(viewport={"width": 1280, "height": 720})
    tab.goto((ROOT / "docs" / "index.html").as_uri())
    places = tab.evaluate("""async () => {
        const at = () => Number(document.getElementById('post-yes').getAttribute('x'));
        const places = [at()];
        document.getElementById('number-1').value = 190;
        document.getElementById('number-1').dispatchEvent(new Event('input'));
        const start = performance.now();
        while (performance.now() - start < 500) { await new Promise(requestAnimationFrame); places.push(at()); }
        return places;
    }""")
    tab.close()
    steps = np.diff(places)
    assert places[-1] > places[0] and (steps >= 0).all()
    assert (steps > 0).sum() >= 4  # several frames on the way, not one jump


def test_a_page_that_cannot_start_says_so(browser):
    page = (ROOT / "docs" / "index.html").as_uri()
    tab = browser.new_page()
    tab.route("**/model.js", lambda route: route.abort())
    tab.goto(page)
    tab.locator("#stuck").wait_for(state="visible", timeout=8000)
    tab.close()
    tab = browser.new_page()
    tab.goto(page)
    assert tab.locator("#stuck").count() == 0
    tab.close()
