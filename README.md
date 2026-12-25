# Diabetes risk model

> **For learning only.** This is not a medical device, and nothing here is advice or a diagnosis. Do not enter your own results. Talk to a doctor about your health.

A small model that turns eight measurements into a probability of diabetes, and a web page where a visitor guesses against the model and then sees how it decides. On 231 patients it had not seen in training, it finds 64 of the 81 who have diabetes, misses 17 and raises 45 false alarms.

Live demo: https://anirudh2007.github.io/Diabetes_Risk_Model/

![The page as a printed poster: a crowd of drawn women, and a card with eight measurements to guess from](docs/screenshot.png)

The page has four parts: ten test patients to guess, one made-up patient standing on the two curves, all 231 test patients around a movable cut-off, and what moves the output. The ten are drawn with a fixed seed in the same mix of right and wrong answers that the model has on the whole test set. The model gets 7 of them right.

## Results

Python trains on 537 patients. The other 231 are used only to test it. The model says "diabetes" when its output is 27.5% or more.

| Measure | Result | 95% interval | Meaning |
| --- | --- | --- | --- |
| Sensitivity | 79.0% | 69.5% to 87.7% | Patients with diabetes that it finds |
| Specificity | 70.0% | 62.6% to 77.4% | Patients without diabetes that it clears |
| Precision | 58.7% | 49.1% to 68.1% | "Diabetes" answers that are right |
| Accuracy | 73.2% | 67.5% to 79.2% | All answers that are right |
| ROC AUC | 0.825 | 0.770 to 0.877 | How well it puts patients in order. 0.5 is guessing, 1 is perfect |
| Brier score | 0.170 | 0.138 to 0.202 | Average squared error of the probability. Lower is better |

The intervals come from drawing the 231 test patients again 2,000 times.

**Logistic regression does as well or slightly better.** The table uses the same split and the same preprocessing for every model.

| Model | AUC | Brier | Cut-off | Missed | False alarms | Accuracy | Accuracy at 50% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| This model | 0.825 | 0.170 | 27.5% | 17 | 45 | 73.2% | 74.9% |
| Logistic regression | 0.839 | 0.163 | 37.5% | 27 | 26 | 77.1% | 73.2% |
| Glucose alone | 0.797 | 0.176 | 40.0% | 35 | 33 | 70.6% | 73.6% |
| Always "no diabetes" | 0.500 | 0.228 | none | 81 | 0 | 64.9% | 64.9% |

Each model's cut-off was chosen on its own training scores, so missed cases and false alarms trade off differently in each row. The AUC gap to logistic regression is 0.014, with an interval from -0.001 to 0.030, so it could be chance. Cross-validation on the training patients points the same way: log loss 0.509 here and 0.485 for logistic regression (lower is better). The Gaussian model stays because each step of it can be drawn.

**High outputs run too high.** In the fifth of test patients with the highest outputs, the average output was 85%, but 70% had diabetes. The middle fifth goes the other way: 26% on average, and 35% had diabetes.

## How it works

1. **Split.** 70% of patients for training, 30% for the test, with the same share of diabetes in both.
2. **Prepare.** A 0 for glucose, blood pressure, skin fold, insulin or BMI means "not measured". It is replaced by the training median. Pregnancies and insulin are logged, because a few values are very large. Then all columns go on one scale.
3. **Fit.** For each group, with and without diabetes, NumPy works out the averages and the covariance matrix: how the measurements spread and move together.
4. **Predict.** Bayes' rule compares how well a patient fits each group. The sums use logs, so very small numbers do not round to 0.

This is a Gaussian Bayes classifier, also called quadratic discriminant analysis (QDA). It is not Naive Bayes, which treats the measurements as unrelated within each group.

The fill method, the cut-off, and how far each covariance is pulled towards a shape where the measurements do not move together (60%) were chosen by cross-validation on the training patients only. Every average is worked out again inside each fold.

## Run it

```bash
git clone https://github.com/Anirudh2007/Diabetes_Risk_Model.git
cd Diabetes_Risk_Model
pip install -r requirements.txt
python train.py      # chooses the settings and writes docs/model.json
python evaluate.py   # prints every number above and writes results.json
python -m http.server 8000 --directory docs
```

Then open http://localhost:8000. Checked with Python 3.13.

## Run the tests

```bash
python -m pytest
```

The page tests need Node (checked with version 22). The browser tests are skipped if Playwright is missing. To run them: `pip install playwright` and `playwright install chromium`. The tests compare the maths with scikit-learn, check that training gives the same model when the test patients are replaced with nonsense, check that JavaScript and Python agree for all 768 patients to within 0.000000001, check the game's rows and score, and check the numbers in this file against `results.json`.

## Limits

- In these data, "diabetes" means that signs of it were found at a survey examination or in routine care. The dataset's notes do not say if that was before or after these measurements.
- The data are 768 women of Pima heritage, aged 21 or over. The results do not carry over to other people.
- It misses 17 of 81 cases at its own cut-off, and 34 of 81 at 50%.
- 374 of the 768 insulin values were not measured, so they are filled in.
- The first version of this project used the same split. In this version the fill method, the pull and the cut-off were chosen without the test patients. The choice to log two columns was kept from the first version, which looked at all patients.

## Files

```
model.py            data loading, preprocessing and the classifier
train.py            chooses the settings, fits, writes docs/model.json
evaluate.py         test results, baselines, results.json, data for the page
archive/            the dataset
docs/               the web page: model.js predicts, people.js holds the drawings,
                    game.js is the game, app.js is the rest
tests/              the tests
```

## Data

`archive/diabetes.csv` is the Pima Indians Diabetes Database. Its original owner is the US National Institute of Diabetes and Digestive and Kidney Diseases, and Vincent Sigillito donated it in 1990. The earlier README names [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) as the source. All 768 rows match [dataset 37 on OpenML](https://www.openml.org/d/37), which lists its licence only as "Public". No fuller licence text was found, so check the terms before using the data elsewhere.

## Credits

- The first version of the code was committed by Sourabh (commit `1054aa8`, branch `master`).
- NumPy, pandas and scikit-learn. Fonts: Bowlby One and Hanken Grotesk, under the SIL Open Font License (texts in `docs/fonts`).

## Licence

MIT for the code. See [LICENSE](LICENSE).
