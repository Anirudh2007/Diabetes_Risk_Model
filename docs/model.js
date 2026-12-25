// The same prediction as model.py, in plain JavaScript. It only does arithmetic on the trained numbers.
// A patient is a list of eight numbers in the order of model.features. null means "not measured".

// Log two columns, fill missing values, put every column on the training scale.
function prepare(model, patient) {
  return patient.map((value, i) => {
    let x = value;
    if (x === null) x = model.fill_values[i]; // already logged where needed, so do not log it again
    else if (model.logged.includes(model.features[i])) x = Math.log1p(x);
    return (x - model.centre[i]) / model.scale[i];
  });
}

// log(prior x density) for one group: 0 is "no diabetes", 1 is "diabetes".
function logJoint(model, z, group) {
  const L = model.choleskys[group];
  const w = []; // solves L w = z - mean, one row at a time from the top
  let total = 0;
  for (let i = 0; i < z.length; i++) {
    let left = z[i] - model.means[group][i];
    for (let j = 0; j < i; j++) left -= L[i][j] * w[j];
    w.push(left / L[i][i]);
    total += w[i] * w[i] + 2 * Math.log(L[i][i]) + Math.log(2 * Math.PI);
  }
  return model.log_priors[group] - 0.5 * total;
}

// The probability of the diabetes group.
function predict(model, patient) {
  const z = prepare(model, patient);
  const no = logJoint(model, z, 0);
  const yes = logJoint(model, z, 1);
  const largest = Math.max(no, yes); // keeps exp() away from numbers too small to store
  return Math.exp(yes - largest) / (Math.exp(no - largest) + Math.exp(yes - largest));
}

// What the model puts in when a value was not measured, in normal units.
function filledValue(model, i) {
  const x = model.fill_values[i];
  return model.logged.includes(model.features[i]) ? Math.expm1(x) : x;
}

// Curve heights [no diabetes, diabetes] at one value x of measurement i, looking at that measurement alone.
// This is the marginal of each group's fitted bell-shaped cloud, times the share of patients in the group.
function heightsAlone(model, i, x) {
  const logged = model.logged.includes(model.features[i]);
  const z = ((logged ? Math.log1p(x) : x) - model.centre[i]) / model.scale[i];
  const stretch = logged ? 1 / (1 + x) : 1; // a curve over log(1 + x), redrawn over x
  return [0, 1].map((group) => {
    // Row i of the covariance's Cholesky factor holds the spread of measurement i.
    const sd = Math.hypot(...model.choleskys[group][i]);
    const distance = (z - model.means[group][i]) / sd;
    return Math.exp(model.log_priors[group] - 0.5 * distance * distance) / sd * stretch;
  });
}

// The same two heights when the other seven values stay as they are. At the patient's own value,
// yes / (no + yes) is exactly the model's output. Returned as logs because they can be tiny.
function logHeightsTogether(model, patient, i, x) {
  const z = prepare(model, patient.map((value, k) => (k === i ? x : value)));
  const stretch = model.logged.includes(model.features[i]) ? -Math.log1p(x) : 0;
  return [logJoint(model, z, 0) + stretch, logJoint(model, z, 1) + stretch];
}

// Turn typed text into a number, or say what is wrong with it.
function checkValue(model, i, text) {
  const [low, high] = model.ranges[i];
  const value = Number(text);
  if (String(text).trim() === '' || !Number.isFinite(value)) return { error: 'Enter a number.' };
  if (value < low || value > high) return { error: `Use ${low} to ${high}.` };
  // As many decimals as the dataset has, so that the slider can always stand on the typed value.
  const places = { BMI: 1, DiabetesPedigreeFunction: 3 }[model.features[i]] || 0;
  if (Number(value.toFixed(places)) !== value) {
    return { error: places ? `At most ${places} decimal${places > 1 ? 's' : ''}.` : 'Use a whole number.' };
  }
  return { value };
}

// Count the held-out patients on each side of a cut-off.
function countAt(test, cutoff) {
  const counts = { found: 0, missed: 0, false_alarms: 0, cleared: 0 };
  test.scores.forEach((score, i) => {
    const yes = score >= cutoff;
    if (test.labels[i] === 1) counts[yes ? 'found' : 'missed']++;
    else counts[yes ? 'false_alarms' : 'cleared']++;
  });
  return counts;
}

// Lets Node use this file for the tests. A browser skips this line.
if (typeof module !== 'undefined') {
  module.exports = { predict, filledValue, heightsAlone, logHeightsTogether, checkValue, countAt };
}
