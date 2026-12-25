// The made-up patient, the crowd and the ranges. The arithmetic is in model.js, the drawings are in people.js,
// the trained numbers (MODEL, TEST) are in data.js, and the game is in game.js.

// Made up, not a row of the dataset. null means "not measured".
const EXAMPLE = [4, 129, 74, 32, null, 36.5, 0.6, 45];

// In the order of MODEL.features. digits is the number of decimals in the dataset.
const MEASURES = [
  { name: 'Pregnancies', unit: 'number', digits: 0 },
  { name: 'Glucose', unit: 'mg/dL, 2-hour test', digits: 0 },
  { name: 'Blood pressure', unit: 'mm Hg, diastolic', digits: 0 },
  { name: 'Skin fold', unit: 'mm, upper arm', digits: 0 },
  { name: 'Insulin', unit: 'mu U/ml, 2-hour test', digits: 0 },
  { name: 'BMI', unit: 'kg/m²', digits: 1 },
  { name: 'Family history', unit: 'pedigree score', digits: 3 },
  { name: 'Age', unit: 'years', digits: 0 },
];

const $ = (id) => document.getElementById(id);
const rows = []; // the controls of each measurement
let shown = 1; // the measurement in the big picture, glucose first
const stillness = window.matchMedia('(prefers-reduced-motion: reduce)');

// ---- Small helpers ----

function make(tag, className, parent, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text) el.textContent = text;
  if (parent) parent.append(el);
  return el;
}

function draw(svg, tag, attributes, text) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
  if (text) el.textContent = text;
  svg.append(el);
  return el;
}

function percent(p) {
  if (p < 0.01) return '<1%';
  if (p > 0.99) return '>99%';
  return `${Math.round(p * 100)}%`;
}

const cutoffText = (c) => `${Number((c * 100).toFixed(1))}%`;
const inWords = (i, value) => String(Number(value.toFixed(MEASURES[i].digits)));

// Screen readers hear one summary after the slider stops, not one for every step.
let timer;
function announce(text) {
  clearTimeout(timer);
  timer = setTimeout(() => { $('announce').textContent = text; }, 700);
}

// ---- The eight inputs ----

function buildInputs() {
  MEASURES.forEach((measure, i) => {
    const [low, high] = MODEL.ranges[i];
    const step = 10 ** -measure.digits;
    const row = make('div', 'row', $('inputs'));
    const label = make('label', 'name', row, measure.name);
    const note = make('p', 'note', row);
    note.id = `message-${i}`;

    const slider = make('input', '', row);
    Object.assign(slider, { type: 'range', min: low, max: high, step });
    slider.setAttribute('aria-label', `${measure.name}, slider`);

    const number = make('input', 'number', row);
    Object.assign(number, { type: 'number', id: `number-${i}`, min: low, max: high, step: 'any', inputMode: 'decimal' });
    number.setAttribute('aria-describedby', note.id);
    label.htmlFor = number.id;

    let skip = null;
    if (MODEL.can_be_missing.includes(MODEL.features[i])) {
      const box = make('label', 'skip', row);
      skip = make('input', '', box);
      skip.type = 'checkbox';
      make('span', 'vh', box, `${measure.name} not measured`);
    }

    rows.push({ row, number, slider, skip, note });
    slider.addEventListener('input', () => { number.value = slider.value; changed(i); });
    number.addEventListener('input', () => { if (number.value !== '') slider.value = number.value; changed(i); });
    if (skip) skip.addEventListener('change', () => changed(i));
    if (measure.digits === 3) {
      // Thousandths are too fine for the arrow keys, so one press moves by 0.01.
      slider.addEventListener('keydown', (event) => {
        const way = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
        if (!way) return;
        event.preventDefault();
        slider.stepUp(10 * way);
        slider.dispatchEvent(new Event('input'));
      });
    }
  });
}

function setPatient(patient) {
  patient.forEach((value, i) => {
    const { number, slider, skip } = rows[i];
    const start = value === null ? inWords(i, filledValue(MODEL, i)) : value;
    number.value = start;
    slider.value = start;
    if (skip) skip.checked = value === null;
  });
}

// Read the eight controls. Returns null if a typed value cannot be used.
function readPatient() {
  let usable = true;
  const patient = rows.map(({ row, number, slider, skip, note }, i) => {
    const missing = Boolean(skip && skip.checked);
    row.classList.toggle('off', missing);
    number.disabled = missing;
    slider.disabled = missing;
    const answer = missing ? { value: null } : checkValue(MODEL, i, number.value);
    // Unit, error and "filled in" share one line, so the rows never change height.
    note.textContent = answer.error || (missing ? 'training median' : MEASURES[i].unit);
    row.classList.toggle('bad', Boolean(answer.error));
    number.setAttribute('aria-invalid', Boolean(answer.error));
    if (answer.error) usable = false;
    return answer.value;
  });
  return usable ? patient : null;
}

// ---- Output and curves ----

function showOutput(p) {
  const words = percent(p);
  const side = p >= MODEL.cutoff ? 'At or above' : 'Below';
  const group = p >= MODEL.cutoff ? 'diabetes' : 'no diabetes';
  $('output').textContent = words;
  $('other').textContent = `${p < 0.01 || p > 0.99 ? percent(1 - p) : `${100 - Math.round(p * 100)}%`} no diabetes`;
  $('share').style.width = `${p * 100}%`;
  $('output-text').textContent = `${side} the cut-off of ${cutoffText(MODEL.cutoff)}, so the model says "${group}".`;
  announce(`Model's output: ${words}. ${side} the cut-off.`);
}

// What the picture should show: heights of both hills from 0 to 1, and where the patient stands.
function hillsFor(patient) {
  const together = document.querySelector('[name=view]:checked').value === 'together';
  const [low, high] = MODEL.ranges[shown];
  const now = patient[shown] === null ? filledValue(MODEL, shown) : patient[shown];
  const xs = Array.from({ length: 201 }, (_, k) => low + (k / 200) * (high - low));

  let pairs;
  let atNow;
  if (together) {
    const logs = [...xs, now].map((x) => logHeightsTogether(MODEL, patient, shown, x));
    const largest = Math.max(...logs.flat());
    pairs = logs.map((pair) => pair.map((h) => Math.exp(h - largest)));
    const [no, yes] = logs[logs.length - 1];
    atNow = 1 / (1 + Math.exp(no - yes));
  } else {
    pairs = [...xs, now].map((x) => heightsAlone(MODEL, shown, x));
    const [no, yes] = pairs[pairs.length - 1];
    atNow = yes / (no + yes);
  }
  const top = Math.max(...pairs.slice(0, -1).flat());
  return { together, now, atNow, heights: pairs.flat().map((h) => h / top), at: (now - low) / (high - low) };
}

let drawn = null; // what is on the screen at this moment: { heights, at }
let frame = 0;

// Move from what is on the screen to the new hills in a quarter of a second. The last frame is exact.
function showHills(patient) {
  const goal = hillsFor(patient);
  writeHills(goal, patient);
  cancelAnimationFrame(frame);
  if (stillness.matches || !drawn) {
    drawHills(goal, 0);
    return;
  }
  const from = drawn;
  const start = performance.now();
  const step = (time) => {
    const t = Math.min(1, Math.max(0, (time - start) / 260));
    const eased = 1 - (1 - t) ** 3;
    const mix = (a, b) => a + (b - a) * eased;
    const lean = (goal.at - from.at) * 60 * Math.sin(Math.PI * t); // she leans into the walk
    drawHills(t === 1 ? goal : { heights: goal.heights.map((h, k) => mix(from.heights[k], h)), at: mix(from.at, goal.at) }, Math.max(-9, Math.min(9, lean)));
    if (t < 1) frame = requestAnimationFrame(step);
  };
  frame = requestAnimationFrame(step);
}

function drawHills({ heights, at }, lean) {
  drawn = { heights, at };
  const svg = $('curves');
  const width = svg.clientWidth;
  if (width === 0) return; // no layout yet, drawn again as soon as there is
  const small = width < 500;
  const scale = small ? 0.46 : 0.72; // her size, 1 is 240 high
  const floor = svg.clientHeight - 26;
  const room = floor - 240 * scale - 30; // the highest hill still leaves space for her and the label
  const margin = small ? 16 : 24;
  const xAt = (share) => margin + share * (width - 2 * margin);
  const yAt = (h) => floor - h * room;

  ['no', 'yes'].forEach((group, g) => {
    let line = '';
    for (let k = 0; k <= 200; k++) line += `${k ? 'L' : 'M'}${xAt(k / 200).toFixed(1)} ${yAt(heights[2 * k + g]).toFixed(1)}`;
    $(`hill-${group}`).setAttribute('d', `${line}L${xAt(1)} ${floor}L${xAt(0)} ${floor}Z`);
    $(`line-${group}`).setAttribute('d', line);
    const post = $(`post-${group}`);
    const y = yAt(heights[402 + g]);
    post.setAttribute('x', xAt(at) + (g ? 1 : -13));
    post.setAttribute('y', y);
    post.setAttribute('height', Math.max(0, floor - y));
  });
  // She stands on the higher of the two posts.
  const feet = yAt(Math.max(heights[402], heights[403]));
  $('patient').setAttribute('transform', `translate(${xAt(at)} ${feet}) rotate(${lean}) scale(${scale}) translate(-50 -236)`);
  const label = $('stand');
  const half = label.textContent.length * 4.8;
  label.setAttribute('x', Math.min(Math.max(xAt(at), half), width - half));
  label.setAttribute('y', feet - 240 * scale - 12);
  const axis = $('ground').children;
  axis[0].setAttribute('d', `M0 ${floor}H${width}`);
  [0, width / 2, width].forEach((x, k) => { axis[k + 1].setAttribute('x', x); axis[k + 1].setAttribute('y', floor + 20); });
}

function writeHills({ together, now, atNow }, patient) {
  const [low, high] = MODEL.ranges[shown];
  const [, first, middle, last] = $('ground').children;
  first.textContent = low;
  middle.textContent = `${MEASURES[shown].name}, ${MEASURES[shown].unit}`;
  last.textContent = high;
  $('stand').textContent = patient[shown] === null ? `${inWords(shown, now)}, filled in` : inWords(shown, now);
  $('patient').classList.toggle('on', predict(MODEL, patient) >= MODEL.cutoff);

  const name = MEASURES[shown].name === 'BMI' ? 'BMI' : MEASURES[shown].name.toLowerCase();
  $('curves-text').textContent = together
    ? `At ${inWords(shown, now)}, diabetes has ${percent(atNow)} of the two heights added up. That is the model's output: ${percent(atNow)}.`
    : `From ${name} alone the output would be ${percent(atNow)}.`;
  const logNote = MODEL.logged.includes(MODEL.features[shown]) ? ' Fitted on a log scale, so the curves lean.' : '';
  $('curves-note').textContent = (together
    ? `How common each ${name} value is in each group if the other seven stay the same, scaled by the group's size.`
    : "Each group's fitted curve for this one measurement (its marginal), times the group's size.") + logNote;
}

function buildHills() {
  const svg = $('curves');
  // The diabetes hill is printed in dots, so the two can be told apart without colour.
  const dots = draw(draw(svg, 'defs', {}), 'pattern', { id: 'dots', width: 7, height: 7, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(35)' });
  draw(dots, 'circle', { class: 'dots', cx: 3.5, cy: 3.5, r: 2.5 });
  draw(svg, 'path', { id: 'hill-no', class: 'hill no' });
  draw(svg, 'path', { id: 'hill-yes', class: 'hill yes' });
  draw(svg, 'path', { id: 'line-no', class: 'line no' });
  draw(svg, 'path', { id: 'line-yes', class: 'line yes' });
  draw(svg, 'rect', { id: 'post-no', class: 'post no', width: 12 });
  draw(svg, 'rect', { id: 'post-yes', class: 'post yes', width: 12 });
  const ground = draw(svg, 'g', { id: 'ground' });
  draw(ground, 'path', { class: 'axis' });
  draw(ground, 'text', {});
  draw(ground, 'text', { 'text-anchor': 'middle' });
  draw(ground, 'text', { 'text-anchor': 'end' });
  drawPerson(svg, 1, 0, 0, 1, 'big').id = 'patient';
  draw(svg, 'text', { id: 'stand', 'text-anchor': 'middle' });
}

// ---- What moves the output ----

function drawMoves(patient, p) {
  const ranges = MEASURES.map((measure, i) => {
    const [low, high] = MODEL.ranges[i];
    const points = Array.from({ length: 101 }, (_, k) => {
      const x = low + (k / 100) * (high - low);
      return { x, output: predict(MODEL, patient.map((value, j) => (j === i ? x : value))) };
    }).sort((a, b) => a.output - b.output);
    return { i, name: measure.name, least: points[0], most: points[100] };
  });
  const width = (range) => range.most.output - range.least.output;
  ranges.sort((a, b) => width(b) - width(a)); // widest first

  $('moves').style.setProperty('--now', `${p * 100}%`);
  $('moves').replaceChildren(...ranges.map((range) => {
    const { i, name, least, most } = range;
    const item = make('li');
    make('span', 'name', item, name);
    const track = make('span', 'track', item);
    track.setAttribute('aria-hidden', 'true');
    const bar = make('span', 'range', track);
    bar.style.left = `${least.output * 100}%`;
    bar.style.width = `${width(range) * 100}%`;
    make('span', '', bar, inWords(i, least.x));
    make('span', '', bar, inWords(i, most.x));
    const [from, to] = [percent(least.output), percent(most.output)];
    make('span', 'reach', item, from === to ? from : `${from} to ${to}`);
    return item;
  }));
}

// ---- Update ----

function update() {
  const patient = readPatient();
  document.body.classList.toggle('no-output', !patient);
  if (!patient) {
    $('output').textContent = 'none';
    $('output-text').textContent = 'One value cannot be used. See the message under its name.';
    announce('No output. One of the values cannot be used.');
    return;
  }
  const p = predict(MODEL, patient);
  showOutput(p);
  showHills(patient);
  drawMoves(patient, p);
}

// The big picture follows the measurement that was changed last.
function changed(i) {
  shown = i;
  $('measure').value = i;
  update();
}

// ---- The cut-off ----

// One figure per test patient. Built once for each width, then only classes change.
const crowd = []; // { score, label, person }
const EDGE = 6; // half the slider's handle, so that the line stands above the handle

function buildCrowd() {
  const width = $('with').clientWidth;
  if (width === 0) return;
  crowd.length = 0;
  const binWidth = (width - 2 * EDGE) / 40; // one bin per slider step
  const perRow = Math.max(1, Math.round(binWidth / 12));
  const scale = width < 600 ? 0.17 : 0.26;
  const rise = width < 600 ? 7 : 13; // how much higher the next row stands

  [['without', 0], ['with', 1]].forEach(([id, group]) => {
    const used = Array(40).fill(0);
    const places = [];
    TEST.scores.forEach((score, k) => {
      if (TEST.labels[k] !== group) return;
      const bin = Math.min(39, Math.floor(score * 40));
      const n = used[bin]++;
      const row = Math.floor(n / perRow);
      // Every second row stands half a step aside, so that heads show between shoulders.
      const across = ((n % perRow) + 0.5 + (row % 2 ? 0.2 : -0.2)) / perRow;
      places.push({ score, k, row, x: EDGE + (bin + across) * binWidth });
    });
    const height = Math.max(...places.map((p) => p.row)) * rise + 240 * scale + 16;
    const svg = $(id);
    svg.replaceChildren();
    svg.style.height = `${height}px`;
    places.sort((a, b) => b.row - a.row || a.x - b.x); // the back row is drawn first
    for (const { score, k, row, x } of places) {
      const person = drawPerson(svg, k * 7, x, height - 4 - row * rise, scale, group ? 'yes' : 'no');
      crowd.push({ score, label: group, person });
    }
  });
}

function drawKey() {
  document.querySelectorAll('[data-figure]').forEach((item, i) => {
    const svg = draw(item, 'svg', { 'aria-hidden': 'true', viewBox: '0 0 30 50' });
    drawPerson(svg, i * 3, 15, 49, 0.18, item.dataset.figure);
    item.prepend(svg);
  });
}

function placeLine(cutoff) {
  const width = $('with').clientWidth;
  if (width === 0) return;
  // The counts stay on their side of the line as long as there is room.
  const x = EDGE + cutoff * (width - 2 * EDGE);
  $('people').style.setProperty('--line', `${x}px`);
  $('people').style.setProperty('--counts', `${Math.min(Math.max(x, 130), width - 170)}px`);
}

function updateCutoff() {
  const cutoff = Number($('cutoff').value);
  const counts = countAt(TEST, cutoff);
  for (const [name, n] of Object.entries(counts)) $(name).textContent = n;
  $('cutoff-value').textContent = cutoffText(cutoff);
  $('cutoff').setAttribute('aria-valuetext', cutoffText(cutoff));
  $('cutoff-model').setAttribute('aria-pressed', cutoff === MODEL.cutoff);
  $('cutoff-half').setAttribute('aria-pressed', cutoff === 0.5);
  $('cutoff-text').textContent = `Right for ${counts.found + counts.cleared} of 231`;
  placeLine(cutoff);
  for (const { score, label, person } of crowd) {
    const yes = score >= cutoff;
    person.classList.toggle('on', yes);
    person.classList.toggle('wrong', yes !== (label === 1));
  }
  return `At ${cutoffText(cutoff)} the model misses ${counts.missed} of 81 patients with diabetes and raises ${counts.false_alarms} false alarms.`;
}

function setCutoff(value) {
  $('cutoff').value = value;
  announce(updateCutoff());
}

// ---- Start ----

buildInputs();
buildHills();
buildCrowd();
drawKey();
MEASURES.forEach((measure, i) => { make('option', '', $('measure'), measure.name).value = i; });
$('measure').value = shown;
$('measure').addEventListener('change', () => { shown = Number($('measure').value); update(); announce($('curves-text').textContent); });
document.querySelectorAll('[name=view]').forEach((radio) => radio.addEventListener('change', () => { update(); announce($('curves-text').textContent); }));
$('reset').addEventListener('click', () => { setPatient(EXAMPLE); update(); });
$('tick').style.left = `${MODEL.cutoff * 100}%`;
$('cutoff').value = MODEL.cutoff;
$('cutoff-model').textContent = `Model's ${cutoffText(MODEL.cutoff)}`;
$('cutoff').addEventListener('input', () => announce(updateCutoff()));
$('cutoff-model').addEventListener('click', () => setCutoff(MODEL.cutoff));
$('cutoff-half').addEventListener('click', () => setCutoff(0.5));

setPatient(EXAMPLE);
update();
updateCutoff();
clearTimeout(timer); // nothing to announce on arrival

// Drawings are made to the width of their box, so draw them again when it changes.
let drawnAt = $('people').clientWidth;
new ResizeObserver(() => {
  if ($('people').clientWidth === drawnAt) return;
  drawnAt = $('people').clientWidth;
  drawn = null; // no walk after a resize
  buildCrowd();
  updateCutoff();
  update();
}).observe($('people'));
