// "You vs the model": ten test patients (GAME in data.js, picked by evaluate.py), one at a time.

let turn = 0;
let answers = []; // what the player said for each woman so far: true means "with diabetes"
const queue = []; // the ten figures

const modelSaid = (row) => row.score >= MODEL.cutoff;
const recorded = (row) => row.label === 1;

// How many the player and the model have right among the women already answered.
function scores() {
  const done = GAME.slice(0, answers.length);
  return {
    you: done.filter((row, i) => answers[i] === recorded(row)).length,
    model: done.filter((row) => modelSaid(row) === recorded(row)).length,
  };
}

function showFacts(row) {
  $('facts').replaceChildren(...MEASURES.map((measure, i) => {
    const value = row.values[i];
    const middle = filledValue(MODEL, i);
    const [low, high] = MODEL.ranges[i];
    const share = (x) => `${Math.min(1, Math.max(0, (x - low) / (high - low))) * 100}%`;
    const fact = make('div', value === null ? 'fact none' : 'fact');
    const name = make('dt', '', fact, measure.name);
    const unit = measure.unit.split(',')[0];
    if (!['number', 'pedigree score'].includes(unit)) make('span', 'unit', name, ` ${unit}`);
    const number = make('dd', '', fact);
    make('strong', '', number, value === null ? 'not measured' : inWords(i, value));
    make('span', 'vh', number, `, middle of the training patients ${inWords(i, middle)}`);
    const track = make('span', 'scale', number);
    make('i', '', track).style.left = share(middle);
    if (value !== null) make('b', '', track).style.left = share(value);
    return fact;
  }));
}

function showTurn() {
  const row = GAME[turn];
  $('turn').textContent = `Woman ${turn + 1} of ${GAME.length}`;
  showScore();
  showFacts(row);
  $('card').classList.remove('over');
  $('answers').hidden = false;
  $('reveal').hidden = true;
  $('end').hidden = true;
  stepForward();
}

function showScore() {
  const { you, model } = scores();
  $('score').textContent = answers.length ? `You ${you}, model ${model}` : '';
}

function answer(saidYes) {
  if (answers.length > turn) return; // already answered
  const row = GAME[turn];
  answers.push(saidYes);
  const words = (yes) => (yes ? 'with' : 'without');
  $('record').textContent = `Recorded ${words(recorded(row))} diabetes.`;
  $('record').className = recorded(row) ? 'yes' : 'no';
  const youRight = saidYes === recorded(row);
  const modelRight = modelSaid(row) === recorded(row);
  $('verdict').textContent = `${youRight ? 'Your guess was right.' : 'Your guess was wrong.'} The model's output is ${percent(row.score)}, so it says "${modelSaid(row) ? 'diabetes' : 'no diabetes'}". ${modelRight ? 'It was right.' : 'It was wrong.'}`;
  $('answers').hidden = true;
  $('reveal').hidden = false;
  $('next').textContent = turn + 1 < GAME.length ? 'Next woman' : 'See the result';
  showScore();
  printPerson(turn);
  $('said').textContent = `${$('record').textContent} ${$('verdict').textContent} ${$('score').textContent}.`;
  $('next').focus({ preventScroll: true });
}

function next() {
  turn += 1;
  $('said').textContent = '';
  if (turn < GAME.length) showTurn();
  else showEnd();
  $('turn').focus({ preventScroll: true });
}

function showEnd() {
  const { you, model } = scores();
  $('turn').textContent = `You ${you}, model ${model}`;
  $('score').textContent = 'out of 10';
  const who = you > model ? 'You got more right than the model.' : you < model ? 'The model got more right.' : 'A draw.';
  const all = countAt(TEST, MODEL.cutoff);
  $('end-text').textContent = `${who} It is hard because the two groups overlap: women with and without a record of diabetes can have much the same eight numbers. Over all 231 test patients the model is wrong for ${all.missed + all.false_alarms}.`;
  $('card').classList.add('over');
  $('reveal').hidden = true;
  $('end').hidden = false;
  stepForward();
}

// The woman whose card is on the table takes a step forward, with the card on a string.
function stepForward() {
  queue.forEach((person, i) => person.step.classList.toggle('now', i === turn));
  const string = $('string');
  if (!string) return;
  string.classList.toggle('off', turn >= GAME.length);
  if (turn >= GAME.length) return;
  const card = $('card').getBoundingClientRect();
  const table = $('queue').getBoundingClientRect();
  const { x, head } = queue[turn];
  // Tie the string to the nearest point on the lower edge of the card.
  const to = Math.min(Math.max(x, card.left - table.left + 28), card.right - table.left - 28);
  const top = card.bottom - table.top;
  string.setAttribute('d', `M${x} ${head}C${x} ${head - 40} ${to} ${top + 50} ${to} ${top - 2}`);
}

// ---- The queue: ten women wait unprinted, and get their colour when the record is shown ----

function printPerson(i) {
  const row = GAME[i];
  queue[i].classList.replace('blank', recorded(row) ? 'yes' : 'no');
  queue[i].classList.toggle('on', modelSaid(row));
  const marks = [answers[i] === recorded(row), modelSaid(row) === recorded(row)];
  marks.forEach((right, who) => {
    const mark = queue[i].marks[who];
    mark.setAttribute('d', right ? 'M-7 0L-2 6L8 -7' : 'M-6 -6L6 6M6 -6L-6 6');
    mark.classList.add('set');
  });
}

function buildQueue() {
  const svg = $('queue');
  const width = svg.clientWidth;
  if (width === 0) return;
  const small = width < 700;
  const height = svg.clientHeight;
  svg.replaceChildren();
  queue.length = 0;

  // The crowd behind: one flat ink, a little darker than the paper, two rows deep.
  const back = small ? 0.42 : 0.86;
  const count = small ? 11 : 17;
  const feet = height - 58;
  for (let row = 0; row < 2; row++) {
    for (let k = -1; k <= count; k++) {
      const x = ((k + (row ? 0.5 : 0)) / count) * width + ((k * 37) % 11) - 5;
      drawPerson(svg, k * 3 + row * 5 + 11, x, feet - (small ? 34 : 54) + row * (small ? 16 : 26), back, `ghost row${row}`);
    }
  }

  // The ten in front, with a line for each player's marks below.
  const left = small ? 34 : 92;
  const space = (width - left - (small ? 0 : 24)) / GAME.length;
  const scale = small ? 0.46 : 0.94;
  [['you', height - 38], ['model', height - 12]].forEach(([name, y]) => {
    draw(svg, 'text', { x: 0, y: y + 5, class: 'who' }, name);
    draw(svg, 'path', { class: 'rule', d: `M${left + 6} ${y}H${width}` });
  });
  GAME.forEach((row, i) => {
    const x = left + (i + 0.5) * space;
    const n = [5, 0, 3, 1, 8, 2, 6, 4, 10, 9][i];
    const step = draw(draw(svg, 'g', { transform: `translate(${x} ${feet})` }), 'g', { class: 'step' });
    step.style.setProperty('--delay', `${i * 45}ms`);
    const person = drawPerson(step, n, 0, 0, scale, 'big blank');
    person.step = step;
    person.x = x;
    person.head = feet - [236, 236, 218, 240, 240, 236, 216, 236, 242, 224, 190][n] * scale * 1.12 - 4;
    person.marks = [height - 38, height - 12].map((y) => draw(draw(svg, 'g', { transform: `translate(${x} ${y})` }), 'path', { class: 'mark' }));
    queue.push(person);
    if (i < answers.length) printPerson(i);
  });
  draw(svg, 'path', { id: 'string' });
  stepForward();
}

function startGame() {
  turn = 0;
  answers = [];
  buildQueue();
  showTurn();
}

$('say-yes').addEventListener('click', () => answer(true));
$('say-no').addEventListener('click', () => answer(false));
$('next').addEventListener('click', next);
$('again').addEventListener('click', () => { startGame(); $('turn').focus({ preventScroll: true }); });
startGame();
$('stuck').remove();

let queueWidth = $('queue').clientWidth;
new ResizeObserver(() => {
  if ($('queue').clientWidth === queueWidth) return;
  queueWidth = $('queue').clientWidth;
  buildQueue();
}).observe($('queue'));
