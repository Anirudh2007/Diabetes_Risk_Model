// Runs docs/model.js on questions sent by the Python tests: { function name: [list of arguments, ...] }.
const fs = require('fs');
const path = require('path');
const js = require('../docs/model.js');

const docs = path.join(__dirname, '..', 'docs');
const model = JSON.parse(fs.readFileSync(path.join(docs, 'model.json')));
const test = JSON.parse(fs.readFileSync(path.join(docs, 'test_scores.json')));
const questions = JSON.parse(fs.readFileSync(0));
const answers = {};
for (const [name, calls] of Object.entries(questions)) {
  answers[name] = calls.map((args) => js[name](name === 'countAt' ? test : model, ...args));
}
console.log(JSON.stringify(answers));
