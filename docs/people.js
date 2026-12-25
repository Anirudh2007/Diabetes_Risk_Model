// Eleven drawn people for the poster. Each stands in a box 100 wide and 240 high, feet at the bottom.
// A person is a list of [ink, path]. The inks are CSS classes, so one drawing can be printed in any colour:
// limb and shoe are skin and shoes, cloth and skirt are garments, line is a seam or fold,
// stick and wheel are things.
// arm is drawn hanging down and turns around the shoulder when the hand goes up. lift is how far, in degrees.
const PEOPLE = [
  { // straight dress, bob
    parts: [
      ['hair', 'M37 21C36 7 46 1 54 3c9 1 14 9 13 19 0 6 2 12 4 15-6 3-12 2-15 0H45c-4 3-9 2-12-1 3-4 4-9 4-15Z'],
      ['limb', 'M44 160C43 184 44 204 42 226M58 160C59 184 58 204 61 226'],
      ['shoe', 'M36 226h10l1 9H29c0-5 4-6 7-9ZM56 226h10c3 4 8 4 8 9H56Z'],
      ['limb', 'M35 62C29 80 27 98 31 118'],
      ['limb', 'M50 36v14'],
      ['cloth', 'M42 48c5 4 11 4 16 0 8 2 14 6 15 13-1 15-5 27-4 40 1 22 6 44 7 63-16 5-36 5-52 0 2-20 7-41 7-62 0-14-4-27-5-41 2-7 8-11 16-13Z'],
      ['line', 'M33 104c12 3 24 3 35 0M50 106c1 18 1 36 0 58'],
      ['head', 'M40 20c0-9 5-14 12-14s11 6 11 14c0 10-5 18-12 18s-11-8-11-18Z'],
      ['hair', 'M38 23C36 9 44 2 53 4c8 1 13 8 12 18-3-5-7-8-11-10-4 5-9 9-16 11Z'],
    ],
    shoulder: [67, 60], arm: 'M67 60C73 78 76 95 74 117',
  },
  { // long shirt, trousers, top knot, hand on hip
    parts: [
      ['hair', 'M46 6C43-3 58-5 58 4c0 5-11 7-12 2Z'],
      ['skirt', 'M34 112h34c1 38 0 76 2 114H56c-2-28-3-52-5-78-2 26-4 50-6 78H31c1-38 1-76 3-114Z'],
      ['shoe', 'M31 227h14l1 8H25c0-4 4-6 6-8ZM56 227h14c4 2 8 4 8 8H56Z'],
      ['limb', 'M34 62C24 74 17 84 17 91c4 9 11 14 19 17'],
      ['sleeve', 'M34 62C24 74 17 84 17 91c2 5 5 8 9 11'],
      ['limb', 'M51 36v14'],
      ['cloth', 'M42 48c6 4 12 4 18 0 8 2 13 6 14 13-2 14-4 26-3 38l3 34c-14 4-32 4-46 0 2-12 4-23 4-34 0-13-4-25-5-38 2-7 7-11 15-13Z'],
      ['line', 'M51 54v80M58 70h9'],
      ['head', 'M41 20c0-9 4-14 11-14s12 5 12 14c0 11-6 18-12 18s-11-7-11-18Z'],
      ['hair', 'M39 22C37 9 44 3 52 3s15 6 13 19c-4-8-8-11-13-11s-9 3-13 11Z'],
    ],
    shoulder: [68, 60], arm: 'M68 60C75 76 79 94 77 116', sleeve: 'M68 60C75 76 78 90 78 102',
  },
  { // older woman, cardigan, long skirt, stick
    parts: [
      ['limb', 'M46 196v30M59 196v30'],
      ['shoe', 'M39 226h11v9H33c0-5 3-6 6-9ZM54 226h11c4 3 7 4 7 9H54Z'],
      ['skirt', 'M34 120c12 4 24 4 36 0 4 26 7 52 8 78-17 5-35 5-51 0 1-27 4-53 7-78Z'],
      ['line', 'M43 134c-1 20-3 42-4 64M61 134c1 20 3 42 5 64'],
      ['stick', 'M13 122c-1-10 13-11 13-1v115'],
      ['limb', 'M35 74C27 88 23 102 25 118'],
      ['sleeve', 'M35 74C28 87 25 96 25 106'],
      ['limb', 'M51 48v14'],
      ['cloth', 'M40 60c7 5 15 5 22 0 8 3 13 8 13 15-1 16-3 32-2 50-14 5-30 5-43 0 2-17 1-33-2-49 0-8 4-13 12-16Z'],
      ['line', 'M51 66v61M36 108h9M58 108h9'],
      ['head', 'M39 33c0-9 5-14 12-14s12 5 12 14c0 11-6 17-12 17s-12-6-12-17Z'],
      ['hair', 'M37 35c-5-12 3-20 14-20 12 0 19 8 14 21 7 0 8 9 1 10-3-5-3-10-5-15-7-1-13-3-17-6-2 4-4 7-7 10Z'],
    ],
    shoulder: [70, 74], arm: 'M70 74C76 90 78 106 75 126', sleeve: 'M70 74C76 90 77 104 76 114',
  },
  { // fuller figure, tunic, wide trousers, short curls
    parts: [
      ['skirt', 'M28 124h46c4 34 5 68 6 102H56c-1-24-3-44-5-64-2 20-4 40-6 64H21c1-34 3-68 7-102Z'],
      ['shoe', 'M23 227h20l1 8H17c0-4 3-6 6-8ZM57 227h20c4 2 7 4 7 8H57Z'],
      ['limb', 'M27 66C16 84 13 102 17 122'],
      ['sleeve', 'M27 66C18 80 15 90 15 100'],
      ['limb', 'M51 36v14'],
      ['cloth', 'M40 48c7 5 15 5 22 0 11 2 19 8 20 17-2 12-4 22-2 32 2 16 5 30 5 44-21 6-47 6-68 0 0-15 4-29 6-44 1-10-2-21-3-32 1-9 9-15 20-17Z'],
      ['line', 'M41 50c3 12 17 12 20 0M24 128c18 5 36 5 54 0'],
      ['head', 'M39 21c0-9 5-14 12-14s13 5 13 14c0 11-6 18-13 18s-12-7-12-18Z'],
      ['hair', 'M38 27c-7-1-8-9-3-12-2-8 6-13 12-11 4-6 14-5 16 1 8 0 11 8 7 13 3 5-1 10-5 9 0-5-2-9-5-11-5 2-10 1-14-1-4 3-7 7-8 12Z'],
    ],
    shoulder: [76, 66], arm: 'M76 66C86 82 90 100 86 122', sleeve: 'M76 66C84 79 88 90 88 100',
  },
  { // tall, long open coat, long hair
    parts: [
      ['hair', 'M36 18C35 2 47-5 56-3c11 1 15 11 14 22 0 14 5 26 3 39-6 4-11 2-14-3H45c-4 6-9 6-14 2-1-14 5-26 5-39Z'],
      ['limb', 'M45 176C44 194 45 210 43 226M58 176C59 194 58 210 60 226'],
      ['shoe', 'M36 220h13v15H32c0-6 3-9 4-15ZM54 220h13c1 6 6 9 6 15H54Z'],
      ['limb', 'M34 58C27 78 25 98 27 118'],
      ['sleeve', 'M34 58C28 76 26 92 26 104'],
      ['limb', 'M52 30v14'],
      ['skirt', 'M44 44h16l3 134H40Z'],
      ['cloth', 'M43 42c-9 2-15 6-16 14 2 16 6 30 5 44-1 28-7 56-9 84 7 3 14 4 21 4 2-48 3-96-1-146ZM61 42c9 2 15 6 16 14-2 16-6 30-5 44 1 28 7 56 9 84-7 3-14 4-21 4-2-48-3-96 1-146Z'],
      ['line', 'M29 118l10 2M65 120l10-2'],
      ['head', 'M41 14C41 5 46 0 53 0s12 5 12 14c0 11-6 18-12 18s-12-7-12-18Z'],
      ['hair', 'M39 18C36 3 45-4 54-3c9 0 14 8 13 21-4-4-7-8-8-13-5 7-12 11-20 13Z'],
    ],
    shoulder: [70, 56], arm: 'M70 56C77 74 79 94 77 116', sleeve: 'M70 56C77 74 78 92 78 104',
  },
  { // mid-step, A-line skirt, ponytail
    parts: [
      ['hair', 'M38 12C25 8 19 20 23 33c1 7-2 11-6 13 9 3 16-3 16-12 0-8 3-12 8-13Z'],
      ['limb', 'M44 156C38 178 34 200 26 220M60 156C64 176 63 200 68 224'],
      ['shoe', 'M21 214l11 5-3 8c-4 4-9 6-14 9-3-1-5-4-3-6 4-4 7-9 9-16ZM62 225h11c4 3 9 4 9 10H61Z'],
      ['limb', 'M36 62C28 76 20 88 14 102'],
      ['limb', 'M50 36v14'],
      ['skirt', 'M36 98c10 3 20 3 30 0 7 20 14 40 17 60-20 7-43 7-62 0 4-20 9-40 15-60Z'],
      ['line', 'M44 108c-3 18-6 36-9 54M58 108c4 18 7 36 10 54'],
      ['cloth', 'M41 48c6 4 12 4 18 0 8 2 13 6 14 13-3 13-6 26-6 41-11 4-21 4-32 0 1-14-3-27-7-40 1-8 5-12 13-14Z'],
      ['line', 'M36 94c10 3 20 3 30 0'],
      ['head', 'M40 20c0-9 5-14 12-14s12 5 12 14c0 11-6 18-12 18s-12-7-12-18Z'],
      ['hair', 'M37 23C34 9 43 2 52 3c8 0 14 6 13 15-8 0-14-2-18-5-2 5-5 8-10 10Z'],
    ],
    shoulder: [67, 60], arm: 'M67 60C74 74 82 86 88 99', lift: -128,
  },
  { // short, round, pocket dress, bag on the shoulder
    parts: [
      ['hair', 'M34 45c-3-14 5-23 17-23s20 9 17 24c1 6 2 9 4 12-7 4-13 1-15-3H45c-3 5-9 6-15 3 2-4 4-8 4-13Z'],
      ['limb', 'M42 184v42M61 184v42'],
      ['shoe', 'M35 226h12v9H28c0-5 4-6 7-9ZM56 226h12c4 3 7 4 7 9H56Z'],
      ['limb', 'M29 84C19 98 16 114 19 134'],
      ['limb', 'M51 56v14'],
      ['cloth', 'M41 68c6 5 14 5 20 0 11 2 18 8 19 17-3 11-4 20-1 30 5 24 9 48 9 72-22 7-51 7-74 0 1-25 5-48 10-72 2-10 1-20-2-30 1-9 8-15 19-17Z'],
      ['line', 'M29 140c5 4 10 4 14 0M59 140c5 4 10 4 14 0M26 118c17 4 34 4 50 0'],
      ['stick', 'M66 70C54 90 40 106 26 118'],
      ['shoe', 'M12 118h27l3 32H9Z'],
      ['head', 'M39 41c0-9 5-14 12-14s13 5 13 14c0 11-6 17-13 17s-12-6-12-17Z'],
      ['hair', 'M36 44c-3-13 5-21 15-21s19 7 16 21c-5-3-9-6-11-11-5 6-12 10-20 11Z'],
    ],
    shoulder: [75, 84], arm: 'M75 84C85 98 88 114 85 134',
  },
  { // T-shirt, jeans, short hair, weight on one leg
    parts: [
      ['skirt', 'M35 108h33c4 16 4 30 3 46-1 24 1 48 1 72H58c0-24-3-46-6-68-3 24-8 46-14 68H24c4-24 9-46 11-70 1-16-1-32 0-48Z'],
      ['shoe', 'M24 227h14l1 8H18c0-4 4-6 6-8ZM58 227h14c4 2 8 4 8 8H58Z'],
      ['limb', 'M33 74C26 88 25 100 34 114'],
      ['limb', 'M51 36v14'],
      ['cloth', 'M42 48c6 4 12 4 18 0 9 2 16 6 19 14l4 18-13 4-2-8c0 12 0 24 2 36-13 4-25 4-37 0 2-12 2-24 1-36l-3 8-12-5 5-17c3-8 9-12 18-14Z'],
      ['line', 'M43 50c3 7 13 7 16 0M35 120h33'],
      ['head', 'M41 20c0-9 5-14 12-14s11 5 11 14c0 11-5 18-11 18s-12-7-12-18Z'],
      ['hair', 'M39 24C35 12 41 2 52 2c10 0 16 5 13 13-6 1-12 0-16-2-3 3-4 7-4 11Z'],
    ],
    shoulder: [75, 74], arm: 'M75 74C80 88 81 102 78 118',
  },
  { // dungarees, big round hair
    parts: [
      ['hair', 'M27 20C23 7 33-4 45-4c8-4 20-2 25 5 9 5 10 17 5 24-1 9-10 14-18 12-5 3-12 3-17 0-8 1-15-8-13-17Z'],
      ['limb', 'M33 64C25 80 23 98 26 116'],
      ['limb', 'M51 36v14'],
      ['skirt', 'M42 48c6 4 12 4 18 0 8 2 14 6 15 13l-6 16H33l-6-16c2-7 8-11 15-13Z'],
      ['cloth', 'M39 72c8 2 16 2 24 0l3 26c5 8 6 18 6 30 1 32 0 64 1 98H57c-1-28-4-54-6-80-2 26-4 52-6 80H29c1-34 0-66 1-98 0-12 1-22 6-30Z'],
      ['cloth', 'M38 49l5 2 0 22-5-1ZM64 49l-5 2 0 22 5-1Z'],
      ['line', 'M44 82h14v10H44ZM36 100c10 3 20 3 30 0'],
      ['shoe', 'M29 227h16l1 8H23c0-4 4-6 6-8ZM57 227h16c4 2 7 4 7 8H57Z'],
      ['head', 'M40 21c0-9 5-14 11-14s12 5 12 14c0 11-6 17-12 17s-11-6-11-17Z'],
      ['hair', 'M37 21C34 9 41 3 51 3s17 6 14 18c-3-5-6-7-9-7-6 2-13 2-19 7Z'],
    ],
    shoulder: [69, 62], arm: 'M69 62C76 78 79 96 76 116',
  },
  { // long skirt, wrap over the shoulders, low bun
    parts: [
      ['hair', 'M35 34c-9-3-9 11-1 12 7 1 9-9 1-12Z'],
      ['shoe', 'M36 224h12v11H31c0-5 3-6 5-11ZM56 224h12c2 5 5 6 5 11H56Z'],
      ['skirt', 'M37 108c10 3 20 3 30 0 7 38 12 76 13 114-19 7-41 7-58 0 2-38 8-76 15-114Z'],
      ['line', 'M44 122c-3 32-6 66-8 102M54 124v102M62 122c3 32 5 66 6 102'],
      ['limb', 'M51 42v14'],
      ['cloth', 'M42 54c6 4 12 4 18 0 11 4 18 12 21 24 2 10 1 20-2 30-6-2-11-5-15-9-8 9-19 15-33 18-6-9-9-19-8-31 1-16 8-27 19-32Z'],
      ['line', 'M60 56c-2 18 0 32 4 43M31 117l-2 8M38 115l-1 9M45 112l0 8'],
      ['head', 'M40 28c0-9 5-14 12-14s12 5 12 14c0 11-6 17-12 17s-12-6-12-17Z'],
      ['hair', 'M38 33c-4-13 3-22 14-22 9 0 15 6 14 15-7 0-13-2-17-5-3 5-6 9-11 12Z'],
    ],
    shoulder: [71, 74], arm: 'M71 74C80 86 84 100 82 118',
  },
  { // sitting in a wheelchair
    parts: [
      ['stick', 'M22 120h9l5 66h34l6 34h12M30 122l-2 58'],
      ['skirt', 'M35 150h34c8 0 12 5 12 12l3 44H70l-3-30H36c-6 0-8-24-1-26Z'],
      ['shoe', 'M69 208h15c4 3 9 4 9 10H68Z'],
      ['limb', 'M35 104C29 118 28 130 33 142l12 6'],
      ['limb', 'M52 78v14'],
      ['cloth', 'M43 90c6 4 12 4 18 0 8 2 13 6 14 13-3 16-5 32-4 51-13 3-26 3-38 0 1-18 0-35-4-51 1-7 7-11 14-13Z'],
      ['line', 'M44 92c3 8 13 8 16 0M34 142c12 3 24 3 36 0'],
      ['wheel', 'M42 174a30 30 0 1 0 .1 0ZM42 200a4 4 0 1 0 .1 0ZM42 176v24M42 208v24M14 204h24M46 204h24M22 184l17 17M45 207l17 17M62 184l-17 17M39 207l-17 17'],
      ['wheel', 'M82 222a7 7 0 1 0 .1 0Z'],
      ['head', 'M41 62c0-9 5-14 12-14s11 6 11 14c0 10-5 18-12 18s-11-8-11-18Z'],
      ['hair', 'M38 72c-3-14 3-28 15-28s18 8 14 20c-5-2-9-6-12-10-3 6-8 9-13 11 0 4-2 6-4 7Z'],
    ],
    shoulder: [69, 102], arm: 'M69 102C76 114 80 126 78 142',
  },
];

const SVG = 'http://www.w3.org/2000/svg';

function svgPart(parent, tag, attributes) {
  const el = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) el.setAttribute(key, value);
  parent.append(el);
  return el;
}

// A sleeve is a thick line with a thin gap around it, so it is drawn twice.
function drawSleeve(parent, d) {
  svgPart(parent, 'path', { class: 'sleeve gap', d });
  svgPart(parent, 'path', { class: 'sleeve', d });
}

// Draws person number n into an SVG and returns the group. Feet stand on (x, y), scale 1 is 240 high.
function drawPerson(svg, n, x, y, scale, className) {
  const { parts, shoulder, arm, sleeve, lift = -150 } = PEOPLE[n % PEOPLE.length];
  const person = svgPart(svg, 'g', { class: `person ${className}`, transform: `translate(${x} ${y}) scale(${scale}) translate(-50 -236)` });
  const raised = svgPart(person, 'g', { class: 'arm' });
  raised.style.transformOrigin = `${shoulder[0]}px ${shoulder[1]}px`;
  raised.style.setProperty('--lift', `${lift}deg`);
  const [handX, handY] = arm.match(/[\d.]+/g).slice(-2).map(Number);
  svgPart(raised, 'path', { class: 'limb', d: arm });
  svgPart(raised, 'path', { class: 'thumb', d: `M${handX - 1} ${handY - 3}l-6 7` });
  if (sleeve) drawSleeve(raised, sleeve);
  for (const [ink, d] of parts) {
    if (ink === 'sleeve') drawSleeve(person, d);
    else svgPart(person, 'path', { class: ink, d });
  }
  return person;
}
