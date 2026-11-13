// Builds the Multi-LLL 2026 talk deck: Beyond Accuracy (Punglia et al.).
//
// Every chart value comes from deck_data.json, which prep_data.py derives from the public release.
// Run from the repo root (see talk/build/README.md):
//   NODE_PATH=talk/build/node_modules PPTX_SKILL=<pptx skill dir> node talk/build/build_deck.js
'use strict';
const fs = require('fs');
const path = require('path');
const pptxgen = require('pptxgenjs');
const { applyTheme } = require(path.join(process.env.PPTX_SKILL, 'scripts', 'apply_theme.js'));

const D = JSON.parse(fs.readFileSync(path.join(__dirname, 'deck_data.json'), 'utf8'));
const OUT = process.argv[2] || path.join(__dirname, '..',
  process.env.PUBLIC === '1' ? 'BeyondAccuracy_MultiLLL2026_slides.pptx'
    : process.env.PRESENTING === '1' ? 'BeyondAccuracy_MultiLLL2026_talk_PRESENTING.pptx' : 'BeyondAccuracy_MultiLLL2026_talk.pptx');
const STYLES_OUT = path.join(__dirname, 'chart_styles.json');
// Backup slides are left out of the submitted deck; WITH_BACKUP=1 builds a Q&A copy that has them.
const WITH_BACKUP = process.env.WITH_BACKUP === '1';
// The old takeaway and scope slides are set aside (the deck now ends on limitations and future
// directions); WITH_RESULTS=1 puts them back.
const WITH_RESULTS = process.env.WITH_RESULTS === '1';
// PRESENTING=1 builds the copy used live in Presenter View: the same slides, but notes lead with the
// script (one blank line between paragraphs) and keep only a short time cue and the Q&A bullets.
// Sources, figure-rights and drafting remarks are left out. It is written to its own file by default.
const PRESENTING = process.env.PRESENTING === '1';
// PUBLIC=1 builds the copy given to the organizers for the public website: the same slides, with each
// slide's notes reduced to the spoken script. No time cues, Q&A prep, sources or drafting remarks.
const PUBLIC = process.env.PUBLIC === '1';

// ---------------------------------------------------------------- theme and palette
// Data colors follow the paper's figures (Okabe-Ito): Mean-SVD blue, DiffPCA vermilion,
// joint accuracy green, accuracy amber. Language fidelity takes violet.
const THEME = {
  name: 'Beyond Accuracy (sage)',
  headFontFace: 'Cambria',
  bodyFontFace: 'Calibri',
  colors: {
    dk1: '1F2A24', lt1: 'FFFFFF', dk2: '22382B', lt2: 'EEF3EE',
    accent1: '0072B2', accent2: 'D55E00', accent3: '009E73', accent4: 'E69F00',
    accent5: '7B5EA7', accent6: '56B4E9', hlink: '0072B2', folHlink: '7B5EA7',
  },
};
const HX = {
  ink: '1F2A24', navy: '22382B', panel: 'EEF3EE', muted: '5A695F', grid: 'E1E7E1', axis: 'B6C3B8',
  slate: '557A5F', pale: 'C8D4CA', dark: '3E5A47', blue: '0072B2', verm: 'D55E00', green: '009E73',
  amber: 'E69F00', violet: '7B5EA7', sky: '56B4E9', sw: 'CC79A7', bn: '8C6D46', white: 'FFFFFF',
  retr: '2B4535', pt: '98A69C', tBlue: 'E3EDE5', tGreen: 'DCEFE2', tAmber: 'FCF0D9', tViolet: 'ECE7F4',
  tVerm: 'F9E4D8', tSky: 'E2F1FA', tSw: 'F6E6EF', tBn: 'F1EAE1', onDark: 'DCE6DE', onDarkMuted: 'A3B8A9',
};

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE'; // 13.333 x 7.5 in
pres.title = 'Beyond Accuracy: What Language-Subspace Interventions Capture, Remove, and Improve';
pres.author = 'Shaanil Punglia';
pres.subject = (PUBLIC ? 'Slides' : 'Talk draft') + ', Multi-LLL 2026 (AACL-IJCNLP 2026 workshop), 9 November 2026';
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const S = {
  ink: C.text1, navy: C.text2, white: C.background1, panel: C.background2,
  blue: C.accent1, verm: C.accent2, green: C.accent3, amber: C.accent4, violet: C.accent5, sky: C.accent6,
};
const BODY = THEME.bodyFontFace;
const HEAD = THEME.headFontFace;

// ---------------------------------------------------------------- layouts
const FOOTER = 'Punglia et al.  ·  Beyond Accuracy: What Language-Subspace Interventions Capture, Remove, and Improve  ·  AACL-IJCNLP Multi-LLL 2026';
function contentLayout(title, footer) {
  pres.defineSlideMaster({
    title,
    background: { color: HX.white },
    margin: [0.5, 0.6, 0.5, 0.6],
    objects: [
      { placeholder: { options: { name: 'kicker', type: 'body', x: 0.6, y: 0.3, w: 9.5, h: 0.32, fontFace: BODY, fontSize: 13, bold: true, color: HX.slate, charSpacing: 1.5, margin: 0, valign: 'middle' }, text: '' } },
      { placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 0.64, w: 12.1, h: 0.74, fontFace: HEAD, fontSize: 30, bold: true, color: HX.ink, margin: 0, valign: 'middle', align: 'left' }, text: '' } },
      { text: { text: footer, options: { x: 0.6, y: 7.06, w: 11.4, h: 0.28, fontFace: BODY, fontSize: 10, color: HX.muted, margin: 0, valign: 'middle' } } },
    ],
    slideNumber: { x: 12.15, y: 7.06, w: 0.55, h: 0.28, fontFace: BODY, fontSize: 10, color: HX.muted, align: 'right' },
  });
}
contentLayout('CONTENT', FOOTER);
if (WITH_BACKUP) contentLayout('BACKUP', 'Backup  ·  ' + FOOTER);
pres.defineSlideMaster({
  title: 'DARK_TITLE',
  background: { color: HX.navy },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 1.0, w: 8.6, h: 1.05, fontFace: HEAD, fontSize: 56, bold: true, color: HX.white, margin: 0, valign: 'middle', align: 'left' }, text: '' } },
    { placeholder: { options: { name: 'subtitle', type: 'body', x: 0.8, y: 2.15, w: 8.2, h: 1.2, fontFace: HEAD, fontSize: 26, color: HX.onDark, margin: 0, valign: 'top', align: 'left' }, text: '' } },
  ],
});
pres.defineSlideMaster({
  title: 'DARK_CLOSE',
  background: { color: HX.navy },
  objects: [
    { placeholder: { options: { name: 'title', type: 'title', x: 0.8, y: 1.5, w: 11.7, h: 1.1, fontFace: HEAD, fontSize: 54, bold: true, color: HX.white, margin: 0, valign: 'middle', align: 'left' }, text: '' } },
  ],
  slideNumber: { x: 12.15, y: 7.06, w: 0.55, h: 0.28, fontFace: BODY, fontSize: 10, color: HX.onDarkMuted, align: 'right' },
});

// ---------------------------------------------------------------- helpers
const r1 = (v) => Math.round(v * 10) / 10;
const r2 = (v) => Math.round(v * 100) / 100;
const sgn = (v, d = 2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const LANG = { bn: 'Bengali', de: 'German', en: 'English', es: 'Spanish', fr: 'French', ja: 'Japanese', ru: 'Russian', sw: 'Swahili', te: 'Telugu', th: 'Thai', zh: 'Chinese' };
const LOW = new Set(['bn', 'sw', 'te', 'th']);

function txt(slide, text, o) {
  slide.addText(text, Object.assign({ isTextBox: true, margin: 0, fontFace: BODY, fontSize: 16, color: HX.ink, valign: 'top' }, o));
}
function rbox(slide, o) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, Object.assign({ rectRadius: 0.1, line: { type: 'none' } }, o));
}
function dot(slide, cx, cy, r, color, o) {
  slide.addShape(pres.shapes.OVAL, Object.assign({ x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color }, line: { type: 'none' } }, o));
}
// A straight line from (x1,y1) to (x2,y2); arrowhead at the end unless head === false.
function arrow(slide, x1, y1, x2, y2, color, width, o = {}) {
  const line = { color, width, endArrowType: o.head === false ? undefined : 'triangle' };
  if (o.dash) line.dashType = o.dash;
  slide.addShape(pres.shapes.LINE, {
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1), h: Math.abs(y2 - y1),
    flipH: x2 < x1, flipV: y2 < y1, line, objectName: o.name,
  });
}
function numBadge(slide, n, cx, cy, r, fill, o = {}) {
  slide.addText(String(n), {
    shape: pres.shapes.OVAL, x: cx - r, y: cy - r, w: 2 * r, h: 2 * r, fill: { color: fill }, line: { type: 'none' },
    fontFace: BODY, fontSize: o.fontSize || 18, bold: true, color: o.color || HX.white, align: 'center', valign: 'middle', margin: 0,
  });
}
function langTag(slide, code, x, y, color) {
  slide.addText(code, {
    shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.06, x, y, w: 0.56, h: 0.34, fill: { color }, line: { type: 'none' },
    fontFace: BODY, fontSize: 13, bold: true, color: HX.white, align: 'center', valign: 'middle', margin: 0,
  });
}
function chartBase() {
  return {
    catAxisLabelColor: HX.muted, valAxisLabelColor: HX.muted, catAxisLabelFontSize: 13, valAxisLabelFontSize: 13,
    catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt', dataLabelFontFace: '+mn-lt',
    legendFontFace: '+mn-lt', titleFontFace: '+mn-lt',
    valGridLine: { color: HX.grid, size: 0.75 }, catGridLine: { style: 'none' },
    catAxisLineColor: HX.axis, valAxisLineShow: false, showLegend: false,
    shadow: { type: 'none' },
  };
}
// Map a data value to slide inches, for a chart drawn with a manual plot-area `layout`.
function plotMap(box, layout, xr, yr) {
  const px = box.x + layout.x * box.w, pw = layout.w * box.w;
  const py = box.y + layout.y * box.h, ph = layout.h * box.h;
  return {
    X: (v) => px + ((v - xr[0]) / (xr[1] - xr[0])) * pw,
    Y: (v) => py + ((yr[1] - v) / (yr[1] - yr[0])) * ph,
    px, py, pw, ph,
  };
}
const CHART_STYLES = {};
// Typeset equations (make_equations.py): placed at natural size, so every equation is 18 pt.
const EQ = JSON.parse(fs.readFileSync(path.join(__dirname, 'eq', 'manifest.json'), 'utf8'));
function eq(slide, key, x, yMid) {
  const e = EQ[key];
  slide.addImage({ path: path.join(__dirname, 'eq', e.file), x, y: yMid - e.h / 2, w: e.w, h: e.h, altText: 'Equation (LaTeX): ' + e.latex, objectName: 'eq_' + key });
  return e;
}
// Gloss text with *x* marking a variable, set in italics to match the typeset math.
function mt(str) { return str.split('*').map((t, i) => ({ text: t, options: i % 2 ? { italic: true } : {} })).filter((r) => r.text); }
// One derivation row: step number, equation, plain-English gloss on the right.
function derivStep(slide, n, key, yMid, gloss) {
  txt(slide, String(n), { x: 0.72, y: yMid - 0.2, w: 0.3, h: 0.4, fontSize: 15, bold: true, color: HX.muted, align: 'center', valign: 'middle' });
  eq(slide, key, 1.15, yMid);
  txt(slide, mt(gloss), { x: 8.4, y: yMid - 0.27, w: 4.3, h: 0.54, fontSize: 14, color: HX.ink, valign: 'middle' });
}
function derivStage(slide, text, y) {
  txt(slide, mt(text).map((r) => ({ text: r.text, options: {} })), { x: 0.85, y, w: 7.1, h: 0.3, fontSize: 13, italic: true, bold: true, color: HX.slate, valign: 'middle' });
}
function derivGoal(slide, key, gloss) {
  rbox(slide, { x: 0.6, y: 1.5, w: 12.1, h: 0.85, fill: { color: HX.tGreen } });
  txt(slide, 'GOAL', { x: 0.8, y: 1.5, w: 0.8, h: 0.85, fontSize: 12, bold: true, color: HX.slate, charSpacing: 1, valign: 'middle' });
  eq(slide, key, 1.75, 1.925);
  txt(slide, mt(gloss), { x: 8.4, y: 1.5, w: 4.2, h: 0.85, fontSize: 14, color: HX.ink, valign: 'middle' });
}

// "a^{b}" / "a_{b}" -> text runs with superscript / subscript, for formulas set as slide text
function supRuns(str) {
  const out = [];
  const re = /([\^_])\{([^}]*)\}/g;
  let last = 0, m;
  while ((m = re.exec(str))) {
    if (m.index > last) out.push({ text: str.slice(last, m.index), options: {} });
    out.push({ text: m[2], options: m[1] === '^' ? { superscript: true } : { subscript: true } });
    last = re.lastIndex;
  }
  if (last < str.length) out.push({ text: str.slice(last), options: {} });
  return out;
}

// ---------------------------------------------------------------- speaker notes
let clock = 0;
const TIMING = [];
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;
function notes(slide, label, n) {
  let t;
  if (n.secs) {
    clock += n.secs;
    const words = n.say.split(/\s+/).filter(Boolean).length;
    TIMING.push({ label, secs: n.secs, words });
    if (PUBLIC) { slide.addNotes(n.say.trim().replace(/\n+/g, '\n\n')); return; }
    if (PRESENTING) {
      let p = `[ ${mmss(n.secs)} on this slide  ·  finish by ${mmss(clock)} ]\n\n${n.say.trim().replace(/\n+/g, '\n\n')}`;
      if (n.ask) p += `\n\n\n— IF ASKED —\n${n.ask.trim()}`;
      slide.addNotes(p);
      return;
    }
    t = `TIME: ${mmss(n.secs)} on this slide  |  ends at ${mmss(clock)}  |  ${words} words = ~${Math.round(words / 2.33)} s of speech at 140 wpm; the rest of the budget is pauses and pointing\n\n`;
  } else {
    t = 'BACKUP: untimed, for Q&A only.\n\n';
  }
  t += `SAY:\n${n.say.trim()}`;
  if (n.ask) t += `\n\nIF ASKED (Q&A, not timed):\n${n.ask.trim()}`;
  if (n.extra) t += `\n\n${n.extra.trim()}`;
  if (n.src) t += `\n\nSOURCES:\n${n.src.trim()}`;
  slide.addNotes(t);
}

// ---------------------------------------------------------------- shared numbers
const G = D.grid.all11;
const CLEAN = G.clean;
const ACC_BEST = G.e9_alg1_proj_r10_d050;
const JOINT_BEST = G.e9_alg1_proj_r1_d100;
const LOW_JOINT = D.grid.low.e9_alg1_proj_r1_d100;
const arms = Object.entries(G).filter(([k]) => k !== 'clean');
const nAccUp = arms.filter(([, v]) => v.dA > 0).length;
const jointUp = arms.filter(([, v]) => v.dJ > 0).map(([, v]) => v.dJ).sort((a, b) => b - a);
const holmP = JOINT_BEST.dJ_p_holm.toFixed(3);
if (arms.length !== 37 || nAccUp !== 12 || jointUp.length !== 3) throw new Error('grid counts changed: re-read the slides');

// ================================================================= 1. TITLE
pres.addSection({ title: 'Opening' });
let s = pres.addSlide({ masterName: 'DARK_TITLE', sectionTitle: 'Opening' });
s.addText('Beyond Accuracy', { placeholder: 'title' });
s.addText('What Language-Subspace Interventions Capture, Remove, and Improve', { placeholder: 'subtitle' });
// Authors and affiliations exactly as on the arXiv first page (arXiv:2611.05278v2): Rathore is marked 2,1.
{
  const sup = (t) => ({ text: t, options: { superscript: true } });
  const sep = { text: '  ·  ', options: {} };
  const au = (name, mark, last) => [{ text: name, options: {} }, sup(mark), ...(last ? [] : [sep])];
  txt(s, [
    ...au('Shaanil Punglia', '1'), ...au('Dadhichi Telwadkar', '1'), ...au('Vaibhav Rathore', '2,1'),
    ...au('Siddharth Sureka', '1'), ...au('Neha Bhargava', '1', true),
  ], { x: 0.8, y: 3.8, w: 11.8, h: 0.45, fontSize: 19, color: HX.white });
  txt(s, [sup('1'), { text: 'Motilal Oswal Financial Services, India     ', options: {} }, sup('2'), { text: 'Indian Institute of Technology Bombay, India', options: {} }],
    { x: 0.8, y: 4.25, w: 11.8, h: 0.4, fontSize: 15, color: HX.onDark });
}
txt(s, 'Multi-LLL 2026 workshop  ·  9 November 2026', { x: 0.8, y: 4.75, w: 11.8, h: 0.4, fontSize: 16, color: HX.onDark });
// conference logo (2026.aaclnet.org): black and red on transparent, so it sits on a white panel
rbox(s, { x: 0.8, y: 5.4, w: 5.0, h: 1.35, fill: { color: HX.white }, objectName: 'logo_panel' });
s.addImage({ path: path.join(__dirname, '..', 'assets', 'aacl-ijcnlp-2026-logo.png'), x: 1.05, y: 5.528, w: 4.5, h: 1.091, altText: 'AACL-IJCNLP 2026, Hengqin, China; AFNLP', objectName: 'logo_aacl_ijcnlp_2026' });
txt(s, 'Code and released results: github.com/pungyman/BeyondAccuracy', { x: 6.2, y: 5.4, w: 6.5, h: 1.35, fontSize: 15, color: HX.onDarkMuted, valign: 'middle' });
{ // decorative motif: three language clouds and the line a subspace would draw through them
  const clusters = [[10.05, 2.95, HX.sky], [11.35, 1.75, HX.sw], [12.15, 3.05, HX.amber]];
  const offs = [[0, 0], [0.28, 0.12], [-0.22, 0.2], [0.12, -0.26], [-0.18, -0.16], [0.3, -0.12]];
  arrow(s, 9.55, 3.6, 12.75, 1.25, HX.onDarkMuted, 1.5, { head: false, dash: 'dash' });
  for (const [cx, cy, col] of clusters) for (const [dx, dy] of offs) dot(s, cx + dx, cy + dy, 0.075, col, { fill: { color: col, transparency: 15 } });
}
notes(s, '1 Title', {
  secs: 15,
  say: `Good afternoon. I'm Shaanil Punglia, and this is joint work with Dadhichi Telwadkar, Vaibhav Rathore, Siddharth Sureka and Neha Bhargava. Our title is a hint: accuracy alone was not enough.`,
  extra: `SETUP: 17 min talk + 2 min Q&A (Paper Session 2, 16:40-17:00 Beijing time, Room MR8M). Notes are budgeted to 16:00, which leaves a minute of slack.`,
});

// ================================================================= 2. THE QUESTION
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Opening' });
s.addText('MOTIVATION', { placeholder: 'kicker' });
s.addText('Better multilingual reasoning, without new weights?', { placeholder: 'title' });
{
  const order = Object.entries(D.motivation.langs).sort((a, b) => b[1].acc - a[1].acc);
  s.addChart(pres.charts.BAR, [{ name: 'MGSM accuracy (%)', labels: order.map(([k]) => LANG[k]), values: order.map(([, v]) => r1(v.acc)) }], Object.assign(chartBase(), {
    x: 0.6, y: 1.55, w: 7.3, h: 4.75, objectName: 'chart_motivation',
    barDir: 'bar', catAxisOrientation: 'maxMin', barGapWidthPct: 38,
    chartColors: order.map(([k]) => (LOW.has(k) ? HX.dark : HX.pale)),
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisHidden: true, valGridLine: { style: 'none' },
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 15, catAxisLineShow: false,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.0', dataLabelFontSize: 14, dataLabelColor: HX.ink,
  }));
  s.addShape(pres.shapes.RECTANGLE, { x: 0.75, y: 6.42, w: 0.2, h: 0.2, fill: { color: HX.dark }, line: { type: 'none' } });
  txt(s, 'Lower-resource pool used by Zhao et al.: Bengali, Swahili, Telugu, Thai', { x: 1.05, y: 6.38, w: 6.9, h: 0.3, fontSize: 13, color: HX.ink, valign: 'middle' });
  txt(s, 'Qwen2.5-7B-Instruct · MGSM, 250 problems per language · native 8-shot prompt · greedy · 1,024-token cap', { x: 0.75, y: 6.7, w: 7.6, h: 0.28, fontSize: 11, color: HX.muted });

  const en = D.motivation.langs.en.acc, sw = D.motivation.langs.sw.acc;
  txt(s, en.toFixed(1) + '%', { x: 8.55, y: 1.65, w: 2.5, h: 0.95, fontFace: HEAD, fontSize: 54, bold: true, color: HX.ink, valign: 'middle' });
  txt(s, 'English', { x: 11.1, y: 1.65, w: 1.6, h: 0.95, fontSize: 20, color: HX.muted, valign: 'middle' });
  txt(s, sw.toFixed(1) + '%', { x: 8.55, y: 2.65, w: 2.5, h: 0.95, fontFace: HEAD, fontSize: 54, bold: true, color: HX.dark, valign: 'middle' });
  txt(s, 'Swahili', { x: 11.1, y: 2.65, w: 1.6, h: 0.95, fontSize: 20, color: HX.muted, valign: 'middle' });
  txt(s, 'Same problems, same model.\nOnly the language changes.', { x: 8.55, y: 3.7, w: 4.2, h: 0.7, fontSize: 17, color: HX.muted });
  rbox(s, { x: 8.55, y: 4.6, w: 4.15, h: 1.9, fill: { color: HX.panel } });
  txt(s, 'Could an edit to activations at inference time, with no weight changes, close part of this gap?', { x: 8.8, y: 4.78, w: 3.7, h: 1.55, fontFace: HEAD, fontSize: 19, italic: true, color: HX.ink, valign: 'middle' });
}
notes(s, '2 The question', {
  secs: 40,
  say: `Here is the question behind this work. Can we make a multilingual model reason better without fine-tuning it, without changing a single weight?
Why it matters: this is Qwen2.5-7B on MGSM, the same 250 math problems in eleven languages. English scores 89 percent. Swahili scores 21. Same problems, same model; only the language changes. The dark bars are the lower-resource languages the prior work targets.
Fine-tuning for every language costs data and compute. So could a cheap edit to activations, at inference time, close part of this gap?`,
  ask: `- Telugu: 21.6% of its responses hit the 1,024-token cap even here, so part of its low score is truncation, not reasoning.
- Why this model? Qwen2.5-7B-Instruct is the model of the 37-configuration intervention grid later in the talk.
- These are the native-prompt baselines of our prompt-control runs (1,024-token cap). The edit grid uses a 512-token cap, where Telugu and Bengali baselines are lower (13.6% and 52.8%) because of truncation.`,
  src: `results/E8/promptctl_agg_Qwen2.5-7B-Instruct.csv (cond = clean). Lower-resource pool definition: Zhao et al. (2025); paper Appendix A.`,
});

// ================================================================= 3. PRIOR WORK
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Opening' });
s.addText('MOTIVATION  ·  PRIOR WORK', { placeholder: 'kicker' });
s.addText('Language at the edges, reasoning in the middle', { placeholder: 'title' });
{
  // Schut, Gal & Farquhar (2025), Fig. 1, from the authors' arXiv source (3643 x 3097 px)
  const fh = 4.45, fw = fh * 3643 / 3097;
  s.addImage({ path: path.join(__dirname, '..', 'assets', 'schut2025_fig1_logit_lens.png'), x: 0.6, y: 1.55, w: fw, h: fh,
    altText: 'Logit lens on Llama-3.1-70B, layers 45 to 80, for a French prompt: the nouns water, lake and sun are decoded as English words in intermediate layers before the French output tokens.',
    objectName: 'fig_schut2025_logit_lens' });
  txt(s, [
    { text: 'Nouns surface in English (', options: {} }, { text: 'water, lake, sun', options: { bold: true, color: 'A0453A' } },
    { text: ') before turning French.', options: {} },
  ], { x: 0.6, y: 6.05, w: fw + 0.4, h: 0.5, fontSize: 15, color: HX.ink, valign: 'top' });
  txt(s, 'Logit lens on Llama-3.1-70B, layers 45–80 of 80. Reproduced from Schut, Gal & Farquhar (2025), "Do Multilingual LLMs Think In English?", Fig. 1.', { x: 0.6, y: 6.5, w: fw + 0.4, h: 0.45, fontSize: 10, italic: true, color: HX.muted });

  const bx = 7.05, bw = 5.65;
  const bands = [
    [1.6, 1.0, HX.tViolet, 'Early layers', 'process the input language'],
    [2.75, 1.3, HX.tBlue, 'Intermediate layers', 'make key decisions in a space close to English'],
    [4.2, 1.0, HX.tViolet, 'Late layers', 'produce the output language'],
  ];
  bands.forEach(([y, h, fill, head, body]) => {
    rbox(s, { x: bx, y, w: bw, h, fill: { color: fill } });
    txt(s, [{ text: head, options: { bold: true, breakLine: true, fontSize: 18 } }, { text: body, options: {} }], { x: bx + 0.25, y: y + 0.08, w: bw - 0.5, h: h - 0.16, fontSize: 15, color: HX.ink, valign: 'middle' });
  });
  arrow(s, 6.75, 1.65, 6.75, 4.95, HX.muted, 1.75);
  txt(s, 'depth', { x: 6.45, y: 4.98, w: 0.6, h: 0.26, fontSize: 12, color: HX.muted, align: 'center' });
  txt(s, 'Wendler et al. 2024  ·  Y. Zhao et al. 2024  ·  Dumas et al. 2025  ·  Schut et al. 2025', { x: bx, y: 5.38, w: bw, h: 0.3, fontSize: 12, color: HX.muted });
  rbox(s, { x: bx, y: 5.8, w: bw, h: 0.85, fill: { color: HX.tAmber } });
  txt(s, [{ text: 'Close to English is not language-free. ', options: { bold: true } }, { text: 'We test this directly (Q2).', options: {} }], { x: bx + 0.25, y: 5.8, w: bw - 0.5, h: 0.85, fontSize: 15, color: HX.ink, valign: 'middle' });
}
notes(s, '3 Prior work', {
  secs: 45,
  say: `Why might that be possible? Several studies suggest a division of labor across depth. Early layers process the input language, late layers produce the output language, and the middle layers do the key work in a space close to English.
This figure from Schut and colleagues makes it vivid. It's a logit lens on Llama-3.1-70B reading French: the nouns surface first as English words, water, lake, sun, and turn French only near the output.
But close to English is not the same as language-free. That's something we test directly.`,
  ask: `- What the figure shows, precisely: decoding intermediate states with the output unembedding (logit lens). Schut et al. find that semantically loaded words (here nouns) are selected in English before being translated, while other parts of speech are not; they also find steering works better with vectors computed in English.
- The layer-wise picture: Wendler et al. (2024) describe an input space, an English-like "concept" space in the middle, then the output language; Y. Zhao et al. (2024) propose understand / solve in an English-like space / generate; Dumas et al. (2025) use activation patching to separate concept from output language.
- Schut et al. weigh three hypotheses for the latent space: English-centric, language-agnostic, or set by the input language. Their multi-token evidence favours English-centric; Wendler et al.'s single-token experiments had favoured language-agnostic.
- Schut et al. also find that steering vectors built in English steer non-English prompts better, and that facts interpolated between languages keep the answer while only the output language changes.
- This is evidence about representations, not proof that reasoning happens in the middle layers. That stronger reading is what the intervention assumes.
- Two Zhaos: Yiran Zhao et al. (2024) is the layer-wise account; Weixiang Zhao et al. (2025) is the intervention we study.`,
  extra: `FIGURE RIGHTS: Schut et al. is on arXiv under the default non-exclusive licence, so the authors hold copyright. Reproducing a figure with full citation in a conference talk is common scholarly practice; if the slides will be posted publicly, consider a courtesy note to the authors.`,
  src: `Schut, Gal & Farquhar (2025), arXiv:2502.15603, Fig. 1 (figures/logit_lens/fig1.png in the arXiv source). Wendler et al. (ACL 2024); Y. Zhao et al. (NeurIPS 2024); Dumas et al. (ACL 2025): all in paper/references.bib except Schut et al.`,
});

// ================================================================= 4. THE HYPOTHESIS
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Opening' });
s.addText('MOTIVATION  ·  THE INTERVENTION', { placeholder: 'kicker' });
s.addText('If the middle is shared, remove language there', { placeholder: 'title' });
function layerStrip(slide, x0, y0, totalW, h, labels) {
  const n = 28, gap = 0.028, bw = (totalW - gap * (n - 1)) / n;
  for (let k = 0; k < n; k++) {
    const col = k >= 20 ? 'A9C3AF' : k >= 10 ? HX.slate : 'DDE6DF';
    slide.addShape(pres.shapes.RECTANGLE, { x: x0 + k * (bw + gap), y: y0, w: bw, h, fill: { color: col }, line: { type: 'none' } });
  }
  const at = (k) => x0 + k * (bw + gap);
  for (const k of [0, 10, 20, 27]) txt(slide, String(k), { x: at(k) - 0.15, y: y0 + h + 0.05, w: bw + 0.3, h: 0.25, fontSize: 12, color: HX.muted, align: 'center' });
  if (labels) {
    txt(slide, labels[0], { x: at(10), y: y0 - 0.62, w: at(20) - at(10) - gap, h: 0.55, fontSize: 14, bold: true, color: HX.slate, align: 'center', valign: 'bottom' });
    txt(slide, labels[1], { x: at(20), y: y0 - 0.62, w: at(27) + bw - at(20), h: 0.55, fontSize: 14, bold: true, color: HX.slate, align: 'center', valign: 'bottom' });
  }
  return { at, bw };
}
{
  rbox(s, { x: 0.6, y: 1.55, w: 7.9, h: 1.0, fill: { color: HX.panel } });
  txt(s, [
    { text: 'Zhao et al. (2025): ', options: { bold: true } },
    { text: 'reasoning and language are separable, and language-specific signal in the middle layers interferes with reasoning. Remove it there; restore it at the upper layers.', options: {} },
  ], { x: 0.8, y: 1.55, w: 7.5, h: 1.0, fontSize: 16, color: HX.ink, valign: 'middle' });
  txt(s, 'prompt', { x: 0.6, y: 3.35, w: 0.75, h: 0.3, fontSize: 13, color: HX.muted, align: 'left', valign: 'middle' });
  layerStrip(s, 1.4, 3.25, 6.1, 0.5, ['suppress the language component', 'amplify it again']);
  txt(s, 'answer', { x: 7.6, y: 3.35, w: 0.75, h: 0.3, fontSize: 13, color: HX.muted, valign: 'middle' });
  txt(s, 'Qwen2.5-7B-Instruct, layers 0–27', { x: 1.4, y: 4.05, w: 6.1, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });

  txt(s, 'Reported on MGSM: gains in accuracy and in response-language fidelity', { x: 0.6, y: 4.55, w: 7.7, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  const z = D.zhao['Qwen2.5-7B-Instruct'];
  txt(s, sgn(z.intervention_accuracy - z.clean_accuracy), { x: 0.6, y: 4.95, w: 2.4, h: 0.9, fontFace: HEAD, fontSize: 46, bold: true, color: HX.amber, valign: 'middle' });
  txt(s, 'accuracy\n(points)', { x: 3.0, y: 5.0, w: 1.3, h: 0.8, fontSize: 15, color: HX.muted, valign: 'middle' });
  txt(s, sgn(z.intervention_fidelity - z.clean_fidelity), { x: 4.45, y: 4.95, w: 2.4, h: 0.9, fontFace: HEAD, fontSize: 46, bold: true, color: HX.violet, valign: 'middle' });
  txt(s, 'language\nfidelity (pts)', { x: 6.85, y: 5.0, w: 1.5, h: 0.8, fontSize: 15, color: HX.muted, valign: 'middle' });
  txt(s, 'Their claim: gains across 10 LLMs, 11 languages and 3 benchmarks, and results comparable to SFT and RL post-training on Qwen2.5-3B. Numbers above: Qwen2.5-7B, MGSM, 11-language averages from their Table 1, coefficients tuned per language.', { x: 0.6, y: 5.9, w: 7.7, h: 0.75, fontSize: 12, color: HX.muted });

  rbox(s, { x: 8.75, y: 1.55, w: 3.95, h: 2.25, fill: { color: HX.tGreen } });
  txt(s, 'Applying the edit', { x: 9.0, y: 1.72, w: 3.5, h: 0.4, fontSize: 19, bold: true, color: HX.ink });
  txt(s, 'small, at every prompt', { x: 9.0, y: 2.1, w: 3.5, h: 0.32, fontSize: 15, bold: true, color: HX.green });
  txt(s, 'One low-rank projection per edited layer. No gradients, no weight updates.', { x: 9.0, y: 2.5, w: 3.5, h: 1.15, fontSize: 15, color: HX.ink });
  rbox(s, { x: 8.75, y: 4.0, w: 3.95, h: 2.5, fill: { color: HX.panel } });
  txt(s, 'Estimating the directions', { x: 9.0, y: 4.17, w: 3.5, h: 0.4, fontSize: 19, bold: true, color: HX.ink });
  txt(s, 'paid once per model', { x: 9.0, y: 4.55, w: 3.5, h: 0.32, fontSize: 15, bold: true, color: HX.slate });
  txt(s, 'Needs parallel translations: 7,500 MATH problems × 11 languages = 82,500 forward passes, then one factorization per layer.', { x: 9.0, y: 4.95, w: 3.5, h: 1.4, fontSize: 15, color: HX.ink });
}
notes(s, '4 The intervention', {
  secs: 50,
  say: `Weixiang Zhao and colleagues turned this picture into an intervention. If language-specific signal in the middle layers gets in the way of reasoning, remove it there. Estimate a low-rank language subspace, suppress it in the middle layers, and amplify it again near the output, so the model still answers in the right language.
On MGSM with Qwen2.5-7B, they report about one point of accuracy and almost five points of language fidelity, the share of answers in the problem's language.
And it's cheap: one low-rank projection per layer, no gradients, no weight updates.
Keep one risk in mind. Pushing the middle toward English might pull the answer toward English too.`,
  ask: `- Their numbers come from their own protocol: coefficients tuned per language under a composite objective, and a different language-ID metric. Ours are fixed configurations scored with a strict per-response metric, so our numbers do not reinterpret theirs (paper Section 6.2 and Appendix C).
- Cost of the projection: for rank r it is two thin matrix products (r x 3,584) per edited layer per prompt token; negligible next to the layer itself.
- The 82,500 is 7,500 MATH training problems x 11 languages, one activation per layer at the last prompt token.
- Their own paper chose the middle layers empirically: ablating upper layers hurt output fidelity, and they note fidelity falls as ablation gets stronger ("models increasingly default to English"), most in low-resource languages.
- Their motivation cites neuroscience: the human language network is largely inactive during reasoning (Monti et al.; Fedorenko et al., 2024).`,
  src: `Zhao et al. (2025), arXiv:2505.15257, Sections 1, 2 and 4. Table 1, Qwen-2.5-Instruct-7B averages: accuracy 69.82 -> 70.76, fidelity 79.75 -> 84.44 (paper/workshop/numbers/zhao2025_mgsm_table1.json). Premise: paper Section 7. Layer bands: paper Appendix C.`,
});

// ================================================================= 5. OUR STUDY
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Opening' });
s.addText('OUR STUDY', { placeholder: 'kicker' });
s.addText('Taking Zhao et al.’s approach apart, on math', { placeholder: 'title' });
{
  txt(s, 'We break down its design space, test the interpretability claims behind it, and examine its practical utility.', { x: 0.6, y: 1.55, w: 12.1, h: 0.5, fontSize: 19, color: HX.muted });
  const cols = [
    ['Capture', 'INTERPRETABILITY', 'Does the subspace follow how activations move when we translate a problem?', 'Geometry · 4 models'],
    ['Remove', 'INTERPRETABILITY', 'After projecting it out, can the language still be read from the activation?', 'Language probes · 4 models'],
    ['Improve', 'PRACTICAL UTILITY', 'Do edited generations give more answers that are correct and in the problem’s language?', 'Generation · Qwen2.5-7B · 37 configs'],
  ];
  cols.forEach(([h, tag, q, ev], i) => {
    const x = 0.6 + i * 4.1;
    rbox(s, { x, y: 2.2, w: 3.85, h: 3.05, fill: { color: HX.panel } });
    numBadge(s, i + 1, x + 0.62, 2.75, 0.33, HX.slate, { fontSize: 20 });
    txt(s, h, { x: x + 1.1, y: 2.45, w: 2.55, h: 0.6, fontFace: HEAD, fontSize: 28, bold: true, color: HX.ink, valign: 'middle' });
    txt(s, tag, { x: x + 0.3, y: 3.22, w: 3.25, h: 0.28, fontSize: 11, bold: true, color: i === 2 ? HX.green : HX.slate, charSpacing: 1 });
    txt(s, q, { x: x + 0.3, y: 3.52, w: 3.25, h: 1.2, fontSize: 17, color: HX.ink });
    txt(s, ev, { x: x + 0.3, y: 4.75, w: 3.25, h: 0.35, fontSize: 13, color: HX.muted, valign: 'bottom' });
  });
  rbox(s, { x: 0.6, y: 5.5, w: 12.1, h: 1.25, fill: { color: HX.tGreen } });
  txt(s, 'Why math?', { x: 0.85, y: 5.5, w: 1.9, h: 1.25, fontFace: HEAD, fontSize: 22, bold: true, color: HX.ink, valign: 'middle' });
  txt(s, [
    { text: 'Parallel translations keep the content fixed, so what differs between versions is the language.', options: { breakLine: true } },
    { text: 'Answers are numbers, so correctness is checked the same way in every language.', options: {} },
  ], { x: 2.85, y: 5.5, w: 9.7, h: 1.25, fontSize: 16, color: HX.ink, valign: 'middle', paraSpaceAfter: 4 });
}
notes(s, '5 Our study', {
  secs: 40,
  say: `We take this approach apart with three questions. Capture: does the subspace actually track how activations move when we translate a problem? Remove: once we project it out, is language really gone? Improve: do the edited generations give more answers that are both correct and in the problem's language?
We use math because it isolates language. Parallel translations fix the content, so only the language differs. And answers are numbers, checked the same way in every language.`,
  ask: `- Why not other tasks? Zhao et al. also report XWinograd and M-MMLU; we stay on MATH and MGSM, which keeps translations parallel and scoring language-independent. Generalizing beyond math is a stated limitation.
- The 37 configurations vary estimator, operator, rank and dose around the reference schedule (paper Section 6.1).`,
  src: `Paper Sections 1 and 3; Limitations.`,
});

// ================================================================= 6. STEERING VECTORS
pres.addSection({ title: 'Method' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  BACKGROUND', { placeholder: 'kicker' });
s.addText('Steering vectors: a contrast becomes a direction', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.55, w: 5.95, h: 4.95, fill: { color: HX.panel } });
  txt(s, 'Activation space at one layer', { x: 0.85, y: 1.7, w: 5.5, h: 0.35, fontSize: 14, bold: true, color: HX.muted });
  const offs = [[0.32, 0.1], [-0.28, 0.18], [0.1, -0.3], [-0.2, -0.2], [0.25, 0.3], [-0.05, 0.36], [0.36, -0.18]];
  const B = [1.95, 4.05], A = [5.0, 2.85];
  for (const [dx, dy] of offs) dot(s, B[0] + dx, B[1] + dy, 0.065, 'A9C3AF');
  for (const [dx, dy] of offs) dot(s, A[0] + dx, A[1] + dy, 0.065, HX.slate, { fill: { color: HX.slate, transparency: 35 } });
  arrow(s, B[0] + 0.1, B[1] - 0.04, A[0] - 0.13, A[1] + 0.05, HX.ink, 2.75);
  dot(s, B[0], B[1], 0.13, 'A9C3AF', { line: { color: HX.white, width: 1.5 } });
  dot(s, A[0], A[1], 0.13, HX.slate, { line: { color: HX.white, width: 1.5 } });
  txt(s, 'inputs with property A', { x: 4.15, y: 3.4, w: 2.2, h: 0.3, fontSize: 13, color: HX.ink, align: 'center' });
  txt(s, 'inputs without it', { x: 1.05, y: 4.55, w: 1.8, h: 0.3, fontSize: 13, color: HX.ink, align: 'center' });
  txt(s, [{ text: 'steering vector', options: { bold: true, breakLine: true } }, { text: 'v = mean h(A) − mean h(not A)', options: {} }], { x: 0.85, y: 2.65, w: 2.75, h: 0.6, fontSize: 14, color: HX.ink });
  txt(s, 'Steer:  h ← h + α · v', { x: 0.85, y: 5.05, w: 5.5, h: 0.5, fontFace: HEAD, fontSize: 22, color: HX.ink, valign: 'middle' });
  txt(s, 'ActAdd (Turner et al., 2023): one contrast pair.  CAA (Rimsky et al., 2024): averaged over many pairs.', { x: 0.85, y: 5.65, w: 5.5, h: 0.6, fontSize: 12, color: HX.muted });

  const steps = [
    'Collect inputs that differ in one property.',
    'Their activation difference is a direction for that property.',
    'Add it, or remove it, to change what the model does.',
  ];
  steps.forEach((t, i) => {
    const y = 1.7 + i * 0.95;
    numBadge(s, i + 1, 7.2, y + 0.33, 0.28, HX.slate, { fontSize: 16 });
    txt(s, t, { x: 7.7, y, w: 5.0, h: 0.66, fontSize: 18, color: HX.ink, valign: 'middle' });
  });
  rbox(s, { x: 6.85, y: 4.75, w: 5.85, h: 1.75, fill: { color: HX.tBlue } });
  txt(s, [
    { text: 'For language, the cleanest contrast pair is a translation.', options: { bold: true, breakLine: true } },
    { text: 'Same problem, same content: only the language changes.', options: {} },
  ], { x: 7.1, y: 4.75, w: 5.4, h: 1.75, fontSize: 18, color: HX.ink, valign: 'middle', paraSpaceAfter: 6 });
}
notes(s, '6 Steering vectors', {
  secs: 35,
  say: `First, how do you build a language subspace? Start from steering vectors. Turner and colleagues showed that if two prompts differ in one property, say sentiment, their activation difference is a direction for that property. Add it back and you steer the output. Rimsky and colleagues made this robust by averaging over many pairs.
For language, the cleanest contrast pair is a translation: same problem, only the language changes.`,
  ask: `- ActAdd: Turner et al. (2023), "Activation Addition: Steering Language Models Without Optimization" (single prompt pairs such as "Love" vs "Hate"). CAA: Rimsky et al. (2024), "Steering Llama 2 via Contrastive Activation Addition" (mean difference over many contrastive pairs).
- Removing a direction (projection) is the subtractive counterpart of adding one; the language-subspace edit is that, generalized from one direction to a low-rank span.`,
  src: `Paper Section 2 (related work); paper/references.bib: turner2023steering, rimsky2024steering. The schematic is illustrative, not data.`,
});

// ================================================================= 7. TRANSLATION VECTORS (running example)
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  TRANSLATION VECTORS', { placeholder: 'kicker' });
s.addText('Translating a problem moves its activation', { placeholder: 'title' });

const PROB = {
  en: 'A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?',
  sw: 'Joho hutumia komeo 2 za ufumwele wa buluu na nusu ya kiasi hicho cha ufumwele mweupe. Huwa inatumia jumla ya komeo ngapi?',
  bn: 'একটি পোশাক তৈরি করতে 2 রিল নীল সুতো এবং তার অর্ধেক সাদা সুতো লাগে। এটি তৈরি করতে মোট কতগুলি রিল লাগবে?',
};
{
  const rows = [['EN', 'en', HX.sky, HX.tSky], ['SW', 'sw', HX.sw, HX.tSw], ['BN', 'bn', HX.bn, HX.tBn]];
  rows.forEach(([code, k, col, tint], i) => {
    const y = 1.6 + i * 1.42;
    rbox(s, { x: 0.6, y, w: 5.75, h: 1.28, fill: { color: tint } });
    langTag(s, code, 0.78, y + 0.18, col);
    txt(s, PROB[k], { x: 1.5, y: y + 0.14, w: 4.7, h: 1.02, fontSize: 15, color: HX.ink, valign: 'middle' });
  });
  txt(s, [{ text: 'Answer: 3', options: { bold: true, color: HX.ink } }, { text: '  in every language.  MGSM item 1 (Shi et al., 2023), verbatim.', options: { color: HX.muted } }], { x: 0.6, y: 5.95, w: 5.9, h: 0.5, fontSize: 14, valign: 'middle' });

  rbox(s, { x: 6.75, y: 1.6, w: 5.95, h: 4.85, fill: { color: HX.panel } });
  txt(s, 'Activation at the last prompt token, layer k', { x: 7.0, y: 1.75, w: 5.5, h: 0.35, fontSize: 14, bold: true, color: HX.muted });
  // other problems, faint, so the three points read as part of a cloud
  const bg = [[7.4, 2.45], [8.1, 5.25], [9.6, 2.3], [12.2, 2.5], [11.9, 5.3], [7.35, 4.1], [10.2, 5.55], [12.3, 3.9], [9.9, 2.75], [9.4, 4.25]];
  for (const [x, y] of bg) dot(s, x, y, 0.06, HX.pale);
  const P = { en: [8.15, 4.55], sw: [11.15, 2.85], bn: [10.75, 4.95] };
  arrow(s, P.en[0] + 0.12, P.en[1] - 0.08, P.sw[0] - 0.14, P.sw[1] + 0.08, HX.ink, 2.25);
  arrow(s, P.en[0] + 0.15, P.en[1] + 0.03, P.bn[0] - 0.15, P.bn[1] - 0.02, HX.ink, 2.25);
  dot(s, P.en[0], P.en[1], 0.13, HX.sky);
  dot(s, P.sw[0], P.sw[1], 0.13, HX.sw);
  dot(s, P.bn[0], P.bn[1], 0.13, HX.bn);
  txt(s, 'English', { x: 7.05, y: 4.75, w: 1.6, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  txt(s, 'Swahili', { x: 11.35, y: 2.65, w: 1.25, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  txt(s, 'Bengali', { x: 10.95, y: 5.0, w: 1.3, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  txt(s, [{ text: 'translation vector', options: { bold: true, breakLine: true } }, { text: 'v = h(SW) − h(EN)', options: {} }], { x: 7.0, y: 2.85, w: 2.5, h: 0.65, fontSize: 15, color: HX.ink, align: 'left' });
  txt(s, 'Schematic: a 2-D sketch of a 3,584-dimensional space (Qwen2.5-7B).', { x: 7.0, y: 5.9, w: 5.5, h: 0.4, fontSize: 12, italic: true, color: HX.muted });
}
notes(s, '7 Translation vectors', {
  secs: 40,
  say: `Here's one, a real MGSM item, verbatim: a robe takes two bolts of blue fiber and half that much white fiber; how many bolts in total? Three, in every language.
We read the activation at the last prompt token, at some layer k. Each translation lands at a different point, and the difference between two points is a translation vector. It's not purely language, since wording and tokenization change too, so we call it language-associated. With eleven languages, every problem gives us 55 of them.`,
  ask: `- Why the last prompt token? It is where the model has read the whole problem before generating; following Zhao et al., all representation analyses use it.
- "Associated with language", not "pure language": translation also changes tokenization and wording, so we never assume the vector is purely linguistic (paper Section 3.2).`,
  src: `MGSM test item index 1 in en/sw/bn (juletxara/mgsm), answer_number = 3. Hidden size 3,584 = Qwen2.5-7B config. 55 = 11 choose 2 language pairs.`,
});

// ================================================================= 8. FROM TRANSLATION VECTORS TO A SUBSPACE
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  ESTIMATING THE SUBSPACE', { placeholder: 'kicker' });
s.addText('From translation vectors to a language subspace', { placeholder: 'title' });
{
  const LC = [HX.sky, HX.sw, HX.bn];
  const dL = 0, dR = 0; // Mean-SVD drawn in the left panel, DiffPCA in the right (explained in that order)
  // right panel: DiffPCA (ours)
  rbox(s, { x: 6.75, y: 1.55, w: 5.95, h: 4.75, fill: { color: HX.panel } });
  txt(s, [{ text: 'DiffPCA', options: { bold: true, color: HX.verm } }, { text: '   our construction', options: { color: HX.muted, fontSize: 15 } }], { x: 7.0, y: 1.7, w: 5.5, h: 0.45, fontSize: 21, valign: 'middle' });
  const probs = [[7.95 + dL, 3.05, 0], [9.75 + dL, 3.6, 1], [11.5 + dL, 2.95, 2]];
  const shape = [[-0.42, 0.22], [0.38, -0.34], [0.12, 0.42]];
  probs.forEach(([cx, cy, j]) => {
    const jit = [[0, 0], [0.05, -0.04], [-0.05, 0.05]][j];
    shape.forEach(([dx, dy], i) => arrow(s, cx, cy, cx + dx + jit[0] * (i + 1), cy + dy + jit[1], HX.verm, 1.75));
    shape.forEach(([dx, dy], i) => dot(s, cx + dx + jit[0] * (i + 1), cy + dy + jit[1], 0.11, LC[i], { line: { color: HX.white, width: 1.25 } }));
    dot(s, cx, cy, 0.06, HX.ink);
    txt(s, `problem ${j + 1}`, { x: cx - 0.6, y: cy + 0.62, w: 1.2, h: 0.3, fontSize: 13, color: HX.muted, align: 'center' });
  });
  txt(s, [
    { text: 'Center each problem’s 11 translations; normalize each direction.', options: { breakLine: true } },
    { text: 'Fit the subspace that best explains these directions, pooled over 7,500 problems.', options: { breakLine: true } },
    { text: 'Rank can exceed 10.', options: {} },
  ], { x: 7.0, y: 4.75, w: 5.5, h: 1.5, fontSize: 15, color: HX.ink, paraSpaceAfter: 4 });

  // left panel: Mean-SVD (Zhao et al.)
  rbox(s, { x: 0.6, y: 1.55, w: 5.95, h: 4.75, fill: { color: HX.panel } });
  txt(s, [{ text: 'Mean-SVD', options: { bold: true, color: HX.blue } }, { text: '   Zhao et al.’s construction', options: { color: HX.muted, fontSize: 15 } }], { x: 0.85, y: 1.7, w: 5.5, h: 0.45, fontSize: 21, valign: 'middle' });
  const means = [[1.75 + dR, 3.55], [3.55 + dR, 2.65], [5.2 + dR, 3.75]];
  const anchor = [3.5 + dR, 3.32];
  const offs = [[0.32, 0.1], [-0.28, 0.18], [0.1, -0.3], [-0.2, -0.2], [0.25, 0.3], [-0.05, 0.36], [0.36, -0.18]];
  means.forEach(([cx, cy], i) => {
    for (const [dx, dy] of offs) dot(s, cx + dx, cy + dy, 0.06, LC[i], { fill: { color: LC[i], transparency: 45 } });
  });
  means.forEach(([cx, cy]) => arrow(s, anchor[0], anchor[1], cx, cy, HX.blue, 2.25));
  means.forEach(([cx, cy], i) => dot(s, cx, cy, 0.14, LC[i], { line: { color: HX.white, width: 1.5 } }));
  dot(s, anchor[0], anchor[1], 0.09, HX.ink);
  txt(s, 'English mean', { x: 1.05 + dR, y: 3.95, w: 1.5, h: 0.3, fontSize: 13, color: HX.ink, align: 'center' });
  txt(s, 'Swahili mean', { x: 4.05 + dR, y: 2.5, w: 1.5, h: 0.3, fontSize: 13, color: HX.ink, align: 'left' });
  txt(s, 'Bengali mean', { x: 4.55 + dR, y: 4.15, w: 1.5, h: 0.3, fontSize: 13, color: HX.ink, align: 'center' });
  txt(s, 'shared anchor', { x: 2.95 + dR, y: 3.48, w: 1.2, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });
  txt(s, [
    { text: 'Average each language over 7,500 problems first.', options: { breakLine: true } },
    { text: 'Factorize the offsets of the 11 language means.', options: { breakLine: true } },
    { text: 'At most 10 directions; problem identity is averaged away.', options: {} },
  ], { x: 0.85, y: 4.75, w: 5.5, h: 1.5, fontSize: 15, color: HX.ink, paraSpaceAfter: 4 });

  txt(s, [{ text: 'Controls at the same rank:  ', options: { bold: true } }, { text: 'Pooled (top-variance directions, no language labels)  ·  Random span', options: {} }], { x: 0.6, y: 6.45, w: 12.1, h: 0.35, fontSize: 14, color: HX.muted, valign: 'middle' });
}
notes(s, '8 From vectors to a subspace', {
  secs: 45,
  say: `How do we turn thousands of these vectors into one subspace? Two ways.
On the left, Zhao and colleagues' Mean-SVD averages first. Each language collapses to one mean over all problems, and a factorization finds the directions that separate those eleven means. That gives at most ten directions, and problem identity is averaged away.
On the right, our DiffPCA keeps every problem. It removes each problem's average, normalizes what's left, and fits the directions translation moves along, pooled over 7,500 MATH problems. Its rank can exceed ten.
We compare both with two controls: high-variance directions without language labels, and a random span.`,
  ask: `- Mean-SVD is the common-specific low-rank decomposition in Zhao et al.'s released code (paper Table 4a); we reproduce it.
- DiffPCA normalizes each residual to unit norm before PCA, so a few large activations cannot dominate (paper Appendix B.1).
- Fitting uses residuals from the problem's mean; the capture test then uses held-out pairwise translation vectors, so DiffPCA is not guaranteed to win it.
- Both are fitted independently at every layer.`,
  src: `Paper Section 3.2 and Appendix B.`,
});
// ================================================================= 8a. MEAN-SVD, STEP BY STEP
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  DERIVATION  ·  MEAN-SVD (ZHAO ET AL.)', { placeholder: 'kicker' });
s.addText('Mean-SVD: average first, then factorize', { placeholder: 'title' });
{
  derivGoal(s, 'msvd_obj', 'a shared anchor *a*, plus *r* language directions orthogonal to it');
  rbox(s, { x: 0.6, y: 2.55, w: 7.55, h: 4.2, fill: { color: HX.panel } });
  derivStage(s, 'Approximate the language means at rank r', 2.62);
  derivStep(s, 1, 'msvd_1', 3.15, 'One mean per language over 7,500 problems: problem identity is averaged away.');
  derivStep(s, 2, 'msvd_2', 3.68, 'Center the 11 means; factorize their offsets.');
  derivStep(s, 3, 'msvd_3', 4.18, 'Keep a rank-*r* approximation of the means.');
  derivStage(s, 'Refine the shared anchor and recover the language basis', 4.5);
  derivStep(s, 4, 'msvd_4', 5.1, 'The anchor: every language mean has the same coordinate along *a*.');
  derivStep(s, 5, 'msvd_5', 5.68, 'Subtract it; what remains is orthogonal to *a*.');
  derivStep(s, 6, 'msvd_6', 6.2, 'The language basis. With *L* = 11 means, *r* ≤ 10.');
}
notes(s, '8a Mean-SVD derivation', {
  secs: 45,
  say: `Mean-SVD, step by step. The goal: write the matrix of language means as a shared anchor plus r language directions orthogonal to it.
Step one averages each language over all 7,500 problems, giving eleven mean vectors, the columns of W. Steps two and three centre those means and keep a rank-r approximation.
Step four finds the anchor: the direction along which every language mean has the same coordinate. Step five subtracts it and factorizes what remains. The top singular vectors are the language basis.
After step one, the method sees only eleven points, so it can never have more than ten directions.`,
  ask: `- Why a / (a^T a)? a* = (W-hat^+)^T 1 is the minimum-norm solution of W-hat^T a* = 1, so every mean has the same coordinate 1/||a*|| along a*. Rescaling to a*/||a*||^2 makes a exactly that shared component, so W-hat - a 1^T has zero component along it. We verified this numerically.
- This is the decomposition Zhao et al. take from common-specific low-rank work (Piratla et al., 2020; Xie et al., 2022); we reproduce their released implementation.
- The output is the language basis U-tilde_r, not the anchor a.
- Does the anchor refinement change the subspace? No. span(U-tilde_r) = span(U_r): the same span as plain PCA on the eleven centred means, at every rank (the anchor lies on the affine hull of the means). Only the anchor moves, which matters for steering or swap edits, not for projection. Checked numerically (projector distance ~1e-14 in float64; ~2.5e-3 on real activations).`,
  src: `Paper Table 3(a) (arXiv:2611.05278); Zhao et al. (2025), Section 2.1 and Algorithm 1.`,
});

// ================================================================= 8b. DIFFPCA, STEP BY STEP
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  DERIVATION  ·  DIFFPCA (OURS)', { placeholder: 'kicker' });
s.addText('DiffPCA: keep the problem, fit the translations', { placeholder: 'title' });
{
  derivGoal(s, 'dpca_obj', 'the *r* directions that best fit the normalized within-problem directions');
  rbox(s, { x: 0.6, y: 2.55, w: 7.55, h: 4.2, fill: { color: HX.panel } });
  derivStage(s, 'Remove each problem’s mean and normalize its translation residuals', 2.65);
  derivStep(s, 1, 'dpca_1', 3.22, 'The problem’s centre across its 11 translations.');
  derivStep(s, 2, 'dpca_2', 3.95, 'Each language’s deviation for this problem, scaled to unit length (ε: a numerical floor).');
  derivStage(s, 'Fit centered PCA to the normalized residuals', 4.5);
  derivStep(s, 3, 'dpca_3', 5.05, 'Stack all 7,500 × 11 directions; center them.');
  derivStep(s, 4, 'dpca_4', 5.6, 'Ordinary PCA.');
  derivStep(s, 5, 'dpca_5', 6.2, 'Any rank: up to 100 in geometry, 32 in the generation grid.');
}
notes(s, '8b DiffPCA derivation', {
  secs: 40,
  say: `Now ours. Instead of averaging problems away, DiffPCA subtracts each problem's content.
Step one averages a problem's eleven translations: that's its centre. Step two subtracts the centre, leaving one residual per language for that problem, and scales each to unit length so a few huge activations can't dominate.
The rest is ordinary PCA: stack all 82,500 residuals, centre them, and keep the top r directions. Nothing caps the rank at ten.
Why fit residuals instead of translation vectors? One identity answers that.`,
  ask: `- Fitting is per layer, on all 7,500 MATH training problems (3,750 for the held-out capture test).
- The unit-norm step makes the fit angular: every (problem, language) residual counts once, whatever its activation norm. epsilon only guards against division by zero.
- Output: an orthonormal translation-residual basis V_r in R^{d x r} (d = 3,584 for Qwen2.5-7B).`,
  src: `Paper Section 3.2 and Table 3(b) (arXiv:2611.05278); src/subspace.py in the release.`,
});

// ================================================================= 8c. WHY RESIDUALS
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Method' });
s.addText('METHOD  ·  DERIVATION  ·  WHY RESIDUALS', { placeholder: 'kicker' });
s.addText('Residuals contain every translation vector', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.55, w: 12.1, h: 1.25, fill: { color: HX.panel } });
  eq(s, 'why_1', 0.95, 2.175);
  txt(s, 'A translation vector is the difference of two residuals of the same problem: the problem’s centre cancels.', { x: 4.6, y: 1.55, w: 7.9, h: 1.25, fontSize: 17, color: HX.ink, valign: 'middle' });
  rbox(s, { x: 0.6, y: 3.0, w: 12.1, h: 1.4, fill: { color: HX.panel } });
  eq(s, 'why_2', 0.95, 3.7);
  txt(s, mt('For any subspace *U*, summed over all 55 language pairs: the translation energy it captures is exactly *L* times the residual energy it captures.'), { x: 4.6, y: 3.0, w: 7.9, h: 1.4, fontSize: 17, color: HX.ink, valign: 'middle' });
  rbox(s, { x: 0.6, y: 4.65, w: 12.1, h: 1.05, fill: { color: HX.tBlue } });
  txt(s, [{ text: 'So PCA on residuals finds the subspace that captures the most translation movement, ', options: { bold: true } }, { text: 'without enumerating all 55 pairs for each problem.', options: {} }], { x: 0.85, y: 4.65, w: 11.6, h: 1.05, fontSize: 18, color: HX.ink, valign: 'middle' });
  txt(s, 'With each residual normalized (step 2), the fit becomes angular: every problem–language pair counts once, however large its activation. The identity is then approximate rather than exact.', { x: 0.85, y: 5.9, w: 11.6, h: 0.75, fontSize: 14, italic: true, color: HX.muted, valign: 'middle' });
}
notes(s, '8c Why residuals', {
  secs: 30,
  say: `A translation vector is just the difference of two residuals from the same problem: the problem's centre cancels.
And summed over all 55 language pairs, the translation energy any subspace captures is exactly L times the residual energy it captures. So PCA on residuals finds the subspace that captures the most translation movement, without enumerating a single pair. With normalized residuals, this holds approximately.`,
  ask: `- The identity is the standard one for pairwise differences: for vectors x_1..x_L with mean x-bar and any linear map P, sum over s<t of ||P(x_t - x_s)||^2 = L * sum over l of ||P(x_l - x-bar)||^2. We checked it numerically.
- This is also why the capture test on held-out translation vectors is a fair test of DiffPCA: it is fitted on residuals but evaluated on pairwise differences, and the two are tied by this identity only on the fitting problems.`,
  src: `Derivation from the definitions in paper Section 3.2 (Eq. 1 and the DiffPCA residuals).`,
});

// ================================================================= 9. CAPTURE
pres.addSection({ title: 'Results' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q1  ·  CAPTURE', { placeholder: 'kicker' });
s.addText('Subspaces transfer to MGSM, but capture only part', { placeholder: 'title' });
const CAP_LAYOUT = { x: 0.16, y: 0.04, w: 0.8, h: 0.8 };
function captureCharts(slide, corpus, y0, h, tag, opts = {}) {
  const models = ['Qwen2.5-7B', 'Qwen3-8B', 'R1-Distill-7B', 'GLM-Z1-9B'];
  const boxes = opts.boxes || models.map((m, i) => ({ x: 0.55 + i * 3.08, y: y0, w: 3.0, h }));
  models.forEach((m, i) => {
    const c = D.capture[m][corpus];
    const n = c.n_layers;
    const xs = [...Array(n).keys()].map((k) => +(k / (n - 1)).toFixed(4));
    const box = boxes[i];
    const name = `chart_capture_${corpus}_${tag}_${i}`;
    slide.addChart(pres.charts.SCATTER, [
      { name: 'Relative depth', values: xs },
      { name: 'Mean-SVD', values: c.alg1.map((v) => r2(100 * v)) },
      { name: 'DiffPCA', values: c.diffpca.map((v) => r2(100 * v)) },
    ], Object.assign(chartBase(), {
      x: box.x, y: box.y, w: box.w, h: box.h, objectName: name, layout: CAP_LAYOUT,
      chartColors: [HX.blue, HX.verm], lineSize: 2.25, lineDataSymbol: 'none',
      valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, catAxisMinVal: 0, catAxisMaxVal: 1, catAxisMajorUnit: 0.5,
      catAxisLabelFontSize: 12, valAxisLabelFontSize: 12, valAxisLabelColor: HX.muted,
      catGridLine: { style: 'none' }, catAxisLineShow: true,
    }));
    CHART_STYLES[name] = [
      { color: HX.blue, line: true, width: 2.25, dash: 'solid', symbol: 'none' },
      { color: HX.verm, line: true, width: 2.25, dash: 'dash', symbol: 'none' },
    ];
    const M = plotMap(box, CAP_LAYOUT, [0, 1], [0, 100]);
    dot(slide, M.X(xs[c.trough]), M.Y(100 * c.alg1[c.trough]), 0.075, HX.white, { line: { color: HX.blue, width: 2 } });
    txt(slide, m, { x: M.px, y: box.y - 0.3, w: M.pw, h: 0.3, fontSize: 15, bold: true, color: HX.ink, align: 'center', valign: 'bottom' });
  });
  return boxes;
}
function captureLegend(slide, y, ylabel) {
  txt(slide, ylabel, { x: 0.6, y, w: 6.9, h: 0.32, fontSize: 14, color: HX.muted, valign: 'middle' });
  arrow(slide, 7.75, y + 0.16, 8.25, y + 0.16, HX.blue, 2.5, { head: false });
  txt(slide, 'Mean-SVD', { x: 8.33, y, w: 1.05, h: 0.32, fontSize: 14, color: HX.ink, valign: 'middle' });
  arrow(slide, 9.5, y + 0.16, 10.0, y + 0.16, HX.verm, 2.5, { head: false, dash: 'dash' });
  txt(slide, 'DiffPCA', { x: 10.08, y, w: 0.9, h: 0.32, fontSize: 14, color: HX.ink, valign: 'middle' });
  dot(slide, 11.18, y + 0.16, 0.075, HX.white, { line: { color: HX.blue, width: 2 } });
  txt(slide, 'trough', { x: 11.33, y, w: 1.3, h: 0.32, fontSize: 14, color: HX.ink, valign: 'middle' });
}
{
  captureLegend(s, 1.5, 'Share of an MGSM translation vector inside a rank-10 span fitted on MATH (%)');
  const boxes = captureCharts(s, 'mgsm', 2.15, 2.85, 'main');
  txt(s, 'relative depth: first layer (0) to last layer (1)', { x: 0.6, y: 5.0, w: 12.1, h: 0.28, fontSize: 13, color: HX.muted, align: 'center' });
  const cap = D.capture;
  const ms = Object.keys(cap);
  const mathVals = ms.flatMap((m) => [cap[m].math.alg1_at_trough, cap[m].math.diffpca_at_trough]);
  const mgsmVals = ms.flatMap((m) => [cap[m].mgsm.alg1_at_trough, cap[m].mgsm.diffpca_at_trough]);
  const randVals = ms.map((m) => cap[m].math.random_at_trough);
  const rng = (a) => `${Math.round(100 * Math.min(...a))}–${Math.round(100 * Math.max(...a))}%`;
  const stats = [
    [rng(mgsmVals), 'of an MGSM translation vector inside the MATH-fitted span, at the trough', HX.ink],
    [rng(mathVals), 'on held-out MATH problems, the fitting corpus', HX.ink],
    ['≈ 0.3%', 'for a random rank-10 span at the same layer', HX.muted],
  ];
  stats.forEach(([v, l, col], i) => {
    const x = 0.6 + i * 4.1;
    txt(s, v, { x, y: 5.45, w: 3.9, h: 0.7, fontFace: HEAD, fontSize: 36, bold: true, color: col, valign: 'middle' });
    txt(s, l, { x, y: 6.15, w: 3.75, h: 0.6, fontSize: 14, color: HX.muted });
  });
  if (rng(mathVals) !== '41–61%' || rng(mgsmVals) !== '24–46%') throw new Error(`capture ranges changed: ${rng(mathVals)} ${rng(mgsmVals)}; update the notes`);
}
notes(s, '9 Capture', {
  secs: 45,
  say: `Question one: capture. We fit each subspace on MATH, then test it on MGSM, a different corpus with professional translations. What share of each MGSM translation vector lies inside a rank-ten span? Blue is Mean-SVD, orange dashed is DiffPCA, and depth runs left to right.
Three findings. The span transfers: a random span captures 0.3 percent. The two constructions trace nearly the same curve. And in all four models capture dips through the middle, bottoming out at about half to two-thirds depth.
At that trough, the span holds 24 to 46 percent. Real structure, but far from all of it.`,
  ask: `- MATH and MGSM levels are not directly comparable: fitting size and evaluation corpus both change (paper Figure 1 shows both rows; this slide shows the MGSM row).
- Similar curves do not mean the two constructions find the same directions.
- Rank: DiffPCA at Qwen2.5's layer-18 MATH trough rises from 47.9% (rank 10) to 74.0% (rank 100); random rank 100 is 2.8%. More coverage, but less selectivity.
- Trough = interior minimum of the Mean-SVD curve over 15-95% depth. MGSM: layers 18 (Qwen2.5), 21 (Qwen3), 17 (R1-Distill), 20 (GLM-Z1); 51-67% of depth.
- The trough sits in the band the intervention edits (layers 10-19 for Qwen2.5): translation movement is least concentrated in the span exactly where it is removed.
- MGSM vectors: 250 problems x 55 language pairs, zero-shot prompts; subspaces fitted on all 7,500 MATH problems.`,
  src: `results/E3/<model>/E3_rank_sweep_mgsm_<model>_n7500.csv (rank 10, rho_perprompt); MATH figures from the _math_ files. Paper Figure 1, Table 5.`,
});

// ================================================================= 7. THE EDIT
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('METHOD  ·  EDITING', { placeholder: 'kicker' });
s.addText('The edit: subtract the part inside the subspace', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.55, w: 5.95, h: 4.95, fill: { color: HX.panel } });
  txt(s, [{ text: 'h′ = h − λ · UU', options: {} }, { text: 'T', options: { superscript: true } }, { text: 'h', options: {} }], { x: 0.85, y: 1.7, w: 5.5, h: 0.7, fontFace: HEAD, fontSize: 30, color: HX.ink, valign: 'middle' });
  const O = [1.85, 5.6], u = [0.9397, -0.342];
  const H = [4.55, 2.75];
  const d = (H[0] - O[0]) * u[0] + (H[1] - O[1]) * u[1];
  const P = [O[0] + d * u[0], O[1] + d * u[1]];
  const Hp = [O[0] + (H[0] - P[0]), O[1] + (H[1] - P[1])];
  arrow(s, O[0] - 0.75 * u[0], O[1] - 0.75 * u[1], O[0] + 4.5 * u[0], O[1] + 4.5 * u[1], HX.blue, 1.25, { head: false, dash: 'dash' });
  txt(s, 'subspace U', { x: 5.2, y: 3.6, w: 1.2, h: 0.3, fontSize: 14, bold: true, color: HX.blue, align: 'right' });
  arrow(s, H[0], H[1], P[0], P[1], HX.muted, 1, { head: false, dash: 'sysDot' });
  arrow(s, O[0], O[1], P[0], P[1], HX.blue, 3.5);
  arrow(s, O[0], O[1], H[0], H[1], HX.ink, 3);
  arrow(s, O[0], O[1], Hp[0], Hp[1], HX.green, 3.5);
  dot(s, O[0], O[1], 0.06, HX.ink);
  txt(s, 'h', { x: H[0] + 0.05, y: H[1] - 0.3, w: 0.4, h: 0.35, fontFace: HEAD, fontSize: 22, bold: true, italic: true, color: HX.ink });
  txt(s, [{ text: 'UU', options: {} }, { text: 'T', options: { superscript: true } }, { text: 'h', options: {} }, { text: '  the language part', options: { bold: false } }], { x: 3.75, y: 5.12, w: 2.6, h: 0.35, fontSize: 15, bold: true, color: HX.blue });
  txt(s, 'h′ (λ = 1)', { x: Hp[0] - 1.25, y: Hp[1] - 0.2, w: 1.2, h: 0.35, fontSize: 15, bold: true, color: HX.green, align: 'right' });
  txt(s, 'λ = 1 removes it (probe tests)  ·  0 < λ < 1 shrinks it  ·  λ < 0 amplifies it', { x: 0.85, y: 6.02, w: 5.5, h: 0.32, fontSize: 13, color: HX.muted });

  txt(s, 'One edit, two uses', { x: 6.95, y: 1.6, w: 5.75, h: 0.4, fontSize: 18, bold: true, color: HX.ink });
  rbox(s, { x: 6.95, y: 2.15, w: 5.75, h: 1.95, fill: { color: HX.panel } });
  txt(s, [{ text: 'Probing  (Q2)', options: { bold: true, breakLine: true, fontSize: 18 } }, { text: 'λ = 1 at a single layer: remove the span completely, then train language probes on what is left.', options: {} }], { x: 7.2, y: 2.25, w: 5.3, h: 1.75, fontSize: 15, color: HX.ink, valign: 'middle', paraSpaceAfter: 4 });
  rbox(s, { x: 6.95, y: 4.35, w: 5.75, h: 1.95, fill: { color: HX.tBlue } });
  txt(s, [{ text: 'Generation  (Q3)', options: { bold: true, breakLine: true, fontSize: 18 } }, { text: 'Suppress the span in the middle layers and re-amplify it near the output, on the prompt tokens.', options: {} }], { x: 7.2, y: 4.45, w: 5.3, h: 1.75, fontSize: 15, color: HX.ink, valign: 'middle', paraSpaceAfter: 4 });
}
notes(s, '10 The edit', {
  secs: 35,
  say: `The edit itself is one line: subtract lambda times the part of the activation inside the span. Lambda one removes it, a smaller lambda shrinks it, and a negative lambda amplifies it.
We use it in two ways. For probing, lambda is one at a single layer, and we ask what language information is left. For generation, we follow Zhao et al.'s schedule: suppress in the middle layers, re-amplify near the output.`,
  ask: `- In generation, edits act on prompt tokens during prefill and are removed before decoding begins.
- Other operators (oblique LEACE-style, Wiener-style shrinkage) replace UU^T h with a different removal; they come up with the 37-configuration design.`,
  src: `Paper Sections 5 and 6.1.`,
});

// ================================================================= 11a. REMOVE: THE QUESTION
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q2  ·  REMOVE', { placeholder: 'kicker' });
s.addText('After ablation, do the languages collapse?', { placeholder: 'title' });
{
  // Zhao et al. (2025), Fig. 2, rendered from the authors' arXiv source (visual_mid_qwen25.pdf)
  const fw = 6.7, fh = fw * 2421 / 3471;
  s.addImage({ path: path.join(__dirname, '..', 'assets', 'zhao2025_fig2_pca_ablation.png'), x: 0.6, y: 1.5, w: fw, h: fh,
    altText: 'PCA of final-token hidden states in Qwen2.5-7B-Instruct, middle layer, for English, Chinese, French, Japanese, Thai and Swahili, before and after language-subspace ablation. After ablation the non-English clusters move toward English.',
    objectName: 'fig_zhao2025_pca' });
  txt(s, 'PCA of final-token states, Qwen2.5-7B-Instruct, middle layer: circles before, crosses after ablation. Reproduced from Zhao et al. (2025), "When Less Language is More", Fig. 2.', { x: 0.6, y: 1.55 + fh, w: fw, h: 0.5, fontSize: 10, italic: true, color: HX.muted });

  const rx = 7.65, rw = 5.05;
  txt(s, 'What Zhao et al. show', { x: rx, y: 1.55, w: rw, h: 0.32, fontSize: 13, bold: true, color: HX.slate, charSpacing: 1 });
  txt(s, 'After ablation, non-English languages move toward English and the clusters tighten.', { x: rx, y: 1.88, w: rw, h: 0.75, fontSize: 17, color: HX.ink });
  txt(s, [{ text: 'But ', options: { bold: true } }, { text: 'this view is 2 of 3,584 dimensions, and even here the crosses still sit apart by language.', options: {} }], { x: rx, y: 2.75, w: rw, h: 0.8, fontSize: 17, color: HX.ink });

  const LC3 = [HX.sky, HX.sw, HX.bn];
  const pw = 2.4, py = 3.75, ph = 1.3;
  rbox(s, { x: rx, y: py, w: pw, h: ph, fill: { color: HX.panel } });
  [[-0.3, -0.2], [-0.05, -0.32], [0.22, -0.18], [0.35, 0.05], [0.12, 0.2], [-0.15, 0.12], [-0.35, 0.18], [0.0, -0.02], [0.25, 0.32], [-0.2, 0.36], [0.45, -0.3], [-0.45, -0.05]]
    .forEach(([dx, dy], i) => dot(s, rx + pw / 2 + dx, py + 0.62 + dy * 0.9, 0.055, LC3[i % 3]));
  txt(s, 'collapsed: no linear boundary', { x: rx, y: py + ph + 0.03, w: pw, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });
  const qx = rx + pw + 0.25;
  rbox(s, { x: qx, y: py, w: pw, h: ph, fill: { color: HX.panel } });
  const cl = [[qx + 0.5, py + 0.38], [qx + 1.9, py + 0.38], [qx + 1.2, py + 0.98]];
  cl.forEach(([cx, cy], i) => [[0, 0], [0.12, 0.06], [-0.1, 0.08], [0.04, -0.1]].forEach(([dx, dy]) => dot(s, cx + dx, cy + dy, 0.055, LC3[i])));
  arrow(s, qx + 1.2, py + 0.1, qx + 1.2, py + 0.7, HX.slate, 1, { head: false, dash: 'dash' });
  arrow(s, qx + 0.15, py + 0.72, qx + pw - 0.15, py + 0.72, HX.slate, 1, { head: false, dash: 'dash' });
  txt(s, 'still separable by a line', { x: qx, y: py + ph + 0.03, w: pw, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });

  rbox(s, { x: rx, y: 5.6, w: rw, h: 1.15, fill: { color: HX.tBlue } });
  txt(s, [{ text: 'Our question: ', options: { bold: true } }, { text: 'in the full space, can a linear probe still tell the languages apart?', options: {} }], { x: rx + 0.22, y: 5.6, w: rw - 0.44, h: 1.15, fontSize: 17, color: HX.ink, valign: 'middle' });
}
notes(s, '11 Remove: the question', {
  secs: 40,
  say: `Question two: remove. Zhao and colleagues checked their ablation with this picture, a PCA of Qwen2.5-7B's middle layer. Circles are before ablation, crosses after. The other languages move toward English and the clusters tighten. It looks as if language has been removed.
But this view shows two of 3,584 dimensions, and even here the crosses still sit apart by language. So we ask: in the full space, can a linear probe still tell the languages apart?`,
  ask: `- Zhao et al. pair this figure with language fidelity: stronger ablation makes models "increasingly default to English", especially in low-resource languages. They report that trade-off themselves; our joint accuracy scores it on the same responses.
- Their PCA uses their own ablation (Mean-SVD subspace) and shows six of the eleven languages.`,
  extra: `FIGURE RIGHTS: Zhao et al. is on arXiv under the default non-exclusive licence, so the authors hold copyright. Same practice as slide 3: full citation on the slide; consider a courtesy note to the authors if the slides are posted publicly.`,
  src: `Zhao et al. (2025), arXiv:2505.15257, Section 2.3 and Fig. 2 (figs/visualization/visual_mid_qwen25.pdf in the arXiv source).`,
});

// ================================================================= 10. REMOVE
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q2  ·  REMOVE', { placeholder: 'kicker' });
s.addText('No collapse: language is still linearly decodable', { placeholder: 'title' });
{
  const ms = ['Qwen2.5-7B', 'Qwen3-8B', 'R1-Distill-7B', 'GLM-Z1-9B'];
  const P = D.probes;
  const pct = (v) => Math.round(100 * v);
  s.addChart(pres.charts.BAR, [
    { name: 'Frozen probe · Mean-SVD span', labels: ms, values: ms.map((m) => pct(P[m].frozen_alg1)) },
    { name: 'Frozen probe · DiffPCA span', labels: ms, values: ms.map((m) => pct(P[m].frozen_diffpca)) },
    { name: 'Retrained probe (either span)', labels: ms, values: ms.map((m) => pct(Math.min(P[m].retrained_alg1, P[m].retrained_diffpca))) },
    { name: 'Chance (permuted labels)', labels: ms, values: ms.map((m) => pct(P[m].floor)) },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 2.05, w: 7.7, h: 4.35, objectName: 'chart_probes',
    barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 55,
    chartColors: [HX.blue, HX.verm, HX.retr, HX.pale],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0',
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 15,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0', dataLabelFontSize: 12, dataLabelColor: HX.ink,
  }));
  [['Frozen, Mean-SVD span', HX.blue], ['Frozen, DiffPCA span', HX.verm], ['Retrained, either span', HX.retr], ['Chance', HX.pale]].forEach(([l, col], i) => {
    const x = 0.7 + [0, 2.15, 4.2, 6.35][i];
    s.addShape(pres.shapes.RECTANGLE, { x, y: 1.66, w: 0.18, h: 0.18, fill: { color: col }, line: { type: 'none' } });
    txt(s, l, { x: x + 0.25, y: 1.58, w: 1.9, h: 0.34, fontSize: 13, color: HX.ink, valign: 'middle' });
  });
  txt(s, 'Language-ID accuracy (%), 11 classes · rank-10 span fully projected out (λ = 1) at each model’s trough', { x: 0.6, y: 6.45, w: 7.7, h: 0.5, fontSize: 12, color: HX.muted });

  const minR = Math.min(...ms.map((m) => P[m].retrained_min_all_cells));
  txt(s, '≥ ' + (Math.floor(1000 * minR) / 10).toFixed(1) + '%', { x: 8.75, y: 1.6, w: 3.95, h: 0.9, fontFace: HEAD, fontSize: 50, bold: true, color: HX.retr, valign: 'middle' });
  txt(s, 'retrained-probe accuracy at every tested layer, rank and strength, in all four models', { x: 8.75, y: 2.5, w: 3.9, h: 0.8, fontSize: 15, color: HX.ink });
  rbox(s, { x: 8.75, y: 3.5, w: 3.95, h: 1.55, fill: { color: HX.panel } });
  txt(s, [
    { text: 'Frozen probe: ', options: { bold: true } }, { text: 'the old boundary, which breaks.', options: { breakLine: true } },
    { text: 'Retrained probe: ', options: { bold: true } }, { text: 'a new linear boundary still separates the languages.', options: {} },
  ], { x: 8.95, y: 3.62, w: 3.6, h: 1.33, fontSize: 14, color: HX.ink, valign: 'middle', paraSpaceAfter: 4 });
  rbox(s, { x: 8.75, y: 5.25, w: 3.95, h: 1.25, fill: { color: HX.tAmber } });
  txt(s, [{ text: 'Decodable is not the same as used. ', options: { bold: true } }, { text: 'Language survives projection; this does not show how generation uses it.', options: {} }], { x: 8.95, y: 5.35, w: 3.6, h: 1.05, fontSize: 14, color: HX.ink, valign: 'middle' });
}
notes(s, '12 Remove: the answer', {
  secs: 50,
  say: `It can. We project out a rank-ten span completely at each model's trough, then train an eleven-way language classifier.
A frozen probe, trained before the edit, keeps its old decision boundary, and projection breaks it: 24 to 49 percent for three of four models, against 9 percent chance. But a retrained probe simply finds a new boundary: 100 percent. Across every layer, rank and strength, in all four models, it never drops below 99.7.
So nothing collapses. Language stays linearly separable outside the span. One caution: decodable is not the same as used. This shows the information survives, not how generation uses it.`,
  ask: `- The Pooled control (no language labels) disrupts the frozen probe about as much (36% / 19% / 29% on Qwen2.5 / Qwen3 / GLM), while a random span leaves it at 100%. So frozen-probe sensitivity reflects structured variance, not necessarily language-specific content.
- The strongest frozen-probe failures are at layers 0-1, not at the capture trough: geometric alignment and readout sensitivity do not pick out the same layer.
- Protocol: logistic regression (C = 1.0), 5-fold GroupKFold over the 250 MGSM problems with all 11 translations kept together; subspaces fit on all 7,500 MATH problems.
- This is a containment test, not concept erasure in the LEACE sense.`,
  src: `results/E10/<model>/E10_probe_erasure_<model>.csv. Paper Section 5, Figure 2, Appendix D.`,
});

// ================================================================= 13. IMPROVE: THE DESIGN
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q3  ·  IMPROVE  ·  THE DESIGN', { placeholder: 'kicker' });
s.addText('Suppress mid-network, amplify late: does it help?', { placeholder: 'title' });
{
  txt(s, 'Zhao et al.’s schedule, on the prompt tokens during generation', { x: 0.6, y: 1.55, w: 6.8, h: 0.35, fontSize: 15, bold: true, color: HX.ink });
  txt(s, 'prompt', { x: 0.6, y: 2.72, w: 0.7, h: 0.3, fontSize: 13, color: HX.muted, valign: 'middle' });
  layerStrip(s, 1.35, 2.62, 5.3, 0.48, ['suppress (λ = +0.3)', 'amplify (λ = −0.3)']);
  txt(s, 'answer', { x: 6.75, y: 2.72, w: 0.7, h: 0.3, fontSize: 13, color: HX.muted, valign: 'middle' });
  txt(s, 'Qwen2.5-7B-Instruct, layers 0–27', { x: 1.35, y: 3.4, w: 5.3, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });
  rbox(s, { x: 0.6, y: 3.95, w: 6.8, h: 1.0, fill: { color: HX.panel } });
  txt(s, [{ text: 'Operating point: ', options: { bold: true } }, { text: 'Qwen2.5-7B-Instruct on MGSM, 11 languages × 250 problems, greedy decoding, 512-token cap.', options: {} }], { x: 0.8, y: 3.95, w: 6.4, h: 1.0, fontSize: 15, color: HX.ink, valign: 'middle' });
  rbox(s, { x: 0.6, y: 5.2, w: 6.8, h: 1.4, fill: { color: HX.tBlue } });
  txt(s, 'Are gains coincidental, or do they survive with a pattern across choices?', { x: 0.85, y: 5.2, w: 6.3, h: 1.4, fontFace: HEAD, fontSize: 20, italic: true, color: HX.ink, valign: 'middle' });

  txt(s, 'What we vary: 37 configurations', { x: 7.75, y: 1.55, w: 4.95, h: 0.35, fontSize: 17, bold: true, color: HX.ink });
  const axes = [
    ['How is the subspace built?', 'Mean-SVD  ·  DiffPCA'],
    ['How many directions?', 'rank 1  ·  4  ·  10  ·  32'],
    ['How is it edited?', 'projection  ·  oblique (LEACE-style)  ·  Wiener-style'],
    ['How hard?', 'dose 0.5×  ·  1×  ·  1.5×  ·  2× the reference'],
  ];
  axes.forEach(([q, a], i) => {
    const y = 1.98 + i * 1.1;
    rbox(s, { x: 7.75, y, w: 4.95, h: 1.0, fill: { color: HX.panel } });
    txt(s, q, { x: 7.95, y: y + 0.1, w: 4.6, h: 0.3, fontSize: 13, bold: true, color: HX.slate });
    txt(s, a, { x: 7.95, y: y + 0.42, w: 4.6, h: 0.48, fontSize: 15, color: HX.ink, valign: 'middle' });
  });
  txt(s, 'A cross around Zhao et al.’s reference (Mean-SVD, rank 10, projection, 1×): rank varies at 1×, dose at rank 10. Doses calibrated on MATH.', { x: 7.75, y: 6.35, w: 4.95, h: 0.55, fontSize: 11, color: HX.muted });
}
notes(s, '13 Improve: the design', {
  secs: 40,
  say: `Question three: improve. Does Zhao et al.'s schedule, suppressing in the middle and amplifying near the output, actually help? Any single configuration can win by chance, so we vary the choices and look for gains that hold up as a pattern.
An edit is a construction, Mean-SVD or DiffPCA, and an operator: plain projection, LEACE-style or Wiener-style. For each pairing we vary the rank, from one to 32, and the dose, from half to twice the reference. That's 37 configurations, on Qwen2.5-7B with MGSM.`,
  ask: `- Why 37 and not a full factorial? It is a cross around the reference: rank varies at the reference dose, dose varies at rank 10. Mean-SVD stops at rank 10, and Mean-SVD Wiener has no rank knob: 6 + 6 + 4 + 7 + 7 + 7 = 37 (paper Appendix B.2).
- "Reference" means our single fixed +0.3 / -0.3 schedule for every language, one point inside Zhao et al.'s coefficient grid; it is not a universal setting they report.
- Operators: projection removes UU^T h; the oblique operator whitens with the pooled covariance before removing the span (LEACE-style); the Wiener-style operator shrinks each direction by its estimated language signal-to-noise ratio.
- Doses target 0.5x, 1.5x and 2x the reference edit energy on MATH activations; no MGSM outcome was seen.
- Edits act on prompt tokens during prefill and are removed before decoding.`,
  src: `Paper Section 6.1, Appendix B.2 and C; src/e9_grid.py in the release.`,
});

// ================================================================= 11. JOINT ACCURACY
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q3  ·  IMPROVE  ·  THE METRIC', { placeholder: 'kicker' });
s.addText('Right answer, wrong language: did the task succeed?', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.6, w: 4.3, h: 3.0, fill: { color: HX.tSw } });
  langTag(s, 'SW', 0.82, 1.8, HX.sw);
  txt(s, 'The robe problem, asked in Swahili', { x: 1.5, y: 1.8, w: 3.3, h: 0.34, fontSize: 14, bold: true, color: HX.muted, valign: 'middle' });
  txt(s, PROB.sw, { x: 0.82, y: 2.3, w: 3.9, h: 1.6, fontSize: 17, color: HX.ink });
  txt(s, [{ text: 'Correct answer: ', options: { color: HX.muted } }, { text: '3', options: { bold: true } }], { x: 0.82, y: 4.05, w: 3.9, h: 0.4, fontSize: 16, color: HX.ink });
  txt(s, 'Accuracy counts B as a success.\nJoint accuracy does not.', { x: 0.6, y: 4.95, w: 4.3, h: 1.0, fontFace: HEAD, fontSize: 21, bold: true, color: HX.ink });

  txt(s, 'ILLUSTRATIVE RESPONSES, WRITTEN FOR THIS TALK (NOT MODEL OUTPUTS)', { x: 5.3, y: 1.6, w: 7.4, h: 0.3, fontSize: 11, bold: true, color: HX.verm, charSpacing: 0.5 });
  const resp = [
    ['A', '2 + 2 = 4. Jibu ni 4.', 'Swahili', [false, true, false]],
    ['B', '2 + 1 = 3. The answer is 3.', 'English', [true, false, false]],
    ['C', '2 + 1 = 3. Jibu ni 3.', 'Swahili', [true, true, true]],
  ];
  const heads = ['Correct', 'Swahili', 'Joint'];
  heads.forEach((h, j) => txt(s, h, { x: 9.55 + j * 1.05, y: 1.98, w: 1.0, h: 0.3, fontSize: 13, bold: true, color: HX.muted, align: 'center' }));
  resp.forEach(([L, text, lang, marks], i) => {
    const y = 2.35 + i * 1.13;
    rbox(s, { x: 5.3, y, w: 7.4, h: 0.98, fill: { color: i === 2 ? HX.tGreen : HX.panel } });
    numBadge(s, L, 5.72, y + 0.49, 0.27, HX.slate, { fontSize: 16 });
    txt(s, text, { x: 6.2, y: y + 0.1, w: 3.3, h: 0.5, fontSize: 18, color: HX.ink, valign: 'middle' });
    txt(s, 'in ' + lang, { x: 6.2, y: y + 0.56, w: 3.3, h: 0.32, fontSize: 13, color: HX.muted });
    marks.forEach((ok, j) => {
      txt(s, ok ? '✓' : '✗', { x: 9.55 + j * 1.05, y: y + 0.19, w: 1.0, h: 0.6, fontSize: 24, bold: true, color: ok ? HX.green : HX.verm, align: 'center', valign: 'middle' });
    });
  });
  rbox(s, { x: 5.3, y: 5.85, w: 7.4, h: 0.85, fill: { color: HX.white }, line: { color: HX.axis, width: 1 } });
  [['Accuracy', HX.amber, 'correct answer'], ['Fidelity', HX.violet, 'in the problem’s language'], ['Joint', HX.green, 'both, on the same response']].forEach(([k, col, d], j) => {
    txt(s, [{ text: k, options: { bold: true, color: col, breakLine: true } }, { text: d, options: {} }], { x: 5.5 + j * 2.4, y: 5.9, w: 2.3, h: 0.75, fontSize: 14, color: HX.ink, valign: 'middle' });
  });
}
notes(s, '14 Joint accuracy', {
  secs: 40,
  say: `Before the results, one metric. Here's the robe problem again, asked in Swahili, with three responses I wrote for illustration.
A stays in Swahili but gets the arithmetic wrong. B gets three, but answers in English. C gets three, in Swahili.
Accuracy counts B as a success. But someone who asked in Swahili didn't get a Swahili answer: the task quietly changed. So we also score joint accuracy: correct and in the problem's language, on the same response. Only C passes.`,
  ask: `- Answer extraction: after any visible reasoning block, native digits mapped to ASCII, last localized answer-field number compared numerically.
- Language ID after stripping math: Unicode script for script-distinct languages (kana -> Japanese; Han, Cyrillic, Bengali, Telugu, Thai); langdetect (seed 0) among de/en/es/fr/sw for Latin script, minimum 8 letters. Unidentifiable responses count as failures (strict).
- Swahili text of A and C: "Jibu ni 4/3" = "The answer is 4/3". Problem text is MGSM item 1, verbatim.`,
  extra: `NOTE FOR THE NEXT PASS: real per-response outputs are not in the public release (it ships aggregates only), so this example is invented and labeled as such. Swap in a real response pair only if one is released with the paper.`,
  src: `Paper Section 6.3 and Appendix C.1.`,
});

// ================================================================= 12. GRID SCATTER
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q3  ·  IMPROVE', { placeholder: 'kicker' });
s.addText('Most accuracy gains come with language drift', { placeholder: 'title' });
{
  const box = { x: 0.6, y: 1.95, w: 7.9, h: 4.25 };
  const lay = { x: 0.1, y: 0.03, w: 0.87, h: 0.85 };
  const XR = [-60, 5], YR = [-16, 6];
  const shown = arms.filter(([, v]) => v.dA >= YR[0]);
  const off = arms.filter(([, v]) => v.dA < YR[0]);
  const xs = shown.map(([, v]) => r2(v.dF));
  const pick = (f) => shown.map(([k, v]) => (f(k, v) ? r2(v.dA) : null));
  const isAccBest = (k) => k === 'e9_alg1_proj_r10_d050';
  const isJointBest = (k) => k === 'e9_alg1_proj_r1_d100';
  s.addChart(pres.charts.SCATTER, [
    { name: 'Change in language fidelity (pts)', values: xs },
    { name: 'No accuracy gain', values: pick((k, v) => v.dA <= 0) },
    { name: 'Accuracy gain only', values: pick((k, v) => v.dA > 0 && v.dJ <= 0 && !isAccBest(k)) },
    { name: 'Joint gain', values: pick((k, v) => v.dJ > 0 && !isJointBest(k)) },
    { name: 'Highest accuracy', values: pick((k) => isAccBest(k)) },
    { name: 'Best joint', values: pick((k) => isJointBest(k)) },
  ], Object.assign(chartBase(), {
    x: box.x, y: box.y, w: box.w, h: box.h, objectName: 'chart_grid', layout: lay,
    chartColors: [HX.pt, HX.amber, HX.green, HX.amber, HX.green], lineSize: 0, lineDataSymbol: 'circle', lineDataSymbolSize: 9,
    catAxisMinVal: XR[0], catAxisMaxVal: XR[1], catAxisMajorUnit: 10, valAxisMinVal: YR[0], valAxisMaxVal: YR[1], valAxisMajorUnit: 2,
    catGridLine: { color: HX.grid, size: 0.75 }, catAxisLineShow: false,
  }));
  CHART_STYLES.chart_grid = { tickLblPos: 'low', series: [
    { color: HX.pt, line: false, symbol: 'circle', size: 9 },
    { color: HX.amber, line: false, symbol: 'diamond', size: 11 },
    { color: HX.green, line: false, symbol: 'triangle', size: 11 },
    { color: HX.amber, line: false, symbol: 'diamond', size: 15, edge: HX.ink, edgeWidth: 1.25 },
    { color: HX.green, line: false, symbol: 'triangle', size: 15, edge: HX.ink, edgeWidth: 1.25 },
  ] };
  const M = plotMap(box, lay, XR, YR);
  // zero lines
  arrow(s, M.px, M.Y(0), M.px + M.pw, M.Y(0), HX.muted, 1, { head: false });
  arrow(s, M.X(0), M.py, M.X(0), M.py + M.ph, HX.muted, 1, { head: false });
  // annotations with leader lines
  const ax = M.X(ACC_BEST.dF), ay = M.Y(ACC_BEST.dA);
  txt(s, [{ text: 'Highest accuracy', options: { bold: true, breakLine: true } }, { text: `${sgn(ACC_BEST.dA)} acc · ${sgn(ACC_BEST.dF, 1)} fidelity`, options: {} }], { x: ax - 1.1, y: ay - 0.64, w: 2.2, h: 0.48, fontSize: 13, color: HX.ink, align: 'center', valign: 'bottom' });
  const jx = M.X(JOINT_BEST.dF), jy = M.Y(JOINT_BEST.dA);
  txt(s, [{ text: 'Best joint', options: { bold: true, breakLine: true } }, { text: `${sgn(JOINT_BEST.dA)} acc · ${sgn(JOINT_BEST.dF, 1)} fid.`, options: {} }], { x: jx - 0.8, y: jy - 0.62, w: 1.6, h: 0.48, fontSize: 13, color: HX.ink, align: 'center', valign: 'bottom' });
  if (ax + 1.1 > jx - 0.8) throw new Error('grid labels overlap');
  // axis titles
  txt(s, 'Change in response-language fidelity (points)', { x: M.px, y: box.y + box.h + 0.02, w: M.pw, h: 0.3, fontSize: 13, color: HX.muted, align: 'center' });
  txt(s, 'Change in accuracy (points)', { x: 0.6, y: 1.55, w: 4, h: 0.3, fontSize: 13, color: HX.muted, valign: 'middle' });
  // legend
  txt(s, `Each point: one configuration, Qwen2.5-7B-Instruct on MGSM, averaged over 11 languages × 250 problems, change vs. no intervention. Not shown: ${off.length} DiffPCA rank-32 configurations (accuracy ${sgn(Math.max(...off.map(([, v]) => v.dA)), 0)} to ${sgn(Math.min(...off.map(([, v]) => v.dA)), 0)} pts).`, { x: 0.6, y: 6.5, w: 7.9, h: 0.45, fontSize: 11, color: HX.muted });

  // right column
  txt(s, `${nAccUp} of 37`, { x: 8.95, y: 1.65, w: 3.75, h: 0.85, fontFace: HEAD, fontSize: 46, bold: true, color: HX.amber, valign: 'middle' });
  txt(s, 'configurations raise accuracy', { x: 8.95, y: 2.5, w: 3.75, h: 0.4, fontSize: 16, color: HX.ink });
  txt(s, `${jointUp.length} of 37`, { x: 8.95, y: 3.15, w: 3.75, h: 0.85, fontFace: HEAD, fontSize: 46, bold: true, color: HX.green, valign: 'middle' });
  txt(s, 'raise joint accuracy, all of them rank 1, the smallest edits', { x: 8.95, y: 4.0, w: 3.75, h: 0.65, fontSize: 16, color: HX.ink });
  rbox(s, { x: 8.95, y: 4.85, w: 3.75, h: 2.0, fill: { color: HX.panel } });
  const lg = [['circle', HX.pt, 'no accuracy gain'], ['diamond', HX.amber, 'accuracy gain only'], ['triangle', HX.green, 'joint gain']];
  lg.forEach(([shp, col, label], i) => {
    const y = 4.98 + i * 0.32;
    const sh = shp === 'circle' ? pres.shapes.OVAL : shp === 'diamond' ? pres.shapes.DIAMOND : pres.shapes.ISOSCELES_TRIANGLE;
    s.addShape(sh, { x: 9.2, y: y + 0.07, w: 0.17, h: 0.17, fill: { color: col }, line: { type: 'none' } });
    txt(s, label, { x: 9.5, y, w: 3.0, h: 0.3, fontSize: 14, color: HX.ink, valign: 'middle' });
  });
  txt(s, [
    { text: 'Up', options: { bold: true } }, { text: ' = more correct answers', options: { breakLine: true } },
    { text: 'Left', options: { bold: true } }, { text: ' = more answers leave the problem’s language', options: {} },
  ], { x: 9.2, y: 5.98, w: 3.4, h: 0.8, fontSize: 14, color: HX.ink, valign: 'top' });
}
notes(s, '15 Grid', {
  secs: 50,
  say: `Here's the grid. Each point is one configuration, averaged over eleven languages, plotted as a change from no intervention. Up means more correct answers. Left means more answers leave the problem's language.
Twelve of 37 configurations raise accuracy. But look how many sit far to the left: they lose ten, twenty, even forty points of fidelity. The highest-accuracy configuration gains about three points and gives up nineteen points of fidelity.
Only three raise joint accuracy, the green triangles. All three sit near zero fidelity change, and all are rank one, the smallest edits in the grid.`,
  ask: `- Across the 407 configuration-language cells, 152 have positive accuracy changes and 110 positive joint changes; pooled over languages that is 12 and 3 of 37.
- Truncation: the grid uses a 512-token cap. Baseline Telugu and Bengali responses hit it 78.8% and 36.8% of the time; 112 of 407 cells change truncation by more than 5 points vs. baseline (a sensitivity flag, not a correction).
- Paper Figure 4 gives joint accuracy for all 37 configurations: all three nominal gains are rank 1, and losses grow with rank and with dose.`,
  src: `results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv (pool = all11; d_correct_vs_clean, d_fid_strict_vs_clean, d_joint_vs_clean). Paper Figure 3.`,
});

// ================================================================= 15a. ACROSS CHOICES
function heatmapTable(slide, objectName, y) {
  const fams = [['alg1', 'proj', 'Mean-SVD · projection'], ['alg1', 'leace', 'Mean-SVD · oblique'], ['alg1', 'wiener', 'Mean-SVD · Wiener'], ['diffpca', 'proj', 'DiffPCA · projection'], ['diffpca', 'leace', 'DiffPCA · oblique'], ['diffpca', 'wiener', 'DiffPCA · Wiener']];
  const colsK = [['r1_d100', 'rank 1'], ['r4_d100', 'rank 4'], ['r10_d100', 'rank 10 (ref.)'], ['r32_d100', 'rank 32'], ['r10_d050', '0.5× dose'], ['r10_d150', '1.5× dose'], ['r10_d200', '2× dose']];
  const shade = (v) => {
    if (v > 0) return v >= 1 ? 'A8DCC4' : 'DCF0E6';
    const a = Math.min(1, -v / 30);
    const lerp = (c0, c1) => Math.round(c0 + (c1 - c0) * a);
    const hx = (n) => n.toString(16).padStart(2, '0').toUpperCase();
    return hx(lerp(0xFB, 0xC2)) + hx(lerp(0xEE, 0x4A)) + hx(lerp(0xE8, 0x3D));
  };
  const header = [{ text: 'Change in joint accuracy (pts)', options: { bold: true, color: HX.muted, fontSize: 12 } }].concat(colsK.map(([, l]) => ({ text: l, options: { bold: true, align: 'center', color: HX.ink, fontSize: 13 } })));
  const body = fams.map(([b, o, name]) => [{ text: name, options: { bold: true, color: HX.ink } }].concat(colsK.map(([k]) => {
    const v = G[`e9_${b}_${o}_${k}`];
    if (!v) return { text: '—', options: { align: 'center', color: HX.pale, fill: { color: 'F6F8F5' } } };
    const strong = v.dJ < -18;
    return { text: sgn(v.dJ, 1), options: { align: 'center', bold: v.dJ > 0, color: strong ? HX.white : HX.ink, fill: { color: shade(v.dJ) } } };
  })));
  slide.addTable([header].concat(body), {
    x: 0.6, y, w: 12.1, colW: [2.65, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35, 1.35], rowH: 0.6, fontFace: BODY, fontSize: 15, valign: 'middle',
    border: { type: 'solid', color: HX.white, pt: 2 }, objectName,
  });
}
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q3  ·  IMPROVE  ·  ACROSS CHOICES', { placeholder: 'kicker' });
s.addText('The only pattern: bigger edits cost more', { placeholder: 'title' });
heatmapTable(s, 'table_grid_main', 1.65);
txt(s, 'Change in joint accuracy vs. no intervention (points). Rank columns use the reference dose; dose columns use rank 10 ("rank 10 (ref.)" is the 1× dose). Green: above no intervention. Dashes: configurations that do not exist. Qwen2.5-7B-Instruct, MGSM, 11 languages × 250 problems.', { x: 0.6, y: 6.0, w: 12.1, h: 0.75, fontSize: 12, color: HX.muted });
notes(s, '16 Across choices', {
  secs: 35,
  say: `Is there a pattern? This is the whole grid in joint accuracy. Rows are construction and operator; columns raise the rank, then the dose.
One pattern holds everywhere: bigger edits cost more. Joint accuracy falls with rank and with dose for every construction and operator, down to minus 57 for DiffPCA at rank 32. The only green cells are rank one, and two of those are a quarter of a point. The losses are predictable. The gains are not.`,
  ask: `- "Broadly": a few neighbours are out of order (Mean-SVD projection is -15.2 at rank 4 but -12.5 at rank 10), but every row ends far below where it starts.
- Rank 1 is a near-minimal edit; the five rank-1 configurations change accuracy with SD 0.76 points, a rough noise floor for this grid.`,
  src: `results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv (pool all11, d_joint_vs_clean). Paper Figure 4; b8_grid.json (rank-1 noise floor).`,
});

// ================================================================= 13. BEST ACC vs BEST JOINT
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('Q3  ·  IMPROVE', { placeholder: 'kicker' });
s.addText('The top accuracy edit loses on joint accuracy', { placeholder: 'title' });
{
  const cats = ['Highest-accuracy edit', 'Best joint edit'];
  s.addChart(pres.charts.BAR, [
    { name: 'Accuracy', labels: cats, values: [r2(ACC_BEST.dA), r2(JOINT_BEST.dA)] },
    { name: 'Language fidelity', labels: cats, values: [r2(ACC_BEST.dF), r2(JOINT_BEST.dF)] },
    { name: 'Joint accuracy', labels: cats, values: [r2(ACC_BEST.dJ), r2(JOINT_BEST.dJ)] },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.55, w: 6.4, h: 4.45, objectName: 'chart_bestpair',
    barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 70,
    chartColors: [HX.amber, HX.violet, HX.green],
    valAxisMinVal: -24, valAxisMaxVal: 8, valAxisMajorUnit: 4, valAxisLabelFormatCode: '+0;"−"0;0',
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 15, catAxisLabelPos: 'low',
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '+0.00;"−"0.00;0.00', dataLabelFontSize: 13, dataLabelColor: HX.ink,
    showLegend: true, legendPos: 't', legendFontSize: 14, legendColor: HX.ink,
  }));
  txt(s, 'Change vs. no intervention, points · both edits are Mean-SVD projections', { x: 0.6, y: 6.0, w: 6.4, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });
  txt(s, 'Highest accuracy: rank 10, half the reference dose.   Best joint: rank 1, reference dose.', { x: 0.6, y: 6.3, w: 6.4, h: 0.5, fontSize: 12, color: HX.muted, align: 'center' });

  const f = (v) => v.toFixed(2);
  const hdr = (t) => ({ text: t, options: { bold: true, color: HX.muted, fontSize: 13, align: 'right' } });
  const rowT = (name, v, hl) => [
    { text: name, options: { bold: hl, color: HX.ink } },
    { text: f(v.acc), options: { align: 'right', color: HX.ink } },
    { text: f(v.fid), options: { align: 'right', color: HX.ink } },
    { text: f(v.joint), options: { align: 'right', bold: true, color: hl ? HX.green : HX.ink } },
  ];
  s.addTable([
    [{ text: '%', options: { color: HX.muted, fontSize: 13 } }, hdr('Accuracy'), hdr('Fidelity'), hdr('Joint')],
    rowT('No intervention', CLEAN),
    rowT('Highest-accuracy edit', ACC_BEST),
    rowT('Best joint edit', JOINT_BEST, true),
  ], {
    x: 7.4, y: 1.6, w: 5.3, colW: [2.3, 1.0, 1.0, 1.0], rowH: 0.4, fontFace: BODY, fontSize: 15, color: HX.ink, margin: [0.03, 0.06, 0.03, 0.06],
    border: { type: 'solid', color: HX.grid, pt: 0.75 }, objectName: 'table_bestpair',
  });
  rbox(s, { x: 7.4, y: 3.5, w: 5.3, h: 3.0, fill: { color: HX.panel } });
  txt(s, 'How many of 37 beat no intervention on joint accuracy?', { x: 7.6, y: 3.62, w: 4.95, h: 0.62, fontSize: 16, bold: true, color: HX.ink });
  txt(s, [
    { text: `Three, nominally: ${jointUp.map((v) => sgn(v)).join(', ')} points.`, options: { breakLine: true } },
    { text: `Only ${sgn(JOINT_BEST.dJ)} has a 95% CI above zero [${sgn(JOINT_BEST.dJ_lo)}, ${sgn(JOINT_BEST.dJ_hi)}] and survives Holm correction (p = ${holmP}).`, options: { breakLine: true } },
    { text: 'All were chosen and scored on the same 250 problems: descriptive, not independently confirmed.', options: { bold: true } },
  ], { x: 7.6, y: 4.28, w: 4.95, h: 2.15, fontSize: 15, color: HX.ink, paraSpaceAfter: 6 });
}
notes(s, '17 Best accuracy vs best joint', {
  secs: 50,
  say: `Now the two labeled configurations side by side. Both are Mean-SVD projections.
The highest-accuracy edit, rank ten at half the dose, gains 2.95 points of accuracy. But it loses 19 points of fidelity, so joint accuracy falls by 8.8. More correct answers, but fewer answers to the question as it was asked.
The best joint edit is the simplest: rank one, plain projection. Accuracy rises 1.7, fidelity barely moves, and joint accuracy rises 1.6 points. It's the only gain whose interval excludes zero, and it survives Holm correction. But we chose it inside this grid, on the same 250 problems, so it needs independent confirmation.`,
  ask: `- "The abstract says only one intervention improves joint accuracy": read that as "only one improves it significantly". The released CSV has three nominally positive deltas (+1.60, +0.29, +0.25); the two small ones are DiffPCA rank-1 configurations (oblique and projection) whose 95% intervals include zero and which do not survive Holm.
- Lower-resource languages only (bn, sw, te, th): the same edit gives +1.40 joint, 95% CI [-0.80, +3.60], Holm p = 1.0. Higher-resource seven: +1.71 [+0.34, +3.09], Holm p = 0.068.
- Statistics: 4,000 paired bootstrap replicates over the 250 problem indices; pointwise 95% intervals; Holm across the 37 arms per metric and pool.
- Noise: the five rank-1 configurations are near-minimal edits; their accuracy changes have SD 0.76 points, and the bootstrap over problems does not capture greedy-decode reshuffling. Another reason to want held-out confirmation.
- Absolute numbers: no intervention 62.80 / 99.82 / 62.62; highest-accuracy 65.75 / 80.58 / 53.82; best joint 64.47 / 99.31 / 64.22 (accuracy / fidelity / joint, %).`,
  src: `results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv: e9_alg1_proj_r10_d050 and e9_alg1_proj_r1_d100 vs clean (pool all11; also high, low). Noise floor: paper/workshop/numbers/b8_grid.json (rank1_noise_floor). Paper Table 1, Appendix C.2-C.3.`,
});

// ================================================================= 14. PROMPT CONTROL
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('CONTROL  ·  NO ACTIVATION EDIT', { placeholder: 'kicker' });
s.addText('Prompt language alone reproduces the trade-off', { placeholder: 'title' });
{
  const row = (y, label, parts) => {
    txt(s, label, { x: 0.6, y, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
    parts.forEach(([t, fill, bold], i) => {
      const yy = y + 0.42 + i * 0.6;
      s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: 0.6, y: yy, w: 4.9, h: 0.5, fill: { color: fill }, line: { type: 'none' }, fontFace: BODY, fontSize: 15, bold: !!bold, color: HX.ink, align: 'left', valign: 'middle', margin: [0, 0.15, 0, 0.15] });
    });
  };
  row(1.6, 'Native prompt', [['8 worked examples in Swahili', HX.tSw], ['Test problem in Swahili', HX.tSw], ['Answer cue in Swahili', HX.tSw]]);
  row(4.05, 'English switch', [['8 worked examples in English', HX.tSky, true], ['Test problem in Swahili (unchanged)', HX.tSw], ['Answer cue in English', HX.tSky, true]]);

  const order = [['Qwen2.5-7B-Instruct', 'Qwen2.5'], ['Qwen3-8B_think', 'Qwen3 (think)'], ['Qwen3-8B_nothink', 'Qwen3 (no think)'], ['DeepSeek-R1-Distill-Qwen-7B', 'R1-Distill'], ['GLM-Z1-9B-0414_glm-v2-seed0', 'GLM-Z1']];
  const PS = D.prompt_switch;
  const labels = order.map(([, l]) => l);
  s.addChart(pres.charts.BAR, [
    { name: 'Accuracy', labels, values: order.map(([k]) => r1(PS[k].en.accuracy)) },
    { name: 'Joint accuracy', labels, values: order.map(([k]) => r1(PS[k].en.joint)) },
  ], Object.assign(chartBase(), {
    x: 5.85, y: 1.55, w: 6.85, h: 4.55, objectName: 'chart_promptswitch',
    barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 60,
    chartColors: [HX.amber, HX.green],
    valAxisMinVal: -70, valAxisMaxVal: 10, valAxisMajorUnit: 10, valAxisLabelFormatCode: '+0;"−"0;0',
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 13, catAxisLabelPos: 'low',
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '+0.0;"−"0.0;0.0', dataLabelFontSize: 12, dataLabelColor: HX.ink,
    showLegend: true, legendPos: 't', legendFontSize: 14, legendColor: HX.ink,
  }));
  txt(s, 'English switch vs. each model’s native prompt, points, averaged over nine languages (all but English and Chinese)', { x: 5.85, y: 6.1, w: 6.85, h: 0.45, fontSize: 12, color: HX.muted, align: 'center' });
  txt(s, 'Generation settings differ from the edit grid: compare within a model only. A similar trade-off does not imply a shared mechanism.', { x: 0.6, y: 6.55, w: 12.1, h: 0.4, fontSize: 13, italic: true, color: HX.verm });
}
notes(s, '18 Prompt control', {
  secs: 50,
  say: `Is this trade-off specific to activation editing? We tried it with no edit at all. The test problem stays in its own language, but the eight worked examples and the answer cue switch to English.
Amber is the change in accuracy, green the change in joint accuracy, averaged over nine languages. Accuracy rises in every model, one to two points, six and a half for GLM. Joint accuracy collapses: minus 40 for Qwen2.5, minus 53 to 65 for Qwen3, minus 56 for GLM; R1-Distill least, about minus seven.
So context alone reproduces the pattern. Caveat: settings differ from the grid, and a similar trade-off doesn't mean a shared mechanism.`,
  ask: `- Chinese switch, same nine languages: accuracy +3.4 / -1.7 / +0.4 / +2.6 / -0.3 and joint -58 / -63 / -38 / -9 / -53 (Qwen2.5, Qwen3 think, Qwen3 no-think, R1-Distill, GLM).
- Fidelity under the English switch: -65 (Qwen2.5), -80 / -72 (Qwen3), -22 (R1-Distill), -77 (GLM).
- Translate-test (the problem itself in English) adds 14-33 accuracy points, but nearly every answer then leaves the problem's language.
- Changing only the answer cue (examples already in English) adds 2.2 points of accuracy on Qwen2.5.
- Protocols: Qwen2.5 greedy at 1,024 tokens; Qwen3, R1-Distill and GLM sampled at 16,384 tokens; GLM shown at seed 0 (paper Appendix E also reports seed 1).
- Paper Table 2 sets these beside Zhao et al.'s reported gains (+0.94 to +2.40 accuracy). That comparison is diagnostic, not a leaderboard.`,
  src: `paper/workshop/numbers/intervention_prompt_comparison.json (nine-language pivots; joint from results/E8/promptctl_joint_* and recovered Qwen3 files). Paper Section 7, Table 2, Appendix E.`,
});

// ================================================================= 18a. PROMPT ENGINEERING
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('CONTROL  ·  PROMPT ENGINEERING', { placeholder: 'kicker' });
s.addText('Asking for the target language restores fidelity', { placeholder: 'title' });
{
  const box = (t, y, fill, bold) => s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, rectRadius: 0.08, x: 0.6, y, w: 4.9, h: 0.46, fill: { color: fill }, line: { type: 'none' }, fontFace: BODY, fontSize: 14, bold: !!bold, color: HX.ink, align: 'left', valign: 'middle', margin: [0, 0.15, 0, 0.15] });
  txt(s, 'English switch', { x: 0.6, y: 1.6, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  box('8 worked examples in English', 2.0, HX.tSky);
  box('Test problem in Swahili', 2.54, HX.tSw);
  box('Answer cue in English', 3.08, HX.tSky);
  txt(s, 'English switch + instruction', { x: 0.6, y: 3.8, w: 4.9, h: 0.35, fontSize: 16, bold: true, color: HX.ink });
  box('“Answer in the problem’s language”', 4.2, HX.tGreen, true);
  box('8 worked examples in English', 4.74, HX.tSky);
  box('Test problem in Swahili', 5.28, HX.tSw);
  box('Answer cue in English', 5.82, HX.tSky);

  const g = D.glm_instruction;
  const mean = (cond, k) => r1((g[0][cond][k] + g[1][cond][k]) / 2);
  const conds = [['clean', 'Native prompt'], ['en_cot', 'English switch'], ['en_cot_target', 'English switch + instruction']];
  s.addChart(pres.charts.BAR, [
    { name: 'Accuracy', labels: conds.map(([, l]) => l), values: conds.map(([c]) => mean(c, 'acc')) },
    { name: 'Language fidelity', labels: conds.map(([, l]) => l), values: conds.map(([c]) => mean(c, 'fid')) },
    { name: 'Joint accuracy', labels: conds.map(([, l]) => l), values: conds.map(([c]) => mean(c, 'joint')) },
  ], Object.assign(chartBase(), {
    x: 5.85, y: 1.55, w: 6.85, h: 4.35, objectName: 'chart_glm_target',
    barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 55,
    chartColors: [HX.amber, HX.violet, HX.green],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisLabelFormatCode: '0',
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 13,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0', dataLabelFontSize: 12, dataLabelColor: HX.ink,
    showLegend: true, legendPos: 't', legendFontSize: 14, legendColor: HX.ink,
  }));
  txt(s, 'GLM-Z1-9B, % over nine languages (all but English and Chinese), mean of two sampling seeds', { x: 5.85, y: 5.9, w: 6.85, h: 0.3, fontSize: 12, color: HX.muted, align: 'center' });
  txt(s, 'Tested on GLM-Z1 only. Fidelity and joint accuracy return to native levels; the accuracy gain over native does not hold across seeds.', { x: 0.6, y: 6.4, w: 12.1, h: 0.5, fontSize: 13, italic: true, color: HX.verm });
}
notes(s, '19 Prompt engineering', {
  secs: 40,
  say: `But the loss isn't inevitable. On GLM-Z1 we kept the English switch and added one sentence: answer in the problem's language.
Fidelity, in violet, had fallen to about 18 percent; the instruction brings it back to 97. Joint accuracy, in green, recovers from 15 to 72, level with the native prompt. So the language that elicits the reasoning and the language of the answer can be partly decoupled.
Two caveats: this is GLM-Z1 only, and it restores fidelity rather than adding accuracy.`,
  ask: `- Per seed (seed 0 / seed 1), nine languages: accuracy native 70.8 / 74.0, English switch 77.3 / 78.0, with instruction 74.6 / 73.9; fidelity 94.5 / 96.3, 17.8 / 18.9, 97.0 / 97.3; joint 70.4 / 73.8, 14.7 / 15.5, 72.5 / 72.0.
- Chinese switch with the same instruction recovers most but not all of the loss: joint 59.7 / 57.6 against native 70.4 / 73.8.
- Two seeds describe sampling stability; they are not a well-powered uncertainty estimate. We did not optimize the instruction; that would turn the analysis into prompt engineering.`,
  src: `results/E8/promptctl_joint_GLM-Z1-9B-0414_glm-v2-seed{0,1}.csv (clean, en_cot, en_cot_target; nine languages). Paper Section 7 and Appendix E.`,
});

if (WITH_RESULTS) {
// ================================================================= 15. BACK TO THE QUESTION
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('TAKEAWAYS', { placeholder: 'kicker' });
s.addText('Back to the question: does the cheap edit help?', { placeholder: 'title' });
{
  txt(s, 'Modestly at best, and accuracy alone overstates it.', { x: 0.6, y: 1.55, w: 12.1, h: 0.55, fontFace: HEAD, fontSize: 24, italic: true, color: HX.ink, valign: 'middle' });
  const rowsT = [
    ['Capture', 'The subspaces are good coordinate systems for translation-associated variation, not containers of language.'],
    ['Remove', 'Projection breaks a fixed readout; language stays linearly decodable.'],
    ['Improve', 'The best joint gain comes from the smallest edit. The highest-accuracy edit trades the language for the score.'],
  ];
  rowsT.forEach(([h, t], i) => {
    const y = 2.35 + i * 1.22;
    numBadge(s, i + 1, 0.98, y + 0.45, 0.32, HX.slate, { fontSize: 18 });
    txt(s, h, { x: 1.5, y, w: 6.6, h: 0.4, fontSize: 19, bold: true, color: HX.ink });
    txt(s, t, { x: 1.5, y: y + 0.4, w: 6.6, h: 0.7, fontSize: 15, color: HX.ink });
  });
  rbox(s, { x: 8.55, y: 2.3, w: 4.15, h: 3.6, fill: { color: HX.panel } });
  const stat = (y, v, col, l) => {
    txt(s, v, { x: 8.8, y, w: 1.9, h: 0.75, fontFace: HEAD, fontSize: 36, bold: true, color: col, valign: 'middle' });
    txt(s, l, { x: 10.7, y, w: 1.9, h: 0.75, fontSize: 13, color: HX.ink, valign: 'middle' });
  };
  stat(2.45, sgn(JOINT_BEST.dJ), HX.green, 'joint, best edit, all 11 languages');
  stat(3.55, sgn(LOW_JOINT.dJ), HX.green, `same edit, 4 lower-resource languages; CI ${sgn(LOW_JOINT.dJ_lo, 1)} to ${sgn(LOW_JOINT.dJ_hi, 1)}`);
  stat(4.75, sgn(ACC_BEST.dJ), HX.verm, 'joint, highest-accuracy edit');
  txt(s, 'points of joint accuracy vs. no intervention', { x: 8.8, y: 5.5, w: 3.8, h: 0.3, fontSize: 11, color: HX.muted });
  rbox(s, { x: 0.6, y: 6.15, w: 12.1, h: 0.65, fill: { color: HX.tGreen } });
  txt(s, 'Judge multilingual interventions on the whole task: correct, and in the language the user asked in.', { x: 0.85, y: 6.15, w: 11.6, h: 0.65, fontSize: 18, bold: true, color: HX.ink, valign: 'middle' });
}
notes(s, '16 Back to the question', {
  secs: 60,
  say: `So, back to the question we started with: can an inference-time edit, with no weight changes, improve multilingual reasoning? On this evidence: modestly at best, and accuracy alone overstates it.
On capture, the subspaces are good coordinate systems for translation-associated variation, but not containers of language. On removal, projection breaks a fixed readout while language stays decodable. On improvement, the best result deserves its due: a rank-one Mean-SVD projection gains 1.6 points of joint accuracy across eleven languages. It is small, and on the four lower-resource languages alone it is 1.4 points, with an interval that includes zero. Meanwhile, the edit that looked best by accuracy gave up 8.8 points of joint accuracy.
The general lesson: judge multilingual interventions on the whole task, not just the score.`,
  ask: `- Why might the smallest edit do best? One reading (not identified by the grid): a narrow edit perturbs a behaviorally relevant direction while leaving the distributed features that route generation into the requested language; broader removal cuts across features shared by reasoning and language control. The grid points to selectivity rather than strength, but does not establish the mechanism.`,
  src: `results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv (pools all11 and low).`,
});

// ================================================================= 16. LIMITS + OPEN QUESTION
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Results' });
s.addText('SCOPE AND NEXT STEPS', { placeholder: 'kicker' });
s.addText('Limits, and an open question', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.6, w: 5.6, h: 4.95, fill: { color: HX.panel } });
  txt(s, 'What this does not cover', { x: 0.85, y: 1.78, w: 5.1, h: 0.42, fontSize: 19, bold: true, color: HX.ink });
  txt(s, [
    { text: 'Math only: MATH and MGSM', options: { bullet: true, breakLine: true } },
    { text: 'Four models, all 7–9B parameters', options: { bullet: true, breakLine: true } },
    { text: 'Generation grid: one model, one benchmark', options: { bullet: true, breakLine: true } },
    { text: 'Edits on prompt tokens only; 512-token cap (78.8% of baseline Telugu answers truncated)', options: { bullet: true, breakLine: true } },
    { text: 'Configurations chosen and scored on the same 250 problems', options: { bullet: true } },
  ], { x: 0.85, y: 2.4, w: 5.15, h: 4.0, fontSize: 18, color: HX.ink, paraSpaceAfter: 12 });

  rbox(s, { x: 6.55, y: 1.6, w: 6.15, h: 4.95, fill: { color: HX.tBlue } });
  txt(s, 'Open research question', { x: 6.8, y: 1.78, w: 5.7, h: 0.42, fontSize: 19, bold: true, color: HX.ink });
  txt(s, 'Could newer architectures, or other inference-time methods, raise accuracy without trading away the language?', { x: 6.8, y: 2.25, w: 5.7, h: 1.0, fontFace: HEAD, fontSize: 19, italic: true, color: HX.ink });
  const g = D.glm_instruction;
  const cats = ['Native prompt', 'English switch', 'English switch + “answer in the problem’s language”'];
  s.addChart(pres.charts.BAR, [
    { name: 'Seed 0', labels: cats, values: [r1(g[0].clean.joint), r1(g[0].en_cot.joint), r1(g[0].en_cot_target.joint)] },
    { name: 'Seed 1', labels: cats, values: [r1(g[1].clean.joint), r1(g[1].en_cot.joint), r1(g[1].en_cot_target.joint)] },
  ], Object.assign(chartBase(), {
    x: 6.75, y: 3.72, w: 5.8, h: 2.38, objectName: 'chart_glm_instruction',
    barDir: 'col', barGrouping: 'clustered', barGapWidthPct: 60, chartColors: [HX.green, '7CCBB3'],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 50, valAxisHidden: true, valGridLine: { style: 'none' },
    catAxisLabelColor: HX.ink, catAxisLabelFontSize: 12,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0', dataLabelFontSize: 12, dataLabelColor: HX.ink,
    showLegend: true, legendPos: 'r', legendFontSize: 12, legendColor: HX.ink,
  }));
  txt(s, 'One hint: GLM-Z1 joint accuracy (%), nine languages', { x: 6.8, y: 3.42, w: 5.7, h: 0.3, fontSize: 13, bold: true, color: HX.muted });
  txt(s, 'Explicitly asking for the problem’s language restores joint accuracy to near native under the English switch.', { x: 6.8, y: 6.12, w: 5.7, h: 0.4, fontSize: 12, color: HX.muted });
}
notes(s, '17 Limits and open question', {
  secs: 45,
  say: `The limits matter. Everything here is math, on MATH and MGSM. Four models, all 7 to 9 billion parameters. The generation grid covers one model and one benchmark, edits touch prompt tokens only, and long Telugu answers hit our 512-token cap.
That leaves an open research question: could newer architectures, or other inference-time methods, raise accuracy without trading away the language? One hint that the two can be separated: telling GLM-Z1 to answer in the problem's language restores joint accuracy under the English switch, back near native.`,
  ask: `- GLM numbers (joint %, nine languages): native 70.4 / 73.8, English switch 14.7 / 15.5, English switch + instruction 72.5 / 72.0 (seed 0 / seed 1). This is reversible output-language substitution, not an accuracy gain over native prompting. The Chinese-switch version recovers most but not all of the loss (59.7 / 57.6).
- Two seeds describe sampling stability; they are not a well-powered uncertainty estimate.
- Ideas, if asked to be concrete (phrase as questions): edits that act during decoding or condition on the requested output language; feature-level (sparse) edits instead of dense low-rank spans; reasoning models that separate the language of the trace from the language of the answer.`,
  extra: `[OPTIONAL: CONFIRM BEFORE SAYING. Your recording mentions that "to achieve significant performance gains for low-resource languages we at least had to resort to LoRA fine-tuning". That is not in this paper. It matches the co-authors' separate PEFT/LoRA work (branch lrl-math-mech). If you want it, one neutral sentence fits here, e.g. "In separate follow-up work, larger low-resource gains so far have required parameter-efficient fine-tuning." Keep numbers off the slide unless that work is public.]`,
  src: `results/E8/promptctl_joint_GLM-Z1-9B-0414_glm-v2-seed{0,1}.csv (clean, en_cot, en_cot_target; nine languages). Paper Section 7 and Appendix E ("GLM target-language instruction"); Limitations.`,
});

} // WITH_RESULTS

// ================================================================= 20. LIMITATIONS AND FUTURE DIRECTIONS
pres.addSection({ title: 'Close' });
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Close' });
s.addText('LIMITATIONS AND FUTURE DIRECTIONS', { placeholder: 'kicker' });
s.addText('Limits, and a different way to edit', { placeholder: 'title' });
{
  rbox(s, { x: 0.6, y: 1.6, w: 5.3, h: 5.15, fill: { color: HX.panel } });
  txt(s, 'Limitations', { x: 0.85, y: 1.75, w: 4.8, h: 0.4, fontSize: 19, bold: true, color: HX.ink });
  txt(s, [
    { text: 'The full exploratory grid used one model, Qwen2.5-7B-Instruct', options: { bullet: true, breakLine: true } },
    { text: 'Math only: MATH and MGSM', options: { bullet: true, breakLine: true } },
    { text: 'Four models, all 7–9B parameters; whether this holds at larger scale is unclear', options: { bullet: true, breakLine: true } },
    { text: 'Configurations chosen and scored on the same 250 problems', options: { bullet: true } },
  ], { x: 0.85, y: 2.3, w: 4.85, h: 4.2, fontSize: 17, color: HX.ink, paraSpaceAfter: 12 });

  const rx = 6.2, rw = 6.5;
  rbox(s, { x: rx, y: 1.6, w: rw, h: 5.15, fill: { color: HX.tBlue } });
  txt(s, 'Future directions', { x: rx + 0.25, y: 1.75, w: rw - 0.5, h: 0.4, fontSize: 19, bold: true, color: HX.ink });
  txt(s, 'Activation editing looks like a bleak prospect here, and LoRA fine-tuning may still be the most reliable route in most settings.', { x: rx + 0.25, y: 2.2, w: rw - 0.5, h: 0.75, fontSize: 15, color: HX.ink });
  rbox(s, { x: rx + 0.2, y: 3.05, w: rw - 0.4, h: 2.45, fill: { color: HX.white } });
  txt(s, [{ text: 'Weight-space programming', options: { bold: true } }, { text: '  Takehi, Teoh, Zhang & Khattab (2026)', options: { color: HX.muted, fontSize: 12 } }], { x: rx + 0.4, y: 3.15, w: rw - 0.8, h: 0.35, fontSize: 15, color: HX.ink, valign: 'middle' });
  txt(s, 'A frontier LLM reads a model’s weights, diagnoses a failure, and edits the weights directly: no gradients, no new training data.', { x: rx + 0.4, y: 3.52, w: rw - 0.8, h: 0.6, fontSize: 14, color: HX.ink });
  txt(s, '7.9% → 48.1%', { x: rx + 0.4, y: 4.15, w: 2.65, h: 0.55, fontFace: HEAD, fontSize: 26, bold: true, color: HX.green, valign: 'middle' });
  txt(s, 'MATH-500, Qwen3.5-0.8B, after removing one diagnosed direction (0.016% of weights)', { x: rx + 3.05, y: 4.12, w: rw - 3.45, h: 0.62, fontSize: 12, color: HX.ink, valign: 'middle' });
  txt(s, 'Their caveat: the edit removed an obstacle (reasoning loops); it could not add an ability the model lacked.', { x: rx + 0.4, y: 4.82, w: rw - 0.8, h: 0.6, fontSize: 12, italic: true, color: HX.muted });
  txt(s, 'Could a diagnosed, targeted edit lift multilingual reasoning in small models, without new data?', { x: rx + 0.25, y: 5.6, w: rw - 0.5, h: 0.65, fontSize: 15, bold: true, color: HX.ink });
  txt(s, 'Blog post, 2 November 2026: rikiyat.github.io/blog/weight-space-programming (early results, not peer reviewed)', { x: rx + 0.25, y: 6.3, w: rw - 0.5, h: 0.35, fontSize: 10, color: HX.muted });
}
notes(s, '20 Limitations and future directions', {
  secs: 55,
  say: `So, back to our question: can an activation edit, with no weight changes, close the gap? On this evidence, only modestly, and accuracy alone overstates the gain. Judge these interventions on the whole task.
Our limits: one model in the grid, math only, and models of 7 to 9 billion parameters.
LoRA fine-tuning may still be the surest route. But one recent result is striking. Takehi and colleagues at MIT had a frontier LLM read a small model's weights and edit them: no gradients, no data. In Qwen3.5-0.8B it found a direction behind reasoning loops and removed it, and MATH-500 rose from 8 to 48 percent. Like us, they note it removed an obstacle rather than adding an ability. Could a diagnosed edit do the same for multilingual reasoning?`,
  ask: `- What exactly they did (Experiment 8): GPT-6 "Astra" worked in a Python session over Qwen3.5-0.8B's weights, with at most 50 forward passes on GSM8K and MATH training problems and no gradients. It traced looping to a direction written by the MLPs of layers 15 and 19 and subtracted it from 64 output columns in each (131,072 weights). MATH-500 7.9 -> 48.1, GSM8K 13.8 -> 67.1, IFEval 21.0 -> 62.3; answers hitting the token limit fell from 93% to 33%.
- Their counter-example: Gemma 3 270M, which rarely loops, did not improve (MATH-500 moved by about a point at most).
- The link to our results: their edit also removes a single direction, but one diagnosed as the cause of a failure, chosen with feedback, and made in the weights. Our language subspace is a generic removal chosen in advance. Note that long or truncated answers are a big part of the low-resource failures we saw (78.8% of baseline Telugu answers hit our 512-token cap), though we have not checked whether those are loops.
- We did not run LoRA or any fine-tuning in this paper; the LoRA remark is a judgement, not a result.`,
  src: `Takehi, Teoh, Zhang & Khattab (MIT CSAIL), "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights", blog post, 2 November 2026, https://rikiyat.github.io/blog/weight-space-programming/ (Experiment 8 and the Gemma 3 270M follow-up). Limitations: paper Limitations section.`,
});

// ================================================================= 17. THANK YOU
s = pres.addSlide({ masterName: 'DARK_CLOSE', sectionTitle: 'Close' });
s.addText('Thank you', { placeholder: 'title' });
txt(s, 'Questions welcome.', { x: 0.8, y: 2.7, w: 11.7, h: 0.6, fontFace: HEAD, fontSize: 28, color: HX.onDark });
txt(s, [
  { text: 'Code, released results and reproduction guide', options: { color: HX.onDarkMuted, breakLine: true } },
  { text: 'github.com/pungyman/BeyondAccuracy', options: { color: HX.white, bold: true, fontSize: 24 } },
], { x: 0.8, y: 3.9, w: 11.7, h: 1.0, fontSize: 16 });
txt(s, [
  { text: 'Contact', options: { color: HX.onDarkMuted, breakLine: true } },
  { text: 'shaanil.punglia@icloud.com', options: { color: HX.white, bold: true, fontSize: 24 } },
], { x: 0.8, y: 5.05, w: 11.7, h: 1.0, fontSize: 16 });
txt(s, 'Shaanil Punglia  ·  Dadhichi Telwadkar  ·  Vaibhav Rathore  ·  Siddharth Sureka  ·  Neha Bhargava', { x: 0.8, y: 6.25, w: 11.7, h: 0.4, fontSize: 15, color: HX.onDarkMuted });
notes(s, '21 Thank you', {
  secs: 5,
  say: `Thank you. The code is at this link, and my email is on the slide. Questions welcome.`,
});

// ================================================================= REFERENCES (after Thank you; not presented)
// Every work cited on a slide, plus the blog post. Entries follow paper/references.bib; Schut et al. is not
// in the bib and is cited from its arXiv listing. Surnames only; more than five authors -> "et al.".
s = pres.addSlide({ masterName: 'CONTENT', sectionTitle: 'Close' });
s.addText('REFERENCES', { placeholder: 'kicker' });
s.addText('References', { placeholder: 'title' });
{
  const REFS = [
    ['Dumas, Wendler, Veselovsky, Monea & West (2025).', 'Separating Tongue from Thought: Activation Patching Reveals Language-Agnostic Concept Representations in Transformers.', 'ACL 2025.', 'doi:10.18653/v1/2025.acl-long.1536'],
    ['Rimsky et al. (2024).', 'Steering Llama 2 via Contrastive Activation Addition.', 'ACL 2024.', 'doi:10.18653/v1/2024.acl-long.828'],
    ['Schut, Gal & Farquhar (2025).', 'Do Multilingual LLMs Think In English?', 'arXiv preprint.', 'arXiv:2502.15603  ·  Fig. 1 reproduced on slide 3'],
    ['Shi et al. (2023).', 'Language Models Are Multilingual Chain-of-Thought Reasoners.', 'ICLR 2023.', 'openreview.net/forum?id=fR3wGCk-IXp  ·  MGSM'],
    ['Takehi, Teoh, Zhang & Khattab (2026).', 'Sparks of Weight-Space Programming: LLMs Can Natively Read & Write Neural Network Weights.', 'Blog post, MIT CSAIL, 2 November 2026.', 'rikiyat.github.io/blog/weight-space-programming'],
    ['Turner et al. (2023).', 'Steering Language Models With Activation Engineering.', 'arXiv preprint.', 'arXiv:2308.10248'],
    ['Wendler, Veselovsky, Monea & West (2024).', 'Do Llamas Work in English? On the Latent Language of Multilingual Transformers.', 'ACL 2024.', 'doi:10.18653/v1/2024.acl-long.820'],
    ['Zhao, Zhang, Chen, Kawaguchi & Bing (2024).', 'How do Large Language Models Handle Multilingualism?', 'NeurIPS 2024.', 'doi:10.52202/079017-0489'],
    ['Zhao et al. (2025).', 'When Less Language is More: Language–Reasoning Disentanglement Makes LLMs Better Multilingual Reasoners.', 'NeurIPS 2025.', 'arXiv:2505.15257  ·  Fig. 2 reproduced on slide 14'],
  ];
  const runs = [];
  REFS.forEach(([au, title, venue, id], i) => {
    runs.push({ text: au + ' ', options: { bold: true } });
    runs.push({ text: title + ' ', options: {} });
    runs.push({ text: venue + '  ', options: { italic: true } });
    runs.push({ text: id, options: { color: HX.muted, fontSize: 12.5, breakLine: i < REFS.length - 1 } });
  });
  txt(s, runs, { x: 0.6, y: 1.5, w: 12.1, h: 5.45, fontSize: 14.5, color: HX.ink, paraSpaceAfter: 9, valign: 'top' });
}
if (!PUBLIC) s.addNotes('REFERENCES: not presented and untimed. Stay on the Thank-you slide for Q&A; this slide is for readers of the posted deck.');

// ================================================================= BACKUP
if (WITH_BACKUP) {
pres.addSection({ title: 'Backup' });
s = pres.addSlide({ masterName: 'DARK_CLOSE', sectionTitle: 'Backup' });
s.addText('Backup slides', { placeholder: 'title' });
txt(s, [
  { text: '19  Estimators in detail', options: { breakLine: true } },
  { text: '20  Operators, dose and the 37-configuration grid', options: { breakLine: true } },
  { text: '21  Joint accuracy for all 37 configurations', options: { breakLine: true } },
  { text: '22  Pools, significance and truncation', options: { breakLine: true } },
  { text: '23  Capture on MGSM, and capture by rank', options: { breakLine: true } },
  { text: '24  Probe details: strength and controls', options: { breakLine: true } },
  { text: '25  Prompt-control details', options: { breakLine: true } },
  { text: '26  Relation to Zhao et al., and scoring', options: {} },
], { x: 0.8, y: 2.85, w: 11.7, h: 3.8, fontSize: 19, color: HX.onDark, paraSpaceAfter: 6 });
notes(s, 'Backup divider', { say: 'Not shown in the talk. Jump to a backup by typing its number and pressing Enter in Slide Show.' });

// ---- B1 estimators
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  METHOD', { placeholder: 'kicker' });
s.addText('Estimators in detail', { placeholder: 'title' });
{
  const col = (x, head, color, lines) => {
    rbox(s, { x, y: 1.6, w: 5.95, h: 4.3, fill: { color: HX.panel } });
    txt(s, head, { x: x + 0.25, y: 1.75, w: 5.5, h: 0.45, fontSize: 20, bold: true, color });
    txt(s, lines.map((l, i) => ({ text: l, options: { breakLine: i < lines.length - 1 } })), { x: x + 0.25, y: 2.3, w: 5.45, h: 3.5, fontSize: 15, color: HX.ink, paraSpaceAfter: 7 });
  };
  col(0.6, 'Mean-SVD (Zhao et al., Algorithm 1)', HX.blue, [
    'Means: mℓ = average of h over n = 7,500 problems, for each of L = 11 languages; W = [m1 … mL]',
    'Anchor a0 = mean of the columns; SVD of W − a0 gives a rank-r approximation of the means',
    'Refine the shared anchor from the approximation; SVD again',
    'Return the first r left singular vectors as U (r ≤ L − 1 = 10)',
    'Keeps stable offsets between languages; averages away individual problems',
  ]);
  col(6.75, 'DiffPCA (ours)', HX.verm, [
    'Per-problem mean over its translations: h̄i = average over ℓ of h(i, ℓ)',
    'Residual R(i, ℓ) = h(i, ℓ) − h̄i, normalized: z = R / max(‖R‖, ε)',
    'Centered PCA over all z; U = top-r components (any rank; up to 100 in geometry, 32 in the grid)',
    'Unit-norm residuals stop a few large activations from dominating',
    'Treats language as recurring within-problem movement, not a population offset',
  ]);
  txt(s, [{ text: 'Capture: ', options: { bold: true } }, { text: 'ρU(v) = ‖Uᵀv‖² / ‖v‖² for a translation vector v, averaged over problems and all 55 language pairs. Controls: Pooled = the same normalized PCA on all activations without residualizing problem identity or using language labels; Random = QR of a seeded Gaussian. Every basis is fitted separately at each layer.', options: {} }], { x: 0.6, y: 6.05, w: 12.1, h: 0.85, fontSize: 13, color: HX.ink });
}
notes(s, 'B1 Estimators', { say: 'Backup for questions on how the subspaces are built.', src: 'Paper Section 3.2, Appendix B.1, Table 4.' });

// ---- B2 operators and grid
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  METHOD', { placeholder: 'kicker' });
s.addText('Operators, dose and the 37-configuration grid', { placeholder: 'title' });
{
  const ops = [
    ['Projection', 'δ(h) = UU^{T}h', 'Zhao et al.’s operator'],
    ['Oblique (LEACE-style)', 'δ(h) = Σ^{1/2} QQ^{T} Σ^{−1/2} (h − μ)', 'Covariance shrunk 0.1 toward scaled identity; with a DiffPCA basis it is an oblique removal without LEACE’s guarantee'],
    ['Wiener-style', 'δ(h) = Σ_{g} (Σ_{g} + Σ_{c} + Σ_{ε})^{−1} (h − μ)', 'Random-effects split h = μ + c(problem) + g(language) + …; shrinks each direction by its language signal-to-noise ratio'],
  ];
  txt(s, 'Every edit: h′ = h − λ · δ(h)', { x: 0.6, y: 1.55, w: 7, h: 0.45, fontFace: HEAD, fontSize: 20, color: HX.ink });
  ops.forEach(([n, f, d], i) => {
    const y = 2.15 + i * 1.12;
    rbox(s, { x: 0.6, y, w: 7.4, h: 0.98, fill: { color: HX.panel } });
    txt(s, n, { x: 0.8, y: y + 0.08, w: 2.6, h: 0.4, fontSize: 15, bold: true, color: HX.ink });
    txt(s, supRuns(f), { x: 3.4, y: y + 0.08, w: 4.5, h: 0.4, fontFace: HEAD, fontSize: 15, color: HX.ink });
    txt(s, d, { x: 0.8, y: y + 0.48, w: 7.0, h: 0.45, fontSize: 12, color: HX.muted });
  });
  txt(s, [
    { text: 'Reference schedule: ', options: { bold: true } }, { text: 'λ = +0.3 at layers 10–19, −0.3 at 20–27, for every language; prompt tokens only. One point inside Zhao et al.’s coefficient grid, not a universal setting they report.', options: { breakLine: true } },
    { text: 'Dose: ', options: { bold: true } }, { text: 'rungs target 0.5×, 1.5× and 2× the reference edit energy on MATH activations, per language; both bands scaled together. No MGSM outcome was seen.', options: {} },
  ], { x: 0.6, y: 5.6, w: 7.4, h: 1.35, fontSize: 13, color: HX.ink, paraSpaceAfter: 5 });

  const cellRows = [
    ['', 'Projection', 'Oblique', 'Wiener'],
    ['Mean-SVD', '6', '6', '4'],
    ['DiffPCA', '7', '7', '7'],
  ];
  s.addTable(cellRows.map((r, i) => r.map((c, j) => ({ text: c, options: { bold: i === 0 || j === 0, align: j === 0 ? 'left' : 'center', color: HX.ink, fill: { color: i === 0 || j === 0 ? HX.panel : HX.white } } }))), {
    x: 8.45, y: 1.6, w: 4.25, colW: [1.2, 1.15, 0.95, 0.95], rowH: 0.45, fontFace: BODY, fontSize: 14, border: { type: 'solid', color: HX.grid, pt: 0.75 }, objectName: 'table_cells',
  });
  txt(s, [
    { text: '37 configurations, a cross, not a factorial', options: { bold: true, breakLine: true } },
    { text: 'Rank varies at the reference dose: 1, 4, 10 (+32 for DiffPCA).', options: { breakLine: true } },
    { text: 'Dose varies at rank 10: 0.5×, 1×, 1.5×, 2×.', options: { breakLine: true } },
    { text: 'Mean-SVD cannot exceed rank 10; Mean-SVD Wiener has no rank knob.', options: {} },
  ], { x: 8.45, y: 3.2, w: 4.25, h: 2.4, fontSize: 14, color: HX.ink, paraSpaceAfter: 6 });
}
notes(s, 'B2 Operators', { say: 'Backup for questions on the operators, the dose calibration, and why the grid has 37 cells.', src: 'Paper Section 6.1, Appendix B.2 and C; src/e9_grid.py.' });

// ---- B3 all 37 configurations
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  GRID', { placeholder: 'kicker' });
s.addText('Joint accuracy for all 37 configurations', { placeholder: 'title' });
{
  heatmapTable(s, 'table_grid', 1.65);
  txt(s, 'Rank columns use the reference dose; dose columns use rank 10 (the "rank 10 (ref.)" column is the 1× dose). Blue: above no intervention. Dashes: configurations that do not exist (Mean-SVD is capped at rank 10; Mean-SVD Wiener has no rank knob). Qwen2.5-7B-Instruct, MGSM, 11 languages × 250 problems.', { x: 0.6, y: 6.0, w: 12.1, h: 0.75, fontSize: 12, color: HX.muted });
}
notes(s, 'B3 All configurations', { say: 'Backup heatmap. The rank-1 column holds all three nominal joint gains; joint loss grows with rank and with dose.', src: 'results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv (pool all11, d_joint_vs_clean). Paper Figure 4.' });

// ---- B4 pools, significance, truncation
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  STATISTICS', { placeholder: 'kicker' });
s.addText('Pools, significance and truncation', { placeholder: 'title' });
{
  const pools = [['all11', 'All 11 languages'], ['high', 'Higher-resource 7'], ['low', 'Lower-resource 4 (bn sw te th)']];
  const head = ['Pool', 'Baseline joint', 'Best joint edit: Δ joint [95% CI]', 'Holm p', 'Highest-acc. edit: Δ acc / Δ joint'].map((t, j) => ({ text: t, options: { bold: true, color: HX.ink, align: j === 0 ? 'left' : 'center', fill: { color: HX.panel } } }));
  const rows = pools.map(([p, name]) => {
    const g = D.grid[p], b = g.e9_alg1_proj_r1_d100, a = g.e9_alg1_proj_r10_d050;
    return [name, g.clean.joint.toFixed(2), `${sgn(b.dJ)} [${sgn(b.dJ_lo)}, ${sgn(b.dJ_hi)}]`, b.dJ_p_holm < 0.001 ? '<0.001' : b.dJ_p_holm.toFixed(3), `${sgn(a.dA)} / ${sgn(a.dJ)}`]
      .map((t, j) => ({ text: t, options: { color: HX.ink, align: j === 0 ? 'left' : 'center' } }));
  });
  s.addTable([head].concat(rows), {
    x: 0.6, y: 1.6, w: 12.1, colW: [3.1, 1.7, 3.3, 1.2, 2.8], rowH: 0.5, fontFace: BODY, fontSize: 15, valign: 'middle',
    border: { type: 'solid', color: HX.grid, pt: 0.75 }, objectName: 'table_pools',
  });
  txt(s, [
    { text: 'Intervals: ', options: { bold: true } }, { text: '4,000 paired bootstrap replicates over the 250 problem indices (each draw keeps all languages and conditions of a problem); pointwise percentile 95% intervals.', options: { breakLine: true } },
    { text: 'Multiple comparisons: ', options: { bold: true } }, { text: 'Holm across the 37 configurations, separately per metric and per pool.', options: { breakLine: true } },
    { text: 'Noise: ', options: { bold: true } }, { text: 'the five rank-1 configurations change accuracy with SD 0.76 points; the bootstrap does not capture greedy-decode reshuffling.', options: { breakLine: true } },
    { text: 'Truncation: ', options: { bold: true } }, { text: '512-token cap; baseline Telugu 78.8% and Bengali 36.8% truncated. 112 of 407 configuration-language cells change truncation by more than 5 points (flagged, not corrected).', options: { breakLine: true } },
    { text: 'Selection: ', options: { bold: true } }, { text: 'no independent confirmation set; every configuration was chosen and scored on the same MGSM problems.', options: {} },
  ], { x: 0.6, y: 3.85, w: 12.1, h: 3.0, fontSize: 15, color: HX.ink, paraSpaceAfter: 6 });
}
notes(s, 'B4 Pools', { say: 'Backup for "is the +1.60 real?" and "what about the low-resource languages specifically?"', src: 'results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv (pools all11/high/low); paper/workshop/numbers/b8_grid.json (noise floor, truncation); paper Appendix C.2-C.3.' });

// ---- B5 MGSM capture + rank
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  CAPTURE', { placeholder: 'kicker' });
s.addText('Capture on MGSM, and capture by rank', { placeholder: 'title' });
{
  captureLegend(s, 1.5, 'Share of an MGSM translation vector inside a rank-10 span fitted on MATH (%)');
  captureCharts(s, 'mgsm', 2.15, 2.6, 'bk');
  txt(s, 'relative depth: first layer (0) to last layer (1)', { x: 0.6, y: 4.75, w: 12.1, h: 0.28, fontSize: 12, color: HX.muted, align: 'center' });
  const byR = D.capture['Qwen2.5-7B'].math.diffpca_by_rank;
  const ranks = ['1', '2', '3', '5', '10', '20', '50', '100'];
  s.addChart(pres.charts.BAR, [{ name: 'DiffPCA capture (%)', labels: ranks.map((r) => 'rank ' + r), values: ranks.map((r) => r1(100 * byR[r])) }], Object.assign(chartBase(), {
    x: 0.6, y: 5.1, w: 7.6, h: 1.9, objectName: 'chart_rank', barDir: 'col', barGapWidthPct: 45, chartColors: [HX.verm],
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisHidden: true, valGridLine: { style: 'none' }, catAxisLabelColor: HX.ink, catAxisLabelFontSize: 12,
    showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0.0', dataLabelFontSize: 12, dataLabelColor: HX.ink,
  }));
  txt(s, 'Qwen2.5-7B, layer-18 trough, held-out MATH: DiffPCA capture by rank (%). A random rank-100 span captures 2.8%. More coverage, less selectivity. Mean-SVD stops at rank 10. MGSM and MATH levels are not directly comparable.', { x: 8.6, y: 5.25, w: 4.1, h: 1.65, fontSize: 13, color: HX.muted });
}
notes(s, 'B5 MGSM capture', { say: 'Backup: the MGSM (cross-corpus) row of the capture figure, plus the rank titration at the Qwen2.5 trough.', src: 'results/E3/<model>/E3_rank_sweep_mgsm_<model>_n7500.csv; E3_rank_sweep_math_Qwen2.5-7B-Instruct_n7500.csv (layer 18, diffpca). Paper Figure 1 (bottom row), Appendix D.' });

// ---- B6 probe details
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  PROBES', { placeholder: 'kicker' });
s.addText('Probe details: strength and controls', { placeholder: 'title' });
{
  const fl = D.probes['Qwen2.5-7B'].frozen_by_lambda;
  const lams = ['0.0', '0.25', '0.5', '0.75', '1.0'];
  const lbl = lams.map((l) => 'λ = ' + l.replace(/\.0$/, ''));
  s.addChart(pres.charts.LINE, [
    { name: 'Mean-SVD', labels: lbl, values: lams.map((l) => r1(100 * fl.alg1[l])) },
    { name: 'DiffPCA', labels: lbl, values: lams.map((l) => r1(100 * fl.diffpca[l])) },
    { name: 'Pooled (no language labels)', labels: lbl, values: lams.map((l) => r1(100 * fl.pooled[l])) },
    { name: 'Random span', labels: lbl, values: lams.map((l) => r1(100 * fl.random[l])) },
  ], Object.assign(chartBase(), {
    x: 0.6, y: 1.55, w: 7.3, h: 4.6, objectName: 'chart_probe_dose',
    chartColors: [HX.blue, HX.verm, HX.slate, HX.pale], lineSize: 2.5, lineDataSymbol: 'circle', lineDataSymbolSize: 7,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, catAxisLabelColor: HX.ink, catAxisLabelFontSize: 13,
    showLegend: true, legendPos: 'b', legendFontSize: 13, legendColor: HX.ink,
  }));
  txt(s, 'Frozen-probe language-ID accuracy (%), Qwen2.5-7B, layer 18, rank 10, by projection strength λ', { x: 0.6, y: 6.2, w: 7.3, h: 0.5, fontSize: 12, color: HX.muted });
  txt(s, [
    { text: 'Pooled disrupts the frozen probe as much ', options: { bold: true } }, { text: 'as the language-derived spans, without using language labels; a random span does not. Sensitivity reflects structured variance, not necessarily language content.', options: { breakLine: true } },
    { text: 'Strongest frozen failures are at layers 0–1, ', options: { bold: true } }, { text: 'not at the capture trough (Mean-SVD: 9.2% Qwen2.5, 9.1% Qwen3, 28.9% R1-Distill, 9.1% GLM-Z1).', options: { breakLine: true } },
    { text: 'Only λ = 1 tests containment: ', options: { bold: true } }, { text: 'for λ < 1 the map is invertible, so a retrained probe must succeed.', options: { breakLine: true } },
    { text: 'Protocol: ', options: { bold: true } }, { text: 'logistic regression, C = 1.0; 5-fold GroupKFold over 250 MGSM problems; floor from 5 label shuffles.', options: {} },
  ], { x: 8.25, y: 1.6, w: 4.45, h: 5.2, fontSize: 14, color: HX.ink, paraSpaceAfter: 8 });
}
notes(s, 'B6 Probe details', { say: 'Backup for questions about the probe protocol and the Pooled / Random controls.', src: 'results/E10/Qwen2.5-7B-Instruct/E10_probe_erasure_Qwen2.5-7B-Instruct.csv (layer 18, rank 10, frozen); paper Section 5, Appendix D.' });

// ---- B7 prompt-control details
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  PROMPT CONTROL', { placeholder: 'kicker' });
s.addText('Prompt-control details', { placeholder: 'title' });
{
  const PS = D.prompt_switch;
  const order = [['Qwen2.5-7B-Instruct', 'Qwen2.5-7B'], ['Qwen3-8B_think', 'Qwen3-8B (thinking)'], ['Qwen3-8B_nothink', 'Qwen3-8B (no thinking)'], ['DeepSeek-R1-Distill-Qwen-7B', 'R1-Distill-7B'], ['GLM-Z1-9B-0414_glm-v2-seed0', 'GLM-Z1-9B (seed 0)']];
  const H = ['Model', 'EN ΔA', 'EN ΔF', 'EN ΔJ', 'ZH ΔA', 'ZH ΔF', 'ZH ΔJ', 'Translate-test (EN) ΔA', 'Zhao et al. ΔA / ΔF'].map((t, j) => ({ text: t, options: { bold: true, color: HX.ink, align: j ? 'center' : 'left', fill: { color: HX.panel } } }));
  const rows = order.map(([k, n]) => {
    const p = PS[k];
    const z = p.zhao_dA == null ? '—' : `${sgn(p.zhao_dA)} / ${sgn(p.zhao_dF)}`;
    return [n, sgn(p.en.accuracy, 1), sgn(p.en.fidelity, 1), sgn(p.en.joint, 1), sgn(p.zh.accuracy, 1), sgn(p.zh.fidelity, 1), sgn(p.zh.joint, 1), sgn(p.translate_test_dA.en, 1), z]
      .map((t, j) => ({ text: t, options: { color: HX.ink, align: j ? 'center' : 'left' } }));
  });
  s.addTable([H].concat(rows), {
    x: 0.6, y: 1.6, w: 12.1, colW: [2.55, 0.95, 0.95, 0.95, 0.95, 0.95, 0.95, 1.75, 2.1], rowH: 0.48, fontFace: BODY, fontSize: 14, valign: 'middle',
    border: { type: 'solid', color: HX.grid, pt: 0.75 }, objectName: 'table_prompt',
  });
  const g = D.glm_instruction;
  txt(s, [
    { text: 'Points vs. each model’s native prompt, nine languages (bn de es fr ja ru sw te th). A = accuracy, F = fidelity, J = joint. Zhao et al. columns: their reported 11-language averages under their own protocol.', options: { breakLine: true } },
    { text: 'GLM-Z1 target instruction (joint %): ', options: { bold: true } }, { text: `native ${g[0].clean.joint.toFixed(1)} / ${g[1].clean.joint.toFixed(1)}; English switch ${g[0].en_cot.joint.toFixed(1)} / ${g[1].en_cot.joint.toFixed(1)}; English switch + instruction ${g[0].en_cot_target.joint.toFixed(1)} / ${g[1].en_cot_target.joint.toFixed(1)}; Chinese switch + instruction ${g[0].zh_cot_target.joint.toFixed(1)} / ${g[1].zh_cot_target.joint.toFixed(1)} (seed 0 / seed 1).`, options: { breakLine: true } },
    { text: 'Answer cue alone (examples already English): ', options: { bold: true } }, { text: '+2.24 accuracy on Qwen2.5, +0.96 Qwen3 thinking, +2.52 without thinking, −0.44 R1-Distill.', options: { breakLine: true } },
    { text: 'Protocols: ', options: { bold: true } }, { text: 'Qwen2.5 greedy, 1,024 tokens; Qwen3, R1-Distill and GLM sampled, 16,384 tokens; GLM via vLLM at two seeds.', options: {} },
  ], { x: 0.6, y: 4.6, w: 12.1, h: 2.35, fontSize: 13, color: HX.ink, paraSpaceAfter: 5 });
}
notes(s, 'B7 Prompt control', { say: 'Backup with the full prompt-control numbers, both switch languages, translate-test and the GLM instruction at both seeds.', src: 'paper/workshop/numbers/intervention_prompt_comparison.json; results/E8/promptctl_joint_GLM-Z1-9B-0414_glm-v2-seed{0,1}.csv; paper Table 2, Table 6, Appendix E.' });

// ---- B8 relation to Zhao + scoring
s = pres.addSlide({ masterName: 'BACKUP', sectionTitle: 'Backup' });
s.addText('BACKUP  ·  PROTOCOL', { placeholder: 'kicker' });
s.addText('Relation to Zhao et al., and scoring', { placeholder: 'title' });
{
  const two = (x, head, lines, fill) => {
    rbox(s, { x, y: 1.6, w: 5.95, h: 3.0, fill: { color: fill } });
    txt(s, head, { x: x + 0.25, y: 1.75, w: 5.5, h: 0.42, fontSize: 19, bold: true, color: HX.ink });
    txt(s, lines.map((l, i) => ({ text: l, options: { bullet: true, breakLine: i < lines.length - 1 } })), { x: x + 0.25, y: 2.3, w: 5.45, h: 2.2, fontSize: 16, color: HX.ink, paraSpaceAfter: 8 });
  };
  two(0.6, 'Zhao et al. (2025)', [
    'Coefficients chosen per language from a grid; released analyzer scores 2(A − A0) + (F − F0)',
    'Fidelity from a language-ID model; joint accuracy not reported',
    'Reported Qwen2.5-7B: accuracy 69.82 → 70.76, fidelity 79.75 → 84.44',
  ], HX.panel);
  two(6.75, 'This paper', [
    'Fixed configurations, the same for every language; no per-language tuning',
    'Strict per-response fidelity; joint scored on the same responses',
    'Prompt-token edits; 512-token cap; greedy decoding',
  ], HX.tBlue);
  txt(s, 'Because the protocols differ, our fidelity losses do not reinterpret their published gains.', { x: 0.6, y: 4.85, w: 12.1, h: 0.4, fontSize: 18, bold: true, color: HX.ink });
  txt(s, [
    { text: 'Scoring: ', options: { bold: true } }, { text: 'answer = last localized answer-field number after any visible reasoning block, native digits mapped to ASCII. Language after stripping math: Unicode script where distinctive (kana → Japanese; Han, Cyrillic, Bengali, Telugu, Thai), else langdetect among de/en/es/fr/sw (seed 0, ≥ 8 letters). Unidentified = failure.', options: {} },
  ], { x: 0.6, y: 5.55, w: 12.1, h: 1.0, fontSize: 14, color: HX.ink });
}
notes(s, 'B8 Zhao relation', { say: 'Backup for "why do you not reproduce their gains?" Keep it to protocol differences; do not characterise how their numbers were produced.', src: 'Paper Section 6.2, Appendix C (reference schedule and analyzer), Appendix C.1 (scoring); Ethical considerations.' });

} // WITH_BACKUP

// ---------------------------------------------------------------- write
(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  fs.writeFileSync(STYLES_OUT, JSON.stringify(CHART_STYLES, null, 1));
  const total = TIMING.reduce((a, t) => a + t.secs, 0);
  const words = TIMING.reduce((a, t) => a + t.words, 0);
  for (const t of TIMING) console.log(`${t.label.padEnd(32)} budget ${mmss(t.secs).padStart(5)}  words ${String(t.words).padStart(4)}  ~${mmss(t.words / 2.33).padStart(5)} @140wpm`);
  console.log(`TOTAL budget ${mmss(total)}  words ${words}  ~${mmss(words / 2.33)} @140wpm, ~${mmss(words / 2.17)} @130wpm`);
  console.log('wrote', OUT);
})();
