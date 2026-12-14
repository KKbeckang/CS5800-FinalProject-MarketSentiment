// Build the CISC 5800 deck as a .pptx from the slide sources in reports/deck (the same content as the
// online Slides artifact; each slide's speaker notes are the <aside> of its html file).
// Usage, from the repository root, after `npm install` in reports/deck:
//   node reports/deck/build.js . reports/deck reports/presentation.pptx
// PPTX_SKILL may point to the Claude pptx skill folder; its apply_theme.js writes the theme colors.
// Without it the deck still builds, but scheme colors fall back to Office's stock palette.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const applyTheme = process.env.PPTX_SKILL
  ? require(process.env.PPTX_SKILL + "/scripts/apply_theme.js").applyTheme
  : async () => console.warn("PPTX_SKILL not set: theme colors not applied");

const [REPO, DECK, OUT] = process.argv.slice(2);
const FIG = (name) => path.join(REPO, "results", "figures", name);

const THEME = {
  name: "Echo",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "14213D", lt1: "F7F6F2", dk2: "4A5568", lt2: "ECEAE2",
    accent1: "1B64BE", accent2: "257DE0", accent3: "F47230",
    accent4: "84B9F3", accent5: "C9D3E3", accent6: "D9D7CF",
    hlink: "1B64BE", folHlink: "4A5568",
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Be Fearful When Others Are Greedy?";
pres.author = "Rongda Kang";
pres.subject = "CISC 5800 final project";

const C = pres.SchemeColor;
const INK = C.text1, MUTED = C.text2, PAPER = C.background1, PAPER2 = C.background2;
const ACCENT = C.accent1, BLUE = C.accent2, ORANGE = C.accent3, SKY = C.accent4, ON_DARK = C.accent5;
const RULE_HEX = THEME.colors.accent6, INK_HEX = THEME.colors.dk1;

const ML = 0.75, CW = 11.833, TOP = 1.55;
const FOOT = "Be Fearful When Others Are Greedy? · CISC 5800";

// ---------- notes from the artifact's <aside> ----------
function notes(id) {
  const html = fs.readFileSync(path.join(DECK, "slides", id + ".html"), "utf8");
  const m = html.match(/<aside>([\s\S]*?)<\/aside>/);
  return m ? m[1].replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&").trim() : "";
}

// ---------- layouts ----------
const footer = (color) => [
  { text: { text: FOOT, options: { x: ML, y: 6.95, w: 8, h: 0.3, fontSize: 11, color, margin: 0, valign: "top" } } },
];
pres.defineSlideMaster({
  title: "Content",
  background: { color: PAPER },
  objects: [
    ...footer(MUTED),
    { placeholder: { options: { name: "title", type: "title", x: ML, y: 0.5, w: CW, h: 0.8, fontSize: 32, bold: true, color: INK, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 11.833, y: 6.95, w: 0.75, h: 0.3, fontSize: 11, color: MUTED, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "Cover",
  background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: ML, y: 2.95, w: 11.8, h: 1.0, fontSize: 48, bold: true, color: PAPER, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "Divider",
  background: { color: INK },
  objects: [
    ...footer(ON_DARK),
    { placeholder: { options: { name: "title", type: "title", x: ML, y: 2.75, w: CW, h: 0.9, fontSize: 40, bold: true, color: PAPER, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 11.833, y: 6.95, w: 0.75, h: 0.3, fontSize: 11, color: ON_DARK, align: "right", margin: 0 },
});
pres.defineSlideMaster({
  title: "Statement",
  background: { color: ACCENT },
  objects: [
    ...footer(PAPER),
    { placeholder: { options: { name: "title", type: "title", x: ML, y: 1.95, w: 11.2, h: 1.75, fontSize: 40, bold: true, color: PAPER, valign: "top", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: 11.833, y: 6.95, w: 0.75, h: 0.3, fontSize: 11, color: PAPER, align: "right", margin: 0 },
});

// ---------- helpers ----------
let SECTION = "";
let N = 0;
function slide(id, title, master = "Content") {
  const s = pres.addSlide({ masterName: master, sectionTitle: SECTION });
  N += 1;
  if (title) s.addText(title, { placeholder: "title", align: "left", margin: 0 });
  const n = notes(id);
  if (n) s.addNotes(n);
  return s;
}
// One text box holding stacked paragraphs: items = [{t, size, color, bold, after, caps}]
function stack(s, x, y, w, h, items, opts = {}) {
  const runs = items.map((it, i) => ({
    text: it.caps ? it.t.toUpperCase() : it.t,
    options: {
      fontSize: it.size || 16, color: it.color || INK, bold: !!it.bold,
      fontFace: it.head ? THEME.headFontFace : undefined,
      charSpacing: it.caps ? 1 : undefined,
      paraSpaceAfter: it.after === undefined ? 6 : it.after,
      breakLine: i < items.length - 1,
    },
  }));
  s.addText(runs, { x, y, w, h, margin: 0, valign: "top", isTextBox: true, ...opts });
}
function card(s, x, y, w, h, items, fill = { color: PAPER2 }, name) {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill, line: { type: "none" }, rectRadius: 0.12, objectName: name });
  stack(s, x + 0.25, y + 0.22, w - 0.5, h - 0.4, items);
}
function figure(s, file, x, y, w, ratio, alt) {
  s.addImage({ path: FIG(file), x, y, w, h: w / ratio, altText: alt });
}
const label = (t, color = ACCENT) => ({ t, size: 12, bold: true, color, caps: true, after: 4 });
const big = (t, size = 44) => ({ t, size, bold: true, color: INK, after: 2, head: true });
const small = (t, after = 10) => ({ t, size: 12, color: MUTED, after });
const lead = (t, after = 10) => ({ t, size: 16, color: INK, after });
const eyebrow = (s, t) => stack(s, ML, 0.16, 8, 0.3, [label(t)]);

// =====================================================================
SECTION = "Talk (5 minutes)";
pres.addSection({ title: SECTION });

// 1 cover
{
  const s = slide("cover", "Be Fearful When Others Are Greedy?", "Cover");
  s.addShape(pres.shapes.RECTANGLE, { x: ML, y: 2.15, w: 0.67, h: 0.09, fill: { color: BLUE }, line: { type: "none" }, objectName: "greed chip" });
  s.addShape(pres.shapes.RECTANGLE, { x: ML + 0.75, y: 2.15, w: 0.67, h: 0.09, fill: { color: ORANGE }, line: { type: "none" }, objectName: "fear chip" });
  stack(s, ML, 2.45, 10, 0.35, [{ t: "CISC 5800 Machine Learning · Final project", size: 12, bold: true, color: SKY, caps: true }]);
  stack(s, ML, 4.1, 11, 0.9, [{ t: "Can r/wallstreetbets Gain and Loss posts predict market drawdowns and rebounds? How we tested it, and four surprises on the way.", size: 20, color: ON_DARK }]);
  stack(s, ML, 5.25, 10, 0.35, [{ t: "Rongda Kang · Fordham University · December 2026", size: 12, color: ON_DARK }]);
}

// 2 gain-not-greed
{
  const s = slide("gain-not-greed", "A ‘Gain’ post is not a greed signal");
  eyebrow(s, "Surprise 1 of 4");
  figure(s, "april2025.png", ML, TOP, 7.4, 2394 / 1396,
    "Two panels, March 24 to April 17, 2025. Top: SPY close falls sharply on April 3 and 4. Bottom: daily Gain posts split by direction; on April 3 and 4 bearish Gain posts jump to 52 and 65 while bullish ones are 5 and 6.");
  stack(s, 8.55, TOP, 4.03, 4.6, [
    big("117"), small("bearish Gain posts on Apr 3–4, 2025, the tariff sell-off", 22),
    big("11"), small("bullish Gain posts on the same two days", 22),
    lead("On crash days, ‘Gain’ means puts, shorts and inverse ETFs paying off. The direction of the bet matters."),
  ]);
}

// data-pipeline: the bet is in the screenshot
{
  const s = slide("data-pipeline", "The bet is in the screenshot, not the title");
  eyebrow(s, "Surprise 2 of 4");
  const steps = [
    ["01", "Collect", "329,020 Gain or Loss posts, Jan 2020 – Oct 2026, from the Arctic Shift Reddit archive"],
    ["02", "Align", "Each post goes to the next NYSE close; nights and weekends roll forward"],
    ["03 · the key step", "Read screenshots", "OCR reads the positions in 180,372 posts with images"],
    ["04", "Label direction", "Keyword rules: calls and shares are bullish; puts and shorts bearish"],
    ["05", "Build the index", "Daily class shares as 60-day z-scores, matched to Yahoo Finance prices"],
  ];
  const w = (CW - 4 * 0.25) / 5;
  steps.forEach(([num, head, body], i) => {
    const x = ML + i * (w + 0.25);
    const fill = i === 2 ? { color: ACCENT, transparency: 82 } : { color: PAPER2 };
    card(s, x, TOP, w, 1.95, [label(num), { t: head, size: 16, bold: true, after: 4 }, small(body, 0)], fill, `step ${i + 1}`);
    if (i < steps.length - 1)
      s.addShape(pres.shapes.LINE, { x: x + w + 0.03, y: TOP + 0.97, w: 0.19, h: 0, line: { color: INK_HEX, width: 1.5, endArrowType: "triangle" }, objectName: `arrow ${i + 1}` });
  });
  const stats = [
    ["29 / 31", "screenshot labels right in my blind hand check; 15 of 18 title labels could not even be judged"],
    ["0.68 vs 0.64", "AUC of a text model for bearish vs bullish, against one rule: ‘is it an index post?’ It learned tickers, not bets."],
    ["16.4%", "of posts get a direction; 60.1% of the 12,047 market posts"],
  ];
  const sw = (CW - 2 * 0.5) / 3;
  stats.forEach(([num, text], i) => stack(s, ML + i * (sw + 0.5), 3.95, sw, 1.4, [big(num, 32), small(text, 0)]));
  stack(s, ML, 5.85, CW, 0.6, [small("Raw posts and prices stay on this machine. No usernames are stored; screenshots are read locally and never republished.", 0)]);
}

// 3 four-classes
{
  const s = slide("four-classes", "Flair × direction gives four classes");
  const x0 = ML, x1 = 2.75, x2 = 7.75, cw = 4.83, y0 = TOP, r1 = 2.0, r2 = 3.5, rh = 1.3;
  stack(s, x1, y0, cw, 0.35, [label("Gain flair", MUTED)]);
  stack(s, x2, y0, cw, 0.35, [label("Loss flair", MUTED)]);
  stack(s, x0, y0, 1.8, 0.35, [label("Position", MUTED)]);
  stack(s, x0, r1 + 0.3, 1.9, 0.9, [{ t: "Bullish", size: 18, bold: true, after: 2 }, small("calls, long shares")]);
  stack(s, x0, r2 + 0.3, 1.9, 0.9, [{ t: "Bearish", size: 18, bold: true, after: 2 }, small("puts, shorts, inverse ETFs")]);
  const cell = (x, y, title, text, tag, fill, name) =>
    card(s, x, y, cw, rh, [{ t: title, size: 20, bold: true, after: 2, head: true }, small(text, 4), { t: tag, size: 12, bold: true, color: INK }], fill, name);
  cell(x1, r1, "Greed", "Bullish bets that paid off", "→ Greed index", { color: BLUE, transparency: 80 }, "greed cell");
  cell(x2, r1, "Bull capitulation", "Bullish bets that lost", "→ Fear index", { color: ORANGE, transparency: 78 }, "fear cell 1");
  cell(x1, r2, "Fearful winners", "Bearish bets that paid off", "→ Fear index", { color: ORANGE, transparency: 78 }, "fear cell 2");
  cell(x2, r2, "Squeezed bears", "Bearish bets that lost", "Tracked, in neither index", { color: PAPER2 }, "neither cell");
  stack(s, ML, 5.15, CW, 1.4, [
    lead("Index: each class’s share of the day’s posts with a known direction, as a z-score against the past 60 trading days.", 6),
    small("Coverage and post volume are separate controls. Counting a winning put as fear is our assumption, so its two parts are also tested alone.", 0),
  ]);
}

// fake-signal: the textbook test finds echoes in noise (diagram rebuilt from the artifact's SVG, 1120 x 620 px)
{
  const s = slide("fake-signal", "The textbook test finds echoes in pure noise");
  eyebrow(s, "Surprise 3 of 4");
  const k = 7.4 / 1120, X = (px) => ML + px * k, Y = (px) => TOP + px * k, L = (px) => px * k;
  const xs = [210, 392, 574, 756, 938], cw = 170;
  const rowLabel = (y, a, b) => stack(s, X(0), Y(y), L(200), L(90), [{ t: a, size: 14, bold: true, after: 2 }, { t: b, size: 12, color: MUTED, after: 0 }], { valign: "middle" });
  const row = (y, texts, fills, color, size, bold, name) => texts.forEach((t, i) =>
    s.addText(t, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(xs[i]), y: Y(y), w: L(cw), h: L(90), fill: fills[i], line: { type: "none" }, rectRadius: 0.08, align: "center", valign: "middle", margin: 0, fontSize: size, bold, color, objectName: `${name} ${i + 1}` }));
  rowLabel(40, "SPY returns", "fixed in time");
  row(40, ["Jan", "Feb", "Mar", "Apr", "May"], Array(5).fill({ color: PAPER2 }), INK, 14, false, "month");
  rowLabel(190, "Index", "real timing");
  row(190, ["A", "B", "C", "D", "E"], Array(5).fill({ color: INK }), PAPER, 18, true, "index");
  rowLabel(410, "Index", "shifted");
  row(410, ["D", "E", "A", "B", "C"], [{ color: ACCENT }, { color: ACCENT }, { color: INK }, { color: INK }, { color: INK }], PAPER, 18, true, "shifted");
  const ex = xs[4] + cw / 2, fx = xs[0] + cw / 2, my = 330, col = THEME.colors.accent1;
  s.addShape(pres.shapes.LINE, { x: X(ex), y: Y(284), w: 0, h: L(my - 284), line: { color: col, width: 2.5 }, objectName: "wrap 1" });
  s.addShape(pres.shapes.LINE, { x: X(fx), y: Y(my), w: L(ex - fx), h: 0, line: { color: col, width: 2.5 }, objectName: "wrap 2" });
  s.addShape(pres.shapes.LINE, { x: X(fx), y: Y(my), w: 0, h: L(404 - my), line: { color: col, width: 2.5, endArrowType: "triangle" }, objectName: "wrap 3" });
  stack(s, X(400), Y(342), L(708), L(40), [{ t: "shift ≥ 60 trading days: the end wraps to the front", size: 12, after: 0 }], { align: "right" });
  stack(s, X(0), Y(525), L(1120), L(95), [
    { t: "Same index, same rhythm; only its timing against prices breaks.", size: 15, bold: true, after: 4 },
    small("Repeat 500 times. p-value = share of shifts that fit prices at least as well as the real timing.", 0),
  ]);
  stack(s, 8.55, TOP, 4.03, 4.8, [
    big("100%"), small("of simulated runs where the textbook Granger test calls two unrelated series an echo (189 days, 20 lags, nominal 5%)", 20),
    big("23%"), small("still, with 1,700 days of data", 20),
    lead("So every p-value here comes from circular shifts of the index instead.", 0),
  ]);
}

// 5 result-echo
{
  const s = slide("result-echo", "With a fair test, the echo is real");
  figure(s, "echo_profile.png", ML, TOP, 7.4, 2415 / 1324,
    "Line chart of the correlation between the market index and SPY returns from 10 trading days before to 10 after the post day. Greed peaks at +0.30 and fear at −0.39 one day before the posts; after the posts both stay near zero.");
  stack(s, 8.55, TOP, 4.03, 4.8, [
    big("0.002"), small("reverse-test p: past returns predict greed and fear better than all 500 shifts (Holm 0.016)", 20),
    big("≥ 0.87"), small("forward-test p: the index does not predict future returns", 20),
    lead("Greed rises after gains, fear after losses.", 6),
    small("Chart: raw correlations. The tests add the controls.", 0),
  ]);
}

// 15 regime
{
  const s = slide("regime", "Our price model did worse than a coin flip");
  eyebrow(s, "Surprise 4 of 4");
  figure(s, "auc_by_year.png", ML, TOP, 6.35, 1753 / 1215,
    "Bar chart of ROC-AUC for the price-only SPY drawdown model by year: 2021 0.54, 2022 0.36, 2023 0.42, 2024 0.32, 2025 0.63, and 0.79 in the test year, against a dashed chance line at 0.5.");
  const sx = 7.5, sw = CW - (sx - ML);
  stack(s, sx, TOP, sw, 1.0, [lead("Price-only drawdown model, before the test year: AUC 0.43. By year it runs from 0.32 to 0.79.", 0)]);
  const stats = [["0.65", "volatility alone, pre-test"], ["0.60", "VIX alone, pre-test"], ["0.63", "in-sample fit, pre-test"]];
  const w3 = (sw - 2 * 0.3) / 3;
  stats.forEach(([num, text], i) => stack(s, sx + i * (w3 + 0.3), 2.75, w3, 1.1, [big(num, 32), small(text, 0)]));
  stack(s, sx, 4.1, sw, 1.6, [{ t: "Not a bug: the features carry information, but the market drifts. So every comparison is walk-forward with a 20-day gap, on the same days, and the test year stayed locked until one final run.", size: 15, color: MUTED }]);
}

// 6 result-increment
{
  const s = slide("result-increment", "Direction adds no forecasting power");
  figure(s, "main_contrast.png", ML, TOP, 7.4, 2855 / 1534,
    "Forest plot of the change in ROC-AUC from adding direction, for drawdown and rebound targets and four models, pre-test in blue and test year in orange. Fifteen of the sixteen 95% intervals cross zero; the pre-test MLP on rebounds lies below zero.");
  stack(s, 8.55, TOP, 4.03, 4.8, [
    big("15 / 16"), small("market intervals include 0, pre-test and test year", 20),
    lead("The one exception, pre-test MLP on rebounds, says direction hurts.", 14),
    small("Linear models, pre-test: at most +0.003 AUC, at the top of the 95% interval.", 0),
  ]);
}

// conclusion: three lessons
{
  const s = slide("conclusion", "Three lessons from the process", "Statement");
  stack(s, ML, 1.45, 8, 0.35, [{ t: "Conclusion", size: 12, bold: true, color: PAPER, caps: true }]);
  const lessons = [
    ["1 · Read the bet, not the label. ", "A ‘Gain’ can be fear; the position is in the screenshot."],
    ["2 · Test against shifted time. ", "The textbook test finds echoes in noise."],
    ["3 · Lock the exam and expect drift. ", "Model skill ran from 0.32 to 0.79 by year."],
  ];
  lessons.forEach(([a, b], i) => s.addText([
    { text: a, options: { bold: true, color: PAPER, fontSize: 20 } },
    { text: b, options: { color: PAPER, fontSize: 20 } },
  ], { x: ML, y: 2.95 + i * 0.7, w: 11.6, h: 0.55, margin: 0, valign: "top", isTextBox: true, objectName: `lesson ${i + 1}` }));
  stack(s, ML, 5.2, 11.2, 0.9, [{ t: "The answer: Gain and Loss posts echo the market and do not lead it. Direction adds nothing to forecasts of 5% moves. Hand-checked label precision is 90.8%, so this is not just bad labels.", size: 14, color: PAPER }]);
}

// references and AI use
{
  const s = slide("references", "References and AI use");
  const ref = (t) => ({ t, size: 11, color: MUTED, after: 7 });
  const colW = (CW - 0.6) / 2, x2 = ML + colW + 0.6;
  stack(s, ML, TOP, colW, 4.9, [
    label("Literature"),
    ref("D. Hirshleifer, “Social transmission bias in economics and finance,” J. Finance, 2020."),
    ref("V. Semenova et al., “Wisdom of the crowds or ignorance of the masses? A data-driven guide to WSB,” arXiv:2308.09485, 2023."),
    ref("D. Bradley et al., “Place your bets? The value of investment research on Reddit’s WallStreetBets,” Rev. Financial Studies, 2024."),
    ref("J. A. Cookson and M. Niessner, “Why don’t we agree? Evidence from a social network of investors,” J. Finance, 2020."),
    ref("M. Baker and J. Wurgler, “Investor sentiment and the cross-section of stock returns,” J. Finance, 2006."),
    ref("B. M. Barber et al., “Attention-induced trading and returns: Evidence from Robinhood users,” J. Finance, 2022."),
  ]);
  stack(s, x2, TOP, colW, 2.5, [
    label("Methods, data and tools"),
    ref("C. J. Hutto and E. Gilbert, “VADER,” ICWSM, 2014. D. Araci, “FinBERT,” arXiv:1908.10063, 2019."),
    ref("S. Holm, multiple testing, Scand. J. Statist., 1979. H. R. Künsch, block bootstrap, Ann. Statist., 1989."),
    ref("M. López de Prado, Advances in Financial Machine Learning (embargo), Wiley, 2018. F. Pedregosa et al., “Scikit-learn,” JMLR, 2011."),
    ref("Data: Arctic Shift Reddit archive (A. Heitmann); Yahoo Finance prices via yfinance; RapidOCR for screenshots."),
  ]);
  const cy = TOP + 2.2, ch = 1.7;
  s.addShape(pres.shapes.RECTANGLE, { x: x2, y: cy, w: colW, h: ch, fill: { color: PAPER2 }, line: { type: "none" }, objectName: "AI use" });
  s.addShape(pres.shapes.RECTANGLE, { x: x2, y: cy, w: 0.07, h: ch, fill: { color: ACCENT }, line: { type: "none" }, objectName: "AI use accent" });
  const run = (text, bold, last) => ({ text, options: { fontSize: 12, color: INK, bold, breakLine: !!last, paraSpaceAfter: last ? 6 : 0 } });
  s.addText([
    { text: "AI USE", options: { fontSize: 12, bold: true, color: ACCENT, charSpacing: 1, breakLine: true, paraSpaceAfter: 4 } },
    run("My work: ", true), run("the research question, the test design and leakage safeguards, model diagnostics, the 50‑post hand check, and the conclusions.", false, true),
    run("AI assistant ", true), run("(Claude, Anthropic): literature search and drafting, and code, tests, figures and slide layouts written under my direction. I ran and reviewed all code and results.", false),
  ], { x: x2 + 0.3, y: cy + 0.18, w: colW - 0.5, h: ch - 0.3, margin: 0, valign: "top", isTextBox: true });
}

// =====================================================================
SECTION = "Backup for questions";
pres.addSection({ title: SECTION });

// 8 backup divider
{
  const s = slide("backup", "Details for questions", "Divider");
  stack(s, ML, 2.35, 8, 0.35, [{ t: "Backup", size: 12, bold: true, color: SKY, caps: true }]);
  stack(s, ML, 3.75, CW, 1.2, [{ t: "The two tests · what else we explored · models and leakage · lead-or-echo test · test year · robustness · ablation · deeper checks · calibration · LASSO path · HMM regimes · why no signal · label check · limits", size: 20, color: ON_DARK }]);
}

// 4 how-we-test
{
  const s = slide("how-we-test", "Two tests, set before any results");
  const w = (CW - 0.35) / 2, h = 2.15;
  const cards = [
    ["01 · Test", "Lead or echo?", "Do past returns predict the index, or does it predict future returns after controls?", "p-values from circular shifts, Holm-corrected."],
    ["02 · Test", "Any added value?", "Walk-forward folds with a 20-day embargo: does direction raise ROC-AUC over price, FinBERT and Gain share?", "Test year, Nov 2025 – Oct 2026, run once."],
  ];
  cards.forEach(([num, head, body, note], i) =>
    card(s, ML + i * (w + 0.35), TOP, w, h, [label(num), { t: head, size: 22, bold: true, after: 8, head: true }, lead(body, 10), small(note, 0)], { color: PAPER2 }, `card ${i + 1}`));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ML, y: 4.05, w: CW, h: 0.85, fill: { color: ACCENT, transparency: 88 }, line: { type: "none" }, rectRadius: 0.12, objectName: "target callout" });
  s.addText([
    { text: "Target: ", options: { bold: true, color: INK, fontSize: 18 } },
    { text: "will SPY fall (drawdown) or rise (rebound) by 5% or more within the next 20 trading days?", options: { color: INK, fontSize: 18 } },
  ], { x: ML + 0.3, y: 4.05, w: CW - 0.6, h: 0.85, margin: 0, valign: "middle", isTextBox: true });
}

// explored: what else we tried
{
  const s = slide("explored", "What else we explored: the answer held");
  const tiles = [
    ["Other horizons", "Returns 1, 5, 10 and 20 days ahead", "→ No lead at any horizon"],
    ["Four robustness checks", "No GME squeeze, one label source, volatility-scaled events; market and 8 stocks", "→ Echo; 62 of 64 intervals include 0"],
    ["Six models *", "Random forest and gradient boosting added", "→ Never beats price: 0 of 12"],
    ["LASSO path *", "L1 penalty from CV and the one-SE rule (Lectures 2–4)", "→ Keeps only price inputs"],
    ["Screenshot age *", "Only fresh screenshots, or none older than a week", "→ Still echo; no lead after Holm"],
    ["Text model *", "Label more posts from text: TF‑IDF, FinBERT, Qwen", "→ AUC ≤ 0.70, too imprecise: none added"],
    ["Feedback loop *", "Does today’s index predict tomorrow’s volume, posts or returns?", "→ No: 0 of 12 tests"],
    ["Hidden regimes *", "An HMM splits calm and stressed markets (Lecture 12)", "→ Fear and posts rise only after stress starts"],
  ];
  const w = (CW - 0.75) / 4, h = 2.0;
  tiles.forEach(([head, body, result], i) => {
    const x = ML + (i % 4) * (w + 0.25), y = TOP + Math.floor(i / 4) * (h + 0.25);
    card(s, x, y, w, h, [{ t: head, size: 16, bold: true, after: 4, head: true }, small(body, 8), { t: result, size: 13, bold: true, color: INK, after: 0 }], { color: PAPER2 }, `tile ${i + 1}`);
  });
  stack(s, ML, TOP + 2 * h + 0.5, CW, 0.5, [small("* Exploratory: added after the main results. All on days before the test year; details in the backup slides.", 0)]);
}

// 9 questions
{
  const s = slide("questions", "Three questions, fixed before the results");
  const w = (CW - 0.6) / 3, h = 2.4;
  const cards = [
    ["01", "Lead or echo?", "Do past returns predict the index, or does the index predict future returns, after controls?"],
    ["02", "Any added value?", "Main test: add direction to price, FinBERT and the naive Gain share. Does ROC-AUC rise?"],
    ["03", "If nothing predicts", "Echo, noise or too little data: the readings were written down before any full-sample result."],
  ];
  cards.forEach(([num, head, body], i) =>
    card(s, ML + i * (w + 0.3), TOP, w, h, [label(num), { t: head, size: 22, bold: true, after: 8, head: true }, lead(body, 0)], { color: PAPER2 }, `card ${i + 1}`));
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ML, y: 4.3, w: CW, h: 1.0, fill: { color: ACCENT, transparency: 88 }, line: { type: "none" }, rectRadius: 0.12, objectName: "targets callout" });
  s.addText([
    { text: "Targets: ", options: { bold: true, color: INK, fontSize: 18 } },
    { text: "will SPY fall (drawdown) or rise (rebound) by at least 5% within the next 20 trading days? 15% for single stocks.", options: { color: INK, fontSize: 18 } },
  ], { x: ML + 0.3, y: 4.3, w: CW - 0.6, h: 1.0, margin: 0, valign: "middle", isTextBox: true });
}

// 11 models
{
  const s = slide("models", "Models are compared on unseen days");
  const lx = ML, lw = 5.6, rx = 6.9, rw = CW - (rx - ML);
  stack(s, lx, TOP, lw, 0.35, [label("Feature groups")]);
  const rungs = [
    ["Price only", "Past returns (1–60 days), volatility, volume, RSI, MACD"],
    ["+ VADER or + FinBERT", "Generic text sentiment of titles and bodies"],
    ["+ naive Gain share", "Gain posts as a share of all posts, ignoring direction"],
    ["+ direction", "Greed, fear and coverage z-scores"],
  ];
  rungs.forEach(([head, text], i) => {
    const y = TOP + 0.45 + i * 0.72;
    s.addShape(pres.shapes.LINE, { x: lx, y, w: lw, h: 0, line: { color: RULE_HEX, width: 1 }, objectName: `rung rule ${i + 1}` });
    stack(s, lx, y + 0.1, lw, 0.6, [{ t: head, size: 16, bold: true, after: 2 }, small(text, 0)]);
  });
  card(s, lx, TOP + 0.45 + 4 * 0.72 + 0.1, lw, 0.85, [{ t: "Main test", size: 16, bold: true, after: 2 }, small("Price + FinBERT + Gain share, with vs without direction", 0)], { color: ACCENT, transparency: 85 }, "main test");
  stack(s, rx, TOP, rw, 4.9, [
    label("Models"), lead("L1 and L2 logistic regression, RBF SVM, MLP", 16),
    label("Validation"), lead("Expanding walk-forward folds with a 20-day embargo; ROC-AUC with 95% block-bootstrap intervals", 16),
    label("Test year"), lead("Nov 2025 – Oct 2026, held out, then fit once and scored once on Dec 2", 16),
    small("Market, pre-test: 1,135 scored days with 212 drawdowns and 228 rebounds. Every group is scored on the same days.", 0),
  ]);
}

// 12 no-look-ahead (rebuilt from the artifact's SVG, 1664 x 540 px)
{
  const s = slide("no-look-ahead", "Nothing from the future enters a forecast");
  const k = CW / 1664, X = (px) => ML + px * k, Y = (px) => TOP + px * k, L = (px) => px * k;
  const box = (x, y, w, h, runs, fill, line, name, align = "center") =>
    s.addText(runs, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(x), y: Y(y), w: L(w), h: L(h), fill, line: line || { type: "none" }, rectRadius: 0.1, align, valign: "middle", margin: align === "left" ? [12, 0, 0, 0] : 4, objectName: name });
  const two = (a, b, ca, cb) => [
    { text: a, options: { bold: true, fontSize: 16, color: ca, breakLine: true } },
    { text: b, options: { fontSize: 13, color: cb } },
  ];
  box(0, 20, 470, 150, [
    { text: "Posts up to the close", options: { bold: true, fontSize: 16, color: INK, breakLine: true } },
    { text: "of day t; after 4 pm, they", options: { fontSize: 13, color: MUTED, breakLine: true } },
    { text: "count for the next day", options: { fontSize: 13, color: MUTED } },
  ], { color: PAPER2 }, null, "posts box");
  box(597, 20, 470, 150, two("Features at close t", "index, prices, VIX: nothing after day t", PAPER, ON_DARK), { color: INK }, null, "features box");
  box(1194, 20, 470, 150, two("Outcome: t+1 … t+20", "largest fall or rise of 5% or more", INK, MUTED), { color: PAPER2 }, null, "outcome box");
  [[480, 588], [1077, 1185]].forEach(([a, b], i) =>
    s.addShape(pres.shapes.LINE, { x: X(a), y: Y(95), w: L(b - a), h: 0, line: { color: INK_HEX, width: 2, endArrowType: "triangle" }, objectName: `flow arrow ${i + 1}` }));
  stack(s, X(0), Y(228), 8, 0.35, [label("Walk-forward validation, 2020–2025")]);
  box(0, 286, 720, 84, [{ text: "Train: every earlier day", options: { bold: true, fontSize: 13, color: INK } }], { color: BLUE, transparency: 80 }, null, "train", "left");
  box(728, 286, 220, 84, [{ text: "20-day embargo", options: { fontSize: 13, color: MUTED } }], { color: PAPER }, { color: THEME.colors.dk2, width: 1.25, dashType: "dash" }, "embargo");
  box(956, 286, 320, 84, [{ text: "Validate: next 63 days", options: { bold: true, fontSize: 13, color: INK } }], { color: ORANGE, transparency: 78 }, null, "validate");
  stack(s, X(1296), Y(286), L(368), L(84), [{ t: "→ then the window grows", size: 13, color: MUTED }], { valign: "middle" });
  stack(s, X(0), Y(420), L(900), L(90), [{ t: "Held out until Dec 2 and never used to choose features, models or thresholds", size: 13, color: MUTED }], { valign: "middle" });
  box(956, 412, 708, 100, two("Test year: Nov 2025 – Oct 2026", "one fit on all earlier days, run once", PAPER, ON_DARK), { color: INK }, null, "test year box");
}

// 13 lead-echo-test (rebuilt from the artifact's SVG, 1664 x 250 px)
{
  const s = slide("lead-echo-test", "A shift test separates lead from echo");
  const k = CW / 1664, X = (px) => ML + px * k, Y = (px) => TOP + px * k, L = (px) => px * k;
  const box = (x, runs, fill, name) =>
    s.addText(runs, { shape: pres.shapes.ROUNDED_RECTANGLE, x: X(x), y: Y(30), w: L(420), h: L(150), fill, line: { type: "none" }, rectRadius: 0.1, align: "center", valign: "middle", margin: 0, objectName: name });
  const two = (a, b, ca, cb) => [
    { text: a, options: { bold: true, fontSize: 18, color: ca, breakLine: true } },
    { text: b, options: { fontSize: 13, color: cb } },
  ];
  box(0, two("Past SPY returns", "before day t", INK, MUTED), { color: PAPER2 }, "past box");
  box(622, two("Index on day t", "greed, fear, Gain share", PAPER, ON_DARK), { color: INK }, "index box");
  box(1244, two("Future SPY returns", "after day t", INK, MUTED), { color: PAPER2 }, "future box");
  [[436, 612, THEME.colors.accent3, "echo?", "reverse test"], [1058, 1234, THEME.colors.accent2, "lead?", "forward test"]].forEach(([a, b, col, top, bottom], i) => {
    s.addShape(pres.shapes.LINE, { x: X(a), y: Y(105), w: L(b - a), h: 0, line: { color: col, width: 3, endArrowType: "triangle" }, objectName: `test arrow ${i + 1}` });
    stack(s, X(a) - 0.1, Y(50), L(b - a) + 0.2, 0.3, [{ t: top, size: 14, bold: true }], { align: "center" });
    stack(s, X(a) - 0.1, Y(122), L(b - a) + 0.2, 0.3, [{ t: bottom, size: 12, color: MUTED }], { align: "center" });
  });
  const stats = [
    ["Controls", "The forward test holds past 1, 5, 20 and 60-day returns, volatility and VIX constant."],
    ["Circular shifts", "p-values from shifting the index in time: keeps its autocorrelation, breaks its link to prices."],
    ["Holm correction", "Across the 8 index columns. Verdict: leading, echo, feedback or none."],
  ];
  const sw = (CW - 2 * 0.45) / 3;
  stats.forEach(([head, text], i) => stack(s, ML + i * (sw + 0.45), 3.85, sw, 1.8, [label(head), lead(text, 0)]));
}

// 14 test-year
{
  const s = slide("test-year", "The test year agrees, with one caveat");
  stack(s, ML, TOP - 0.05, CW, 0.4, [lead("Nov 2025 – Oct 2026: locked until Dec 2, then run once.", 0)]);
  const w = (CW - 0.6) / 3, y = 2.2, h = 2.65;
  const cards = [
    ["8 / 8", "main-test intervals include 0 (2 targets × 4 models)", "Wider than pre-test: linear models reach about +0.02 at the top."],
    ["0.008", "reverse-test p for greed and fear: the same echo pattern", "Caveat: 250 days allow at best Holm 0.061 for 8 columns, so the formal verdict is ‘none’. We should have computed this floor before the run."],
    ["0.79", "price-only logistic AUC for drawdowns (pre-test: 0.43)", "Skill moves a lot between periods: see the coin-flip slide in the talk."],
  ];
  cards.forEach(([num, text, note], i) =>
    card(s, ML + i * (w + 0.3), y, w, h, [big(num, 40), lead(text, 12), small(note, 0)], { color: PAPER2 }, `card ${i + 1}`));
}

// 16 robustness
{
  const s = slide("robustness", "The null holds under four robustness checks");
  const H = (t) => ({ text: t.toUpperCase(), options: { bold: true, fontSize: 12, color: MUTED, charSpacing: 1, border: [{ type: "none" }, { type: "none" }, { pt: 1.5, color: INK_HEX }, { type: "none" }] } });
  const D = (t) => ({ text: t, options: { fontSize: 16, color: INK, border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: RULE_HEX }, { type: "none" }] } });
  const rows = [
    ["Main run", "echo, echo", "7 of 8 (MLP rebound −0.037)"],
    ["Drop the GME squeeze, Jan–Feb 2021", "echo, echo", "8 of 8"],
    ["Text-only direction labels", "echo, echo", "8 of 8"],
    ["Screenshot-only direction labels *", "echo, echo", "7 of 8 (SVM drawdown +0.027)"],
    ["Volatility-scaled events", "no change †", "7 of 8 (SVM rebound −0.024)"],
  ];
  s.addTable([[H("Check (pre-test, market)"), H("Greed and fear"), H("Main test: intervals with 0")], ...rows.map((r) => r.map(D))],
    { x: ML, y: TOP, w: CW, colW: [5.1, 2.5, 4.233], rowH: 0.48, margin: [0.06, 0.15, 0.06, 0], valign: "middle" });
  stack(s, ML, 4.75, CW, 1.6, [
    lead("Across the 32 check intervals, 30 include 0, one leans up and one down: about what chance alone gives.", 8),
    small("* Added after the hand check, so exploratory.  † Events are moves above 1.25 × past 20-day volatility × √20; the lead-or-echo tests use returns, not events.", 0),
  ]);
}

// 17 ablation
{
  const s = slide("ablation", "Six models agree: Reddit adds nothing to price");
  figure(s, "ablation.png", ML, TOP, 7.4, 2738 / 1439,
    "Forest plot of the change in ROC-AUC from adding all Reddit features to price-only models, for six models and two targets, drawdown in blue and rebound in orange. Ten of the twelve 95% intervals cross zero; the two that do not are the logistic models on drawdowns, both below zero.");
  stack(s, 8.55, TOP, 4.03, 4.9, [
    big("0 / 12"), small("intervals where adding every Reddit feature lifts AUC above price alone", 20),
    lead("Random forest and gradient boosting agree with the linear models.", 14),
    small("Reddit alone does worse than price in 11 of 12. Dropping one group at a time: 45 of 48 intervals include 0.", 8),
    small("Exploratory: added after the main results, pre-test days only.", 0),
  ]);
}

// 18 deeper-checks
{
  const s = slide("deeper-checks", "Deeper checks: still echo, still no lead");
  const H = (t) => ({ text: t.toUpperCase(), options: { bold: true, fontSize: 12, color: MUTED, charSpacing: 1, border: [{ type: "none" }, { type: "none" }, { pt: 1.5, color: INK_HEX }, { type: "none" }] } });
  const D = (t) => ({ text: t, options: { fontSize: 16, color: INK, border: [{ type: "none" }, { type: "none" }, { pt: 0.75, color: RULE_HEX }, { type: "none" }] } });
  const rows = [
    ["8 stocks, four robustness checks", "Echo every time; 32 of 32 intervals include 0"],
    ["Drop stale screenshots (7+ days)", "Echo; 8 of 8 intervals include 0"],
    ["Fresh screenshots only (≤ 1 day) *", "Echo; 8 of 8 include 0; no lead after Holm"],
    ["Text models to label more posts (TF-IDF, FinBERT, Qwen)", "Best AUC 0.70; 80% bearish precision only on 14 posts: none added"],
    ["Feedback loop on 8 stocks", "Next-day volume, bullish posts, returns: 0 of 12"],
  ];
  s.addTable([[H("Check (pre-test, exploratory)"), H("Result")], ...rows.map((r) => r.map(D))],
    { x: ML, y: TOP, w: CW, colW: [4.9, 6.933], rowH: 0.52, margin: [0.06, 0.15, 0.06, 0], valign: "middle" });
  stack(s, ML, 5.0, CW, 1.0, [small("* Before correction, fresh fear predicts the next day at p = 0.010, but toward momentum, not reversal, and it fades by day 5.", 0)]);
}

// 19 calibration
{
  const s = slide("calibration", "The predicted probabilities are not reliable");
  figure(s, "calibration.png", ML, TOP, 7.4, 2410 / 1397,
    "Two calibration plots for the L2 logistic model, pre-test. Drawdowns: observed rates fall from about 0.23 to 0.05 as predicted probability rises from 0.02 to 0.34, the wrong way. Rebounds: observed rates rise with predicted probability but stay below the diagonal at the top, 0.63 observed at 0.95 predicted. Price-only and full-model lines lie close together.");
  stack(s, 8.55, TOP, 4.03, 4.9, [
    lead("Drawdowns: the higher the forecast, the rarer the fall. The model ranks days backwards (AUC 0.43).", 16),
    lead("Rebounds: the order is right, but a forecast of 0.95 comes true 63% of the time.", 16),
    small("Adding direction (orange) leaves both curves where they were. L2 logistic, pre-test walk-forward; bins with fewer than 20 days left out.", 0),
  ]);
}

// 19b lasso-path
{
  const s = slide("lasso-path", "A LASSO keeps price, never Reddit");
  figure(s, "lasso_path.png", ML, TOP, 7.4, 3099 / 1471,
    "Two LASSO coefficient-path plots against the penalty C on a log scale, drawdowns on the left and rebounds on the right. Price inputs are gray, direction inputs blue and other Reddit inputs orange. For drawdowns the one-SE choice sits at the strongest penalty, where every coefficient is zero. For rebounds the one-SE choice at C = 0.01 keeps only gray price lines, led by VIX; the colored Reddit lines leave zero only at weaker penalties.");
  stack(s, 8.55, TOP, 4.03, 4.9, [
    big("0"), small("Reddit inputs kept by the one-SE rule, for drawdowns or rebounds", 20),
    lead("Drawdowns: the best penalty drops every input. Nothing beats the base rate.", 14),
    lead("Rebounds: it keeps VIX, the 60-day return and MACD (AUC 0.67).", 14),
    small("L1 logistic on 16 inputs; C chosen by walk-forward cross-validation with the one-SE rule (Lectures 2–4). Exploratory, pre-test days only.", 0),
  ]);
}

// 19c hmm-regimes
{
  const s = slide("hmm-regimes", "Hidden regimes: the crowd reacts after stress starts");
  figure(s, "hmm_regimes.png", ML, TOP, 7.4, 2910 / 1318,
    "Left: SPY from late 2019 to October 2025 on a log scale, with the hidden Markov model's stressed days shaded, mainly 2020 to early 2021, 2022, and short spells in 2024 and 2025. Right: mean z-scores of post volume (blue) and fear (orange) from 20 days before to 20 days after the start of 8 stress spells. Thick bars mark the 10-day means: before the onset both are near zero; after it post volume is about 0.43 and fear about 0.30.");
  stack(s, 8.55, TOP, 4.03, 4.9, [
    lead("A two-state HMM on SPY returns and the VIX: calm (VIX ≈ 16) and stressed (VIX ≈ 26).", 14),
    lead("Before a stress spell starts, nothing moves. After it starts, post volume rises 0.43 SD (Holm p = 0.02) and fear 0.30 SD (p = 0.05).", 14),
    small("Forecasting the next spell: price + Reddit reaches AUC 0.45, still below chance. Only 8 spells; states from forward filtering only (Lecture 12). Exploratory, pre-test days only.", 0),
  ]);
}

// 20 why-no-signal
{
  const s = slide("why-no-signal", "Why the posts carry no forecast");
  const rungs = [
    ["They celebrate moves already made", "Greed peaks the day after gains (+0.30), fear the day after losses (−0.39); 22% of dated screenshots show a date a week or more before the post."],
    ["Winners speak up, losers stay quiet", "Gain posts outnumber Loss posts two to one (66% vs 34%), so what gets posted is selected on outcomes."],
    ["The labels are thin", "Direction is known for 16.4% of posts, and text models up to FinBERT and Qwen cannot add more (AUC ≤ 0.70); hand-checked precision is 90.8%."],
    ["SPY prices news fast", "About 7 market posts a day are tiny next to the flows that move the index."],
    ["The relations shift over time", "The price-only model’s AUC runs from 0.32 to 0.79 across years."],
  ];
  rungs.forEach(([head, text], i) => {
    const y = TOP + i * 0.88;
    s.addText(String(i + 1), { shape: pres.shapes.OVAL, x: ML, y: y + 0.08, w: 0.46, h: 0.46, fill: { color: INK }, line: { type: "none" }, color: PAPER, bold: true, fontSize: 14, align: "center", valign: "middle", margin: 0, objectName: `reason ${i + 1}` });
    stack(s, ML + 0.7, y, CW - 0.7, 0.85, [{ t: head, size: 16, bold: true, after: 2 }, small(text, 0)]);
  });
  stack(s, ML, 6.1, CW, 0.4, [small("Each reason fits the data; none is a formal test.", 0)]);
}

// 21 label-quality
{
  const s = slide("label-quality", "The labels carry real direction");
  const w = (CW - 0.6) / 3, h = 2.8;
  const cards = [
    ["91.4%", "text and screenshot agree, on 4,970 pre-test posts where both decide", "About 95.5% each if their errors were independent; optimistic, since both can fail together."],
    ["0.002", "reverse-test p for the direction-split index; the naive Gain share: 0.83", "Random labels could not follow prices. Argued after seeing the results; holds on the market only."],
    ["90.8%", "weighted precision on a 50-post blind hand check (95% interval 79.6–95.9%)", "Above the 80% line set in advance. Bullish 21 of 21, bearish 9 of 13. Counting ‘unclear’ as wrong: 69.7%."],
  ];
  cards.forEach(([num, text, note], i) =>
    card(s, ML + i * (w + 0.3), TOP, w, h, [big(num, 40), lead(text, 12), small(note, 0)], { color: PAPER2 }, `card ${i + 1}`));
  stack(s, ML, 4.65, CW, 0.5, [small("Screenshot labels: 29 of 31 right. Title labels: 15 of 18 could not be judged, so their accuracy is unknown.", 0)]);
}

// 22 next-steps
{
  const s = slide("next-steps", "What limits this, and what comes next");
  const bullets = (items) => items.map((t, i) => ({ text: t, options: { bullet: true, fontSize: 16, color: INK, paraSpaceAfter: 6, breakLine: i < items.length - 1 } }));
  stack(s, ML, TOP, 6.2, 0.35, [label("Limits")]);
  s.addText(bullets([
    "Direction known for only 16.4% of posts",
    "BBBY and APHA have no prices (survivorship)",
    "FinBERT reads 84.7% of posts as neutral",
    "One test year: only 250 trading days",
    "Predictive precedence is not causation",
    "Hand check of 50 posts; title labels mostly unverifiable",
  ]), { x: ML, y: TOP + 0.45, w: 6.2, h: 2.75, margin: 0, valign: "top", isTextBox: true });
  stack(s, 7.4, TOP, 5.18, 0.35, [label("Next steps")]);
  s.addText(bullets([
    "IEEE report, at least 6 pages",
    "A larger gold set to train a classifier",
    "Intraday data for the feedback loop",
  ]), { x: 7.4, y: TOP + 0.45, w: 5.18, h: 1.5, margin: 0, valign: "top", isTextBox: true });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: ML, y: 4.6, w: CW, h: 1.1, fill: { color: ACCENT, transparency: 88 }, line: { type: "none" }, rectRadius: 0.12, objectName: "feedback callout" });
  s.addText([
    { text: "Feedback loop, first look: ", options: { bold: true, color: INK, fontSize: 16 } },
    { text: "today’s index predicts neither next-day volume, bullish posts nor returns on 8 stocks (0 of 12 tests). Intraday data might still show one.", options: { color: INK, fontSize: 16 } },
  ], { x: ML + 0.3, y: 4.6, w: CW - 0.6, h: 1.1, margin: 0, valign: "middle", isTextBox: true });
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log(`Wrote ${OUT} with ${N} slides.`);
})().catch((e) => { console.error(e); process.exit(1); });
