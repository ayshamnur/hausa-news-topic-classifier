// Step 5: build the 8-slide report (report/COEN870_Hausa_Topic_Classification_Report.pptx) from the results files.
// Run: node src/make_slides.js   (needs: npm install pptxgenjs)
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
let applyTheme = null;
try { applyTheme = require(process.env.APPLY_THEME || "./apply_theme.js").applyTheme; } catch (e) { /* optional */ }

const ROOT = path.resolve(__dirname, "..");
const R = (p) => path.join(ROOT, p);
const rep = JSON.parse(fs.readFileSync(R("results/replication.json")));
const exp = JSON.parse(fs.readFileSync(R("results/experiments.json")));
const chal = JSON.parse(fs.readFileSync(R("results/challenge_set.json")));
const STUDENT = process.env.STUDENT_NAME || "[Your Name]";
const REGNO = process.env.STUDENT_REGNO === undefined ? "[Reg. No.]" : process.env.STUDENT_REGNO;

const runs = exp.runs.filter((r) => r.dataset === "masakhanews");
const voa = exp.runs.filter((r) => r.dataset === "voa");
const short = (f) => f.replace(" (Potion)", "");
const best = [...runs].sort((a, b) => b.weighted_f1 - a.weighted_f1)[0];
const paperBest = rep.headline_text.MLP.paper_weighted_f1;
const fx = (v) => v.toFixed(1);
const pre = exp.pretrained_models_used;
const bestChal = [...chal].sort((a, b) => b.accuracy - a.accuracy)[0];
const locPath = R("results/experiments_local_encoders.json");
const loc = fs.existsSync(locPath) ? JSON.parse(fs.readFileSync(locPath)).runs.filter((r) => r.dataset === "masakhanews") : [];
const get = (arr, f, c) => (arr.find((r) => r.feature === f && r.classifier === c) || {}).weighted_f1;
const btChoice = (exp.bertopic_embedding_dev_f1 || {}).masakhanews || {};
const btEmb = runs.find((r) => r.feature === "BERTopic").backend.includes("potion") ? "Potion" : (pre ? "MiniLM" : "local LSA");

const THEME = {
  name: "COEN870 Hausa",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "191919", lt1: "FFFFFF", dk2: "0B3D2E", lt2: "EEF4F0",
    accent1: "257DE0", accent2: "F47230", accent3: "00B894", accent4: "0B3D2E",
    accent5: "8A8A8A", accent6: "B0B0B0", hlink: "257DE0", folHlink: "6A4CE2",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Hausa News Topic Classification";
pres.author = STUDENT;
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 1.7, w: 11.7, h: 2.2, fontFace: "Cambria", fontSize: 40, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.2, w: 11.7, h: 2.4, fontFace: "Calibri", fontSize: 18, color: "CFE3D8", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontFace: "Cambria", fontSize: 30, bold: true, color: C.text2, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "COEN870 · Hausa Topic Classification", options: { x: 0.6, y: 7.05, w: 6, h: 0.3, fontSize: 10, color: "666666", margin: 0 } } },
  ],
  slideNumber: { x: 12.3, y: 7.05, w: 0.5, h: 0.3, fontSize: 10, color: "666666" },
});

const sections = ["Introduction", "Background", "Data and method", "Results", "Conclusion"];
const T = (slide, t) => slide.addText(t, { placeholder: "title" });
const txt = (slide, text, o) => slide.addText(text, { isTextBox: true, fontSize: 15, color: C.text1, valign: "top", ...o });
const card = (slide, x, y, w, h, name) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
  x, y, w, h, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: name });
const stat = (slide, x, y, w, big, label, color) => {
  slide.addText(big, { isTextBox: true, x, y, w, h: 0.85, fontFace: "Cambria", fontSize: 40, bold: true, color: color || C.text2, margin: 0 });
  slide.addText(label, { isTextBox: true, x, y: y + 0.85, w, h: 0.6, fontSize: 13, color: "555555", margin: 0, valign: "top" });
};
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

// ---------- 1. Title
pres.addSection({ title: sections[0] });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: sections[0] });
T(s, "Hausa News Topic Classification with c-TF-IDF, BERTopic and Model2Vec features, SVM and FastKAN classifiers");
s.addText([
  { text: REGNO ? `${STUDENT}  ·  ${REGNO}` : STUDENT, options: { bold: true, breakLine: true } },
  { text: "COEN870 Natural Language Processing · Dept. of Computer Engineering, Ahmadu Bello University, Zaria", options: { breakLine: true } },
  { text: "Lecturer: Dr. S. M. Yusuf · 2025/2026 session" },
], { placeholder: "body" });
s.addNotes("Introduce yourself and the project: a Hausa news topic classifier built by replicating MasakhaNEWS and improving it with three feature methods and two classifiers.");

// ---------- 2. Introduction & problem statement
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[0] });
T(s, "Hausa has tens of millions of speakers but few NLP tools");
const rows = [
  ["Problem", "News sites, radio scripts and social media publish large volumes of Hausa text, but there are few tools to sort it by topic automatically."],
  ["Why it is hard", "Hausa is low-resource: small labelled datasets, hooked letters (ɓ ɗ ƙ ƴ) and spelling variation, and few pretrained models."],
  ["Goal", "Classify Hausa news into 7 topics (business, entertainment, health, politics, religion, sports, technology) and serve it as a web app."],
  ["Approach", "Replicate a 2023 benchmark, then improve it with 3 feature methods × 2 classifiers and compare against the paper."],
];
rows.forEach(([h, b], i) => {
  const y = 1.45 + i * 1.3;
  s.addShape(pres.shapes.OVAL, { x: 0.7, y: y + 0.12, w: 0.55, h: 0.55, fill: { color: i === 3 ? C.accent2 : C.accent1 }, line: { color: C.background1 }, objectName: `dot${i}` });
  s.addText(String(i + 1), { isTextBox: true, x: 0.7, y: y + 0.12, w: 0.55, h: 0.55, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, margin: 0 });
  txt(s, [{ text: h, options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } }, { text: b, options: { fontSize: 15 } }],
    { x: 1.5, y, w: 6.6, h: 1.2, margin: 0 });
});
card(s, 8.6, 1.45, 4.1, 5.2, "statCard");
stat(s, 8.95, 1.75, 3.6, fx(paperBest), "best classical weighted F1 for Hausa in the MasakhaNEWS paper (MLP)", "8A8A8A");
stat(s, 8.95, 3.4, 3.6, fx(best.weighted_f1), `our best model: ${short(best.feature)} + ${best.classifier}`, C.accent1);
stat(s, 8.95, 5.05, 3.6, `+${fx(best.weighted_f1 - paperBest)}`, "points of weighted F1 over the paper's classical baseline", C.accent2);
s.addNotes("State the problem and the aim. Point at the three numbers: the published classical baseline, our best model, and the gain.");

// ---------- 3. Related work
pres.addSection({ title: sections[1] });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[1] });
T(s, "Related work: the replicated benchmark and added methods");
const hdr = (t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: HEX.dk2 } } });
const rw = [
  [hdr("Work"), hdr("What it contributes"), hdr("Use here")],
  ["Adelani et al. (2023), MasakhaNEWS, IJCNLP-AACL", "News topic benchmark for 16 African languages incl. Hausa; classical and transformer baselines", "Replicated (char n-grams + MLP, NB, XGBoost)"],
  ["Hedderich et al. (2020), EMNLP", "Hausa VOA headline topic dataset (5 classes)", "Second test dataset"],
  ["Grootendorst (2022), BERTopic", "Embedding + clustering topic model; class-based TF-IDF (c-TF-IDF)", "Features 1 and 2"],
  ["Tulkens & van Dongen (2024), Model2Vec / Potion", "Fast static embeddings distilled from sentence transformers", "Feature 3"],
  ["Cortes & Vapnik (1995), SVM", "Max-margin classifier, strong on text", "Classifier 1"],
  ["Liu et al. (2024) KAN; Li (2024) FastKAN", "Kolmogorov-Arnold networks; FastKAN uses Gaussian RBFs for speed", "Classifier 2"],
];
s.addTable(rw, { x: 0.6, y: 1.45, w: 12.1, colW: [3.6, 5.6, 2.9], fontSize: 13, fontFace: "Calibri", color: "191919",
  border: { type: "solid", pt: 0.5, color: "D9D9D9" }, fill: { color: "FFFFFF" }, rowH: 0.62, valign: "middle", margin: 0.08 });
s.addNotes("Explain that MasakhaNEWS is the work replicated, and the other rows are the techniques required by the brief.");

// ---------- 4. Dataset
pres.addSection({ title: sections[2] });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[2] });
T(s, "Dataset: 3,173 BBC Hausa articles in 7 topics");
s.addImage({ path: R("results/figures/fig6_dataset.png"), x: 0.5, y: 1.4, w: 7.6, h: 3.8, altText: "Articles per topic, split into train, dev and test" });
card(s, 8.5, 1.4, 4.2, 5.25, "dataCard");
txt(s, [
  { text: "MasakhaNEWS Hausa (main)", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Train 2,219 · dev 317 · test 637. Headline + article text. Technology (291) and business (399) are the smallest classes.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Hausa VOA headlines (second test)", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "2,917 short headlines, 5 topics: Nigeria, Africa, World, Health, Politics.", options: { breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 8 } },
  { text: "Own Hausa challenge set (new)", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "35 new news sentences, 5 per topic, for testing on unseen text and as app examples." },
], { x: 8.8, y: 1.65, w: 3.7, h: 4.9, fontSize: 14, margin: 0 });
txt(s, [
  { text: "Preprocessing: ", options: { bold: true } },
  { text: "Unicode NFC, unify apostrophes ('yan), lowercase, remove URLs, digits and punctuation while keeping ɓ ɗ ƙ ƴ, remove ~90 Hausa stopwords. Official splits kept." },
], { x: 0.6, y: 5.4, w: 7.5, h: 1.2, fontSize: 14, margin: 0 });
s.addNotes("Describe the three data sources and the preprocessing. Mention that the classes are fairly balanced except technology and business.");

// ---------- 5. Methodology
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[2] });
T(s, "Methodology: 3 feature methods × 2 classifiers = 6 models");
const box = (x, y, w, h, t, sub, fill, ink, name) => {
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
  s.addText([{ text: t, options: { bold: true, fontSize: 15, breakLine: !!sub } }].concat(sub ? [{ text: sub, options: { fontSize: 12 } }] : []),
    { isTextBox: true, x, y, w, h, align: "center", valign: "middle", color: ink, margin: 0.05 });
};
const arrow = (x1, y1, x2, y2, n) => s.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: "8A8A8A", width: 1.5, endArrowType: "triangle" }, objectName: n });
box(0.6, 3.05, 1.9, 1.1, "Hausa text", "headline + body", C.background2, C.text2, "bIn");
arrow(2.5, 3.6, 2.9, 3.6, "a1");
box(2.9, 3.05, 2.0, 1.1, "Preprocess", "clean, stopwords", C.background2, C.text2, "bPre");
const feats = [["c-TF-IDF", "class-based term weights + class similarity"],
  ["BERTopic", `${btEmb} embedding + topic distribution`],
  ["Model2Vec", pre ? "Potion static embedding" : "static embedding"]];
feats.forEach(([t, sub], i) => {
  const y = 1.5 + i * 1.55;
  arrow(4.9, 3.6, 5.4, y + 0.55, `af${i}`);
  box(5.4, y, 2.8, 1.1, t, sub, C.accent1, C.background1, `bf${i}`);
  arrow(8.2, y + 0.55, 8.7, 3.0, `ac${i}a`); arrow(8.2, y + 0.55, 8.7, 4.2, `ac${i}b`);
});
box(8.7, 2.45, 2.0, 1.1, "SVM", "kernel, C tuned on dev", C.accent2, C.background1, "bSvm");
box(8.7, 3.65, 2.0, 1.1, "FastKAN", "RBF-KAN, tuned on dev", C.accent2, C.background1, "bKan");
arrow(10.7, 3.6, 11.0, 3.6, "a9");
box(11.0, 3.05, 1.7, 1.1, "Evaluate", "+ Gradio app", C.background2, C.text2, "bEval");
txt(s, pre
  ? `Pretrained encoders from Hugging Face: minishlab/potion-multilingual-128M (Model2Vec). BERTopic's embedding was chosen on the dev split: Potion (dev F1 ${btChoice.potion}) over paraphrase-multilingual-MiniLM-L12-v2 (${btChoice.minilm}).`
  : "Encoders in this run: Hugging Face was unreachable, so BERTopic used a local LSA embedding and Model2Vec used Model2Vec-style static vectors trained on the Hausa data. The Colab notebook reruns with MiniLM and Potion.",
  { x: 0.6, y: 6.25, w: 12.1, h: 0.65, fontSize: 12, color: "555555", italic: true, margin: 0 });
s.addNotes("Walk through the pipeline left to right. FastKAN replaces the KAN B-splines with Gaussian radial basis functions; c-TF-IDF features are reduced to 100 dimensions with SVD before FastKAN.");

// ---------- 6. Experiments: replication
pres.addSection({ title: sections[3] });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[3] });
T(s, "Experiment 1: baselines replicate within 1.2 points");
const names = Object.keys(rep.headline_text);
s.addChart(pres.charts.BAR, [
  { name: "Paper (Adelani et al., 2023)", labels: names, values: names.map((n) => rep.headline_text[n].paper_weighted_f1) },
  { name: "Our replication", labels: names, values: names.map((n) => rep.headline_text[n].ours_weighted_f1) },
], { x: 0.5, y: 1.4, w: 7.2, h: 5.3, barDir: "col", barGrouping: "clustered", chartColors: ["B0B0B0", "257DE0"],
  valAxisMinVal: 70, valAxisMaxVal: 90, valAxisMajorUnit: 5, showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0",
  dataLabelFontSize: 12, catAxisLabelFontSize: 13, valAxisLabelFontSize: 11, catAxisLabelColor: "555555", valAxisLabelColor: "555555", dataLabelColor: "191919",
  valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 12,
  showTitle: true, title: "Headline + text, weighted F1 (%), Hausa test set", titleFontSize: 13, titleColor: "191919",
  valAxisTitle: "Weighted F1 (%)", showValAxisTitle: true, valAxisTitleFontSize: 11, valAxisTitleColor: "555555", ...chartText });
card(s, 8.1, 1.4, 4.6, 5.3, "setupCard");
txt(s, [
  { text: "Replication", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Authors' setup: character 1–3-gram counts, MLP / Naive Bayes / XGBoost, weighted F1 on test.", options: { bullet: true, breakLine: true } },
  { text: `Headline only also matches: MLP ${fx(rep.headline.MLP.ours_weighted_f1)} vs ${fx(rep.headline.MLP.paper_weighted_f1)}.`, options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 6 } },
  { text: "Improvement experiments", options: { bold: true, color: C.text2, breakLine: true } },
  { text: "Features fitted on train only; settings chosen on dev; test used once.", options: { bullet: true, breakLine: true } },
  { text: "SVM: linear / RBF kernel, C ∈ {0.1, 1, 10}.", options: { bullet: true, breakLine: true } },
  { text: "FastKAN: 4 settings (hidden units, dropout, weight decay, RBF grids), early stopping, 3 seeds.", options: { bullet: true, breakLine: true } },
  { text: "Metrics: accuracy, weighted & macro F1, precision, recall.", options: { bullet: true } },
], { x: 8.35, y: 1.6, w: 4.15, h: 5.0, fontSize: 14, margin: 0, paraSpaceAfter: 4 });
s.addNotes("Show that our replication reproduces the published numbers, which validates the evaluation pipeline before improving on it.");

// ---------- 7. Improvement results
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[3] });
T(s, `Improvement: ${short(best.feature)} + ${best.classifier} reaches ${fx(best.weighted_f1)} weighted F1`);
const items = [
  ...names.map((n) => ({ label: `${n} (paper)`, v: rep.headline_text[n].paper_weighted_f1, g: "paper" })),
  { label: "AfriBERTa fine-tuned (paper)", v: 89.2, g: "paper" },
  ...runs.map((r) => ({ label: `${short(r.feature)} + ${r.classifier}`, v: r.weighted_f1, g: r.classifier })),
].sort((a, b) => a.v - b.v);
const ser = (g) => items.map((it) => (it.g === g ? +it.v.toFixed(1) : 0));
s.addChart(pres.charts.BAR, [
  { name: "Paper", labels: items.map((i) => i.label), values: ser("paper") },
  { name: "Ours: SVM", labels: items.map((i) => i.label), values: ser("SVM") },
  { name: "Ours: FastKAN (mean of 3 seeds)", labels: items.map((i) => i.label), values: ser("FastKAN") },
], { x: 0.5, y: 1.35, w: 7.9, h: 5.5, barDir: "bar", barGrouping: "stacked", chartColors: ["B0B0B0", "257DE0", "F47230"], barGapWidthPct: 45,
  valAxisMinVal: 80, valAxisMaxVal: 92, valAxisMajorUnit: 2, showValue: true, dataLabelPosition: "inEnd", dataLabelFormatCode: "0.0;;;",
  dataLabelColor: "FFFFFF", dataLabelFontSize: 11, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10, catAxisLabelColor: "555555", valAxisLabelColor: "555555",
  valGridLine: { color: "E6E6E6", size: 0.75 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 11,
  showTitle: true, title: "Weighted F1 (%) on the MasakhaNEWS Hausa test set", titleFontSize: 13, titleColor: "191919", ...chartText });
card(s, 8.8, 1.35, 3.9, 5.5, "resCard");
const beat = runs.filter((r) => r.weighted_f1 >= paperBest - 0.05);
const voaBest = [...voa].sort((a, b) => b.weighted_f1 - a.weighted_f1)[0];
const kans = runs.filter((r) => r.classifier === "FastKAN");
txt(s, [
  { text: `${beat.length} of 6 models match or beat the paper's best classical model (${fx(paperBest)}).`, options: { bullet: true, breakLine: true } },
  { text: `Best: ${short(best.feature)} + ${best.classifier} at ${fx(best.weighted_f1)}, ${best.weighted_f1 >= 89.2 ? "above" : "within " + fx(89.2 - best.weighted_f1) + " of"} fine-tuned AfriBERTa (89.2), with no transformer fine-tuning.`, options: { bullet: true, breakLine: true } },
  { text: `FastKAN trails SVM slightly (${kans.map((r) => fx(r.weighted_f1)).join(", ")}) and is stable across seeds (±${fx(Math.max(...kans.map((r) => r.std_weighted_f1)))}).`, options: { bullet: true, breakLine: true } },
  { text: `Challenge set: ${fx(bestChal.accuracy)}% accuracy (${bestChal.feature} + ${bestChal.classifier}).`, options: { bullet: true, breakLine: true } },
  { text: `VOA headlines: best ${fx(voaBest.weighted_f1)} (${short(voaBest.feature)} + ${voaBest.classifier}); short headlines are harder.`, options: { bullet: true } },
], { x: 9.05, y: 1.6, w: 3.45, h: 5.1, fontSize: 14, margin: 0, paraSpaceAfter: 6 });
s.addNotes("Main result. Compare the six models with the paper. Explain why SVM beats FastKAN on about 2,200 training documents: the KAN has many more parameters per input.");

// ---------- 8. Discussion & conclusion
pres.addSection({ title: sections[4] });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: sections[4] });
T(s, "Discussion and conclusion");
const hasAbl = loc.length > 0 && fs.existsSync(R("results/figures/fig8_encoder_ablation.png"));
if (hasAbl) {
  s.addImage({ path: R("results/figures/fig8_encoder_ablation.png"), x: 0.5, y: 1.35, w: 5.7, h: 2.66, altText: "Pretrained vs Hausa-trained encoders" });
  s.addImage({ path: R("results/figures/fig3_confusion_best.png"), x: 1.35, y: 4.1, w: 3.45, h: 2.92, altText: "Confusion matrix of the best model" });
} else {
  s.addImage({ path: R("results/figures/fig3_confusion_best.png"), x: 0.5, y: 1.4, w: 4.6, h: 3.89, altText: "Confusion matrix of the best model" });
}
const lim = pre ? "Small dataset (2,219 training articles) and a single official split; FastKAN would likely benefit from more data."
  : "Pretrained encoders (MiniLM, Potion) were not reachable in this run; local encoders were used.";
const abl = hasAbl
  ? `Encoders trained on the Hausa data beat the pretrained ones: Model2Vec-style ${fx(get(loc, "Model2Vec (Potion)", "SVM"))} vs Potion ${fx(get(runs, "Model2Vec (Potion)", "SVM"))}; BERTopic ${fx(get(loc, "BERTopic", "SVM"))} vs ${fx(get(runs, "BERTopic", "SVM"))} (SVM). MiniLM was poor on Hausa (dev ${btChoice.minilm}).`
  : "Topic-aware features (c-TF-IDF, BERTopic topic distribution) help both classifiers.";
const tx = hasAbl ? 6.5 : 5.3;
txt(s, [
  { text: "Discussion", options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } },
  { text: "Sports, health and religion are easiest; technology is hardest (smallest class, often read as business).", options: { bullet: true, breakLine: true } },
  { text: abl, options: { bullet: true, breakLine: true } },
  { text: `Limitation: ${lim}`, options: { bullet: true, breakLine: true } },
  { text: " ", options: { breakLine: true, fontSize: 6 } },
  { text: "Conclusion", options: { bold: true, fontSize: 17, color: C.text2, breakLine: true } },
  { text: `Replicated MasakhaNEWS Hausa baselines to within 1.2 points; best new model raises weighted F1 from ${fx(paperBest)} to ${fx(best.weighted_f1)} on CPU.`, options: { bullet: true, breakLine: true } },
  { text: "Delivered a Gradio app that compares all 6 models with Hausa topic names.", options: { bullet: true, breakLine: true } },
  { text: "Future work: Hausa-trained Model2Vec distillation, FasterKAN, AfroXLMR features.", options: { bullet: true } },
], { x: tx, y: 1.35, w: 12.7 - tx, h: 5.6, fontSize: 14, margin: 0, paraSpaceAfter: 5 });
s.addNotes("Discuss errors (technology vs business), the limitation, then conclude and show the app.");

(async () => {
  const out = R("report/COEN870_Hausa_Topic_Classification_Report.pptx");
  await pres.writeFile({ fileName: out });
  if (applyTheme) await applyTheme(out, THEME);
  console.log("wrote", out);
})();
