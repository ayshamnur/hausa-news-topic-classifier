"""COEN870 Hausa Topic Classification App (Gradio).

Run:  python app/app.py     then open http://127.0.0.1:7860
"""
import sys
import warnings
from pathlib import Path

import gradio as gr
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

FEATURE_NAMES = {"c-TF-IDF": "c-TF-IDF", "BERTopic": "BERTopic", "Model2Vec": "Model2Vec"}
HAUSA = {"business": "Kasuwanci", "entertainment": "Nishaɗi", "health": "Lafiya", "politics": "Siyasa",
         "religion": "Addini", "sports": "Wasanni", "technology": "Fasaha"}

MODELS = {}
for p in sorted((ROOT / "models").glob("masakhanews__*.joblib")):
    _, feat, clf = p.stem.split("__")
    MODELS[f"{FEATURE_NAMES[feat]} + {clf}"] = joblib.load(p)

results = pd.read_csv(ROOT / "results" / "experiments.csv")
results["feature"] = results["feature"].str.replace(" (Potion)", "", regex=False)
board = results[results.dataset == "masakhanews"][["feature", "classifier", "weighted_f1", "accuracy", "macro_f1", "backend"]]
board = board.sort_values("weighted_f1", ascending=False).round(1)
BEST = f"{board.iloc[0].feature} + {board.iloc[0].classifier}"
BACKENDS = "  \n".join(f"- {f}: {b}" for f, b in board.groupby("feature").backend.first().items())
DEFAULT = BEST if BEST in MODELS else next(iter(MODELS))
examples = pd.read_csv(ROOT / "data" / "challenge_set" / "hausa_challenge_set.csv").groupby("label").head(1)


def classify(text, model_name):
    if not text or not text.strip():
        return {}, "Rubuta labari da Hausa (type some Hausa text)."
    model = MODELS[model_name]
    probs = model.predict_proba([text])[0]
    labels = model.encoder.classes_
    scores = {f"{l} ({HAUSA.get(l, l)})": float(p) for l, p in zip(labels, probs)}
    top = labels[probs.argmax()]
    return scores, f"**Predicted topic:** {top} ({HAUSA.get(top, top)}), confidence {probs.max():.0%}"


def compare_all(text):
    if not text or not text.strip():
        return pd.DataFrame()
    rows = []
    for name, m in MODELS.items():
        pr = m.predict_proba([text])[0]
        rows.append({"model": name, "prediction": m.encoder.classes_[pr.argmax()], "confidence": f"{pr.max():.0%}"})
    return pd.DataFrame(rows)


with gr.Blocks(title="Hausa Topic Classifier · COEN870") as demo:
    gr.Markdown("# Hausa News Topic Classifier\nCOEN870 Natural Language Processing project. "
                "Classifies Hausa news text into 7 topics using 3 feature methods "
                "(c-TF-IDF, BERTopic, Model2Vec) × 2 classifiers (SVM, FastKAN), trained on MasakhaNEWS Hausa.")
    with gr.Tab("Classify"):
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Hausa text (labari)", lines=6,
                                  placeholder="Misali: Super Eagles ta doke Ghana da ci biyu da nema...")
                model = gr.Dropdown(list(MODELS), value=DEFAULT, label="Model")
                with gr.Row():
                    btn = gr.Button("Classify", variant="primary")
                    btn_all = gr.Button("Compare all 6 models")
            with gr.Column(scale=2):
                verdict = gr.Markdown()
                probs = gr.Label(label="Topic probabilities", num_top_classes=7)
        table = gr.Dataframe(pd.DataFrame(columns=["model", "prediction", "confidence"]), label="All models", interactive=False)
        gr.Examples(examples.text.tolist(), inputs=text, label="Try an example")
        btn.click(classify, [text, model], [probs, verdict])
        text.submit(classify, [text, model], [probs, verdict])
        btn_all.click(compare_all, text, table)
    with gr.Tab("Results"):
        gr.Markdown("### Test-set results on MasakhaNEWS Hausa (weighted F1, %)")
        gr.Dataframe(board, interactive=False)
        with gr.Row():
            gr.Image(str(ROOT / "results/figures/fig2_comparison.png"), label="Comparison with the paper")
            gr.Image(str(ROOT / "results/figures/fig3_confusion_best.png"), label="Confusion matrix, best model")
        with gr.Row():
            gr.Image(str(ROOT / "results/figures/fig1_replication.png"), label="Replication")
            gr.Image(str(ROOT / "results/figures/fig4_per_class.png"), label="Per-class F1")
    with gr.Tab("About"):
        gr.Markdown(
            "**Data:** MasakhaNEWS Hausa (Adelani et al., IJCNLP-AACL 2023): 3,173 BBC Hausa articles, 7 topics.  \n"
            "**Replicated baseline:** character n-gram counts + MLP / Naive Bayes / XGBoost (paper best: 86.7 weighted F1).  \n"
            "**Improvement:** c-TF-IDF, BERTopic and Model2Vec features with SVM and FastKAN classifiers.  \n"
            "**Encoders used by these saved models:**  \n" + BACKENDS + "  \n"
            "Topics: " + ", ".join(f"{k} ({v})" for k, v in HAUSA.items()))

if __name__ == "__main__":
    demo.launch()
