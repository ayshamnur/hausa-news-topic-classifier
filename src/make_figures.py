"""Step 3: charts for the report (results/figures/*.png)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing import ROOT, load_masakhanews

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#b0b0b0", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 13, "axes.titlecolor": INK, "legend.frameon": False,
})

rep = json.load(open(ROOT / "results" / "replication.json"))
exp = json.load(open(ROOT / "results" / "experiments.json"))
runs = pd.DataFrame(exp["runs"])
SHORT = {"c-TF-IDF": "c-TF-IDF", "BERTopic": "BERTopic", "Model2Vec (Potion)": "Model2Vec"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200, facecolor="white")
    plt.close(fig)


# 1. replication: paper vs ours
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, field, title in zip(axes, ["headline", "headline_text"], ["Headline only", "Headline + text"]):
    names = list(rep[field])
    x = np.arange(len(names))
    paper = [rep[field][n]["paper_weighted_f1"] for n in names]
    ours = [rep[field][n]["ours_weighted_f1"] for n in names]
    ax.bar(x - 0.2, paper, 0.38, color=GRAY, label="Paper (Adelani et al., 2023)")
    ax.bar(x + 0.2, ours, 0.38, color=BLUE, label="Our replication")
    for i, (p, o) in enumerate(zip(paper, ours)):
        ax.text(i - 0.2, p + 0.6, f"{p:.1f}", ha="center", fontsize=9, color=INK2)
        ax.text(i + 0.2, o + 0.6, f"{o:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x, names); ax.set_title(title); ax.set_ylim(60, 95)
axes[0].set_ylabel("Weighted F1 (%)")
fig.suptitle("Replication of the MasakhaNEWS Hausa baselines (test set)", fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
fig.savefig(FIG / "fig1_replication.png", dpi=200, facecolor="white"); plt.close(fig)

# 2. main comparison on MasakhaNEWS
m = runs[runs.dataset == "masakhanews"]
rows = [(f"{n} (paper)", rep["headline_text"][n]["paper_weighted_f1"], 0, GRAY) for n in rep["headline_text"]]
rows += [("AfriBERTa fine-tuned (paper)", 89.2, 0, "#8a8a8a"), ("AfroXLMR-large fine-tuned (paper)", 92.2, 0, "#8a8a8a")]
rows += [(f"{SHORT[r.feature]} + {r.classifier}", r.weighted_f1, r.std_weighted_f1, BLUE if r.classifier == "SVM" else ORANGE)
         for r in m.itertuples()]
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(10, 6))
y = np.arange(len(rows))
ax.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=0.65)
for i, r in enumerate(rows):
    if r[2] > 0:
        ax.errorbar(r[1], i, xerr=r[2], color=INK2, lw=1, capsize=3)
for i, r in enumerate(rows):
    ax.text(r[1] + r[2] + 0.3, i, f"{r[1]:.1f}", va="center", fontsize=9.5, color=INK)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(75, 95); ax.grid(axis="y", visible=False)
ax.set_xlabel("Weighted F1 on the MasakhaNEWS Hausa test set (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Ours: SVM"), Patch(color=ORANGE, label="Ours: FastKAN (mean of 3 seeds)"),
                   Patch(color=GRAY, label="Paper: classical"), Patch(color="#8a8a8a", label="Paper: fine-tuned transformer")],
          loc="lower right", fontsize=9.5)
ax.set_title("Our 6 models vs the published Hausa results")
save(fig, "fig2_comparison.png")

# 3. confusion matrix of the best MasakhaNEWS model
best = m.sort_values("weighted_f1").iloc[-1]
labels = exp["labels"]["masakhanews"]
cm = np.array(best.confusion)
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.imshow(cm, cmap="Blues"); ax.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                color="white" if cm[i, j] > cm.max() * 0.55 else INK)
ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right"); ax.set_yticks(range(len(labels)), labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title(f"Best model: {SHORT[best.feature]} + {best.classifier} ({best.weighted_f1:.1f} wF1)")
save(fig, "fig3_confusion_best.png")

# 4. per-class F1 heatmap
pc = pd.DataFrame([r.per_class_f1 for r in m.itertuples()],
                  index=[f"{SHORT[r.feature]} + {r.classifier}" for r in m.itertuples()])[labels]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.imshow(pc.values, cmap="Blues", vmin=60, vmax=100, aspect="auto"); ax.grid(False)
for i in range(pc.shape[0]):
    for j in range(pc.shape[1]):
        v = pc.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10, color="white" if v > 88 else INK)
ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right"); ax.set_yticks(range(len(pc)), pc.index)
ax.set_title("Per-class F1 (%) on the MasakhaNEWS test set")
save(fig, "fig4_per_class.png")

# 5. second dataset (VOA headlines)
v = runs[runs.dataset == "voa"]
if len(v):
    feats = list(SHORT)
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(feats))
    for k, (clf, col) in enumerate([("SVM", BLUE), ("FastKAN", ORANGE)]):
        vals = [v[(v.feature == f) & (v.classifier == clf)].weighted_f1.iloc[0] for f in feats]
        errs = [v[(v.feature == f) & (v.classifier == clf)].std_weighted_f1.iloc[0] for f in feats]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, yerr=errs, color=col, label=clf,
               error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for i, val in enumerate(vals):
            ax.text(i + (k - 0.5) * 0.38, val + errs[i] + 1.0, f"{val:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, [SHORT[f] for f in feats]); ax.set_ylim(50, 90); ax.set_ylabel("Weighted F1 (%)")
    ax.legend(loc="upper right", ncol=2); ax.set_title("Second dataset: Hausa VOA headlines (5 topics)")
    save(fig, "fig5_voa.png")

# 6. dataset class distribution
counts = pd.concat([load_masakhanews(s).assign(split=s) for s in ["train", "dev", "test"]])
tab = counts.groupby(["label", "split"]).size().unstack()[["train", "dev", "test"]].sort_values("train")
fig, ax = plt.subplots(figsize=(8, 4))
left = np.zeros(len(tab))
for split, col in zip(["train", "dev", "test"], [BLUE, AQUA, ORANGE]):
    ax.barh(tab.index, tab[split], left=left, color=col, label=split, height=0.62, edgecolor="white", linewidth=2)
    left += tab[split].values
for i, t in enumerate(left):
    ax.text(t + 6, i, int(t), va="center", fontsize=9.5)
ax.grid(axis="y", visible=False); ax.set_xlabel("Articles")
ax.set_xlim(0, 620); ax.legend(loc="lower right", ncol=1); ax.set_title(f"MasakhaNEWS Hausa: {int(left.sum())} articles, 7 topics")
save(fig, "fig6_dataset.png")

# 7. FastKAN validation curves
fig, ax = plt.subplots(figsize=(8, 4))
for r, col in zip(m[m.classifier == "FastKAN"].itertuples(), [BLUE, ORANGE, AQUA]):
    h = pd.DataFrame(r.history)
    ax.plot(h.epoch, 100 * h.val_weighted_f1, color=col, lw=2, label=SHORT[r.feature])
ax.set_xlabel("Epoch"); ax.set_ylabel("Dev weighted F1 (%)"); ax.legend(loc="lower right")
ax.set_title("FastKAN training: dev-set F1 per epoch (early stopping)")
save(fig, "fig7_fastkan_curves.png")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))

# 8. ablation: pretrained encoders vs encoders trained locally on the Hausa data
loc_path = ROOT / "results" / "experiments_local_encoders.json"
if loc_path.exists() and exp.get("pretrained_models_used"):
    loc = pd.DataFrame(json.load(open(loc_path))["runs"])
    loc = loc[loc.dataset == "masakhanews"]
    pairs = [(f, c) for f in ["BERTopic", "Model2Vec (Potion)"] for c in ["SVM", "FastKAN"]]
    lab = [f"{SHORT[f]} + {c}" for f, c in pairs]
    pv = [m[(m.feature == f) & (m.classifier == c)].weighted_f1.iloc[0] for f, c in pairs]
    lv = [loc[(loc.feature == f) & (loc.classifier == c)].weighted_f1.iloc[0] for f, c in pairs]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(pairs))
    ax.bar(x - 0.2, pv, 0.38, color=GRAY, label="Pretrained Potion encoder")
    ax.bar(x + 0.2, lv, 0.38, color=AQUA, label="Encoder trained on Hausa data (LSA / static PPMI-SVD)")
    for i in range(len(pairs)):
        ax.text(i - 0.2, pv[i] + 0.15, f"{pv[i]:.1f}", ha="center", fontsize=9)
        ax.text(i + 0.2, lv[i] + 0.15, f"{lv[i]:.1f}", ha="center", fontsize=9)
    ax.axhline(rep["headline_text"]["MLP"]["paper_weighted_f1"], color=INK2, lw=1, ls="--", label="Paper's best classical model (MLP)")
    ax.set_xticks(x, lab); ax.set_ylim(80, 92); ax.set_ylabel("Weighted F1 (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    ax.set_title("Ablation: pretrained vs Hausa-trained encoders (MasakhaNEWS test)")
    save(fig, "fig8_encoder_ablation.png")
    print("ablation figure written")
