#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix
)
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")


# In[2]:


# Print relative instead of absolute paths throughout the notebook
import builtins

_original_print = builtins.print
root = os.getcwd()

def relative_print(*args, **kwargs):
    args = tuple(
        arg.replace(root, ".") if isinstance(arg, str) else arg
        for arg in args
    )
    _original_print(*args, **kwargs)

builtins.print = relative_print


# In[3]:


from pathlib import Path
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from datasets import load_from_disk

load_dotenv()


# -----------------------------
# Model
# -----------------------------
DINO_MODEL_NAME = "dino_v2"  # "dino_v3" 

# -----------------------------
# Resolution
# -----------------------------
IMAGE_SIZE = 384 #512 #384 #224


# -----------------------------
# Machine-specific paths
# -----------------------------
PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))

EXP_PATH = Path(os.getenv(
    "EXPERIMENT_ROOT",
    PROJECT_PATH / f"{IMAGE_SIZE}_label_efficient_classification",
))

CACHE_DIR = EXP_PATH / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"

DATASET_PATH = Path(os.getenv(
    "DATASET_PATH",
    PROJECT_PATH / "label_efficient_classification" / "data" / "local_aqua20_data",
))


# -----------------------------
# Analysis-specific settings
# -----------------------------
RESULTS_DIR = EXP_PATH / f"{DINO_MODEL_NAME}_results" / "100_runs_cls_only"

FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

assert RESULTS_DIR.is_dir(), f"Results directory not found: {RESULTS_DIR}"

print(f"Results: {RESULTS_DIR}")
print(f"Cache:   {CACHE_DIR}")
print(f"Dataset: {DATASET_PATH}")
print(f"Outcomes: {EXP_PATH}")


# -----------------------------
# Load dataset labels
# -----------------------------
full_ds = load_from_disk(str(DATASET_PATH))
aq_train_ds = full_ds["train"]

all_train_labels = np.array([ex["label"] for ex in aq_train_ds])
all_test_labels = np.array([ex["label"] for ex in full_ds["test"]])

CLASS_NAMES = (
    aq_train_ds.features["label"].names
    if hasattr(aq_train_ds.features["label"], "names")
    else [str(i) for i in range(20)]
)


# AQUA20 naming conventions are inconsistent, so we need to rename some classes.
_RENAME = {
    "marine_dolphin": "MarineDolphin",
    "fishInGroups":   "FishInGroups",
    "seaAnemone":     "SeaAnemone",
    "seaCucumber":    "SeaCucumber",
    "seaSlug":        "SeaSlug",
    "seaUrchin":      "SeaUrchin",
}
CLASS_NAMES = [
    _RENAME.get(n, n.capitalize() if n.islower() else n)
    for n in CLASS_NAMES
]

eligible_classes = sorted(np.unique(all_train_labels).tolist())
label_remap = {orig: new for new, orig in enumerate(eligible_classes)}

train_labels = np.array([label_remap[l] for l in all_train_labels])
test_labels = np.array([label_remap[l] for l in all_test_labels])

n_train = len(train_labels)
n_test = len(test_labels)
n_classes = len(eligible_classes)
n_combined = n_train + n_test

test_idx_fixed = np.arange(n_train, n_combined)
combined_labels = np.concatenate([train_labels, test_labels])
labels_test_true = combined_labels[test_idx_fixed]

class_names_map = {i: CLASS_NAMES[eligible_classes[i]] for i in range(n_classes)}
class_names_sorted = [class_names_map[i] for i in range(n_classes)]

print(f"Train: {n_train}  Test: {n_test}  Classes: {n_classes}")


# -----------------------------
# Load experiment results
# -----------------------------
def _load(name, loader):
    path = RESULTS_DIR / name

    if path.exists():
        data = loader(path)
        print(f"  Loaded: {name}")
        return data

    print(f"  Missing: {name} (skipped)")
    return None


hp_search = _load("hp_search.csv", pd.read_csv)
full_refit = _load("full_refit.npz", np.load)
split_80_20 = _load("split_80_20.npz", np.load)
df_budgets = _load("budgets.csv", pd.read_csv)
budgets_npz = _load("budgets.npz", np.load)
df_sensitivity = _load("sensitivity_C10.csv", pd.read_csv)
df_patch = _load("patch_mean_ablation.csv", pd.read_csv)
patch_npz = _load("patch_mean_ablation.npz", np.load)


# -----------------------------
# Load baseline CLS embeddings for TSNE
# -----------------------------
def _l2_normalize(x, axis=-1, eps=1e-12):
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)

# Load CLS tokens from 01_embedding output, L2 normalise, stack
train_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_train_embeddings.npz"))
cls_train = _l2_normalize(train_npz["cls_tokens"].astype(np.float32))
del train_npz

test_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_test_embeddings.npz"))
cls_test = _l2_normalize(test_npz["cls_tokens"].astype(np.float32))
del test_npz

combined_emb_raw = np.vstack([cls_train, cls_test])
del cls_train, cls_test

assert combined_emb_raw.shape[0] == n_combined
print(f"CLS embedding dim: {combined_emb_raw.shape[1]}")


# # TSNE

# In[4]:


# Figure 2: t-SNE projection of frozen DINO embeddings
print("Computing t-SNE (this may take a moment)...")
tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
emb_2d = tsne.fit_transform(combined_emb_raw)
print(f"  KL divergence: {tsne.kl_divergence_:.3f}")

str_labels = [class_names_map[int(l)] for l in combined_labels]

fig, ax = plt.subplots(figsize=(12, 9))
sns.scatterplot(
    x=emb_2d[:, 0], y=emb_2d[:, 1],
    hue=str_labels, palette="tab20",
    alpha=0.7, s=40, ax=ax
)
ax.set_title("t-SNE Manifold Visualization (CLS-only)", fontsize=14, fontweight="bold")
ax.legend(title="Species", bbox_to_anchor=(1.05, 1), loc="upper left")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/tsne_cls.png", dpi=150, bbox_inches="tight")
fig.savefig(f"{FIGURES_DIR}/tsne_cls.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {FIGURES_DIR}/tsne_cls.pdf")


# # Define convnext Benchmark

# In[5]:


convnext_f1 = {
    "Coral": 0.9058, "Crab": 0.8571, "Diver": 1.0000, "Eel": 0.8352,
    "Fish": 0.9182, "FishInGroups": 0.7463, "Flatworm": 0.8462,
    "Jellyfish": 0.9615, "MarineDolphin": 0.7368, "Octopus": 0.7500,
    "Rayfish": 0.9634, "SeaAnemone": 0.8986, "SeaCucumber": 0.9474,
    "SeaSlug": 0.9231, "SeaUrchin": 0.8387, "Shark": 0.8649,
    "Shrimp": 0.9524, "Squid": 0.8889, "Starfish": 0.9620, "Turtle": 0.9868,
}
convnext_precision = {
    "Coral": 0.8871, "Crab": 0.9000, "Diver": 1.0000, "Eel": 0.7600,
    "Fish": 0.9182, "FishInGroups": 0.8065, "Flatworm": 0.8462,
    "Jellyfish": 0.9259, "MarineDolphin": 0.7778, "Octopus": 1.0000,
    "Rayfish": 0.9583, "SeaAnemone": 0.9155, "SeaCucumber": 1.0000,
    "SeaSlug": 0.9474, "SeaUrchin": 0.7879, "Shark": 0.8889,
    "Shrimp": 1.0000, "Squid": 1.0000, "Starfish": 0.9744, "Turtle": 0.9868,
}
convnext_recall = {
    "Coral": 0.9253, "Crab": 0.8182, "Diver": 1.0000, "Eel": 0.9268,
    "Fish": 0.9182, "FishInGroups": 0.6944, "Flatworm": 0.8462,
    "Jellyfish": 1.0000, "MarineDolphin": 0.7000, "Octopus": 0.6000,
    "Rayfish": 0.9684, "SeaAnemone": 0.8824, "SeaCucumber": 0.9000,
    "SeaSlug": 0.9000, "SeaUrchin": 0.8966, "Shark": 0.8421,
    "Shrimp": 0.9091, "Squid": 0.8000, "Starfish": 0.9500, "Turtle": 0.9868,
}

CONVNEXT_MACRO_F1 = np.mean(list(convnext_f1.values()))
CONVNEXT_ACC = 0.9069

print(f"ConvNeXt macro F1: {CONVNEXT_MACRO_F1:.4f}")
print(f"ConvNeXt accuracy: {CONVNEXT_ACC:.4f}")


# In[6]:


# Table 2: HP search over C with balanced class weights (n=10, 80/20 split)
hp_summary = (
    hp_search
    .groupby("C")
    .agg(
        val_f1_mean=("val_f1_macro", "mean"),
        val_f1_std=("val_f1_macro", "std"),
    )
    .sort_values("val_f1_mean", ascending=False)
)

print("Table 2: Hyperparameter search (n=10, 80/20 stratified split)")
print("=" * 60)
for C, row in hp_summary.iterrows():
    marker = " <-- selected" if C == hp_summary.index[0] else ""
    print(f"  C={C:<6.1f}  Val F1 = {row['val_f1_mean']:.3f} +/- {row['val_f1_std']:.3f}"
         )


# # 100%

# In[7]:


# 100% refit: headline numbers (Section 5.1)
full_f1_mean = full_refit["test_f1"].mean()
full_f1_std = full_refit["test_f1"].std()
full_acc_mean = full_refit["test_acc"].mean()
full_acc_std = full_refit["test_acc"].std()

print("100% Refit (n=100 runs)")
print("=" * 50)
print(f"  Test macro F1:  {full_f1_mean:.3f} +/- {full_f1_std:.3f}")
print(f"  Test accuracy:  {full_acc_mean:.3f} +/- {full_acc_std:.3f}")
print(f"\n  ConvNeXt F1:    {CONVNEXT_MACRO_F1:.3f}")
print(f"  ConvNeXt Acc:   {CONVNEXT_ACC:.3f}")
print(f"\n  Delta F1:      +{full_f1_mean - CONVNEXT_MACRO_F1:.3f}")
print(f"  Delta Acc:     +{full_acc_mean - CONVNEXT_ACC:.3f}")


# # 80/20

# ## overall

# In[8]:


# 80/20 split: headline numbers (Section 5.1)
split_f1_mean = split_80_20["test_f1"].mean()
split_f1_std = split_80_20["test_f1"].std()
split_acc_mean = split_80_20["test_acc"].mean()
split_acc_std = split_80_20["test_acc"].std()
split_val_mean = split_80_20["val_f1"].mean()
split_val_std = split_80_20["val_f1"].std()

print("80/20 Split (n=100 runs)")
print("=" * 50)
print(f"  Val macro F1:   {split_val_mean:.3f} +/- {split_val_std:.3f}")
print(f"  Test macro F1:  {split_f1_mean:.3f} +/- {split_f1_std:.3f}")
print(f"  Test accuracy:  {split_acc_mean:.3f} +/- {split_acc_std:.3f}")
print(f"\n  ConvNeXt F1:    {CONVNEXT_MACRO_F1:.3f}")
print(f"  ConvNeXt Acc:   {CONVNEXT_ACC:.3f}")
print(f"\n  Delta F1:      +{split_f1_mean - CONVNEXT_MACRO_F1:.3f}")
print(f"  Delta Acc:     +{split_acc_mean - CONVNEXT_ACC:.3f}")


# ### CIs

# In[9]:


ci_f1 = np.percentile(split_80_20["test_f1"], [2.5, 97.5])
ci_acc = np.percentile(split_80_20["test_acc"], [2.5, 97.5])

print("80/20 Percentile 95% CIs (n=100 runs)")
print("=" * 50)
print(f"  Macro F1 95% CI:  {ci_f1[0]:.3f}--{ci_f1[1]:.3f}")
print(f"  Accuracy 95% CI:  {ci_acc[0]:.3f}--{ci_acc[1]:.3f}")


# In[10]:


# Fraction of runs exceeding ConvNeXt macro F1
frac_above = (split_80_20["test_f1"] > CONVNEXT_MACRO_F1).mean()
n_above = (split_80_20["test_f1"] > CONVNEXT_MACRO_F1).sum()
print(f"  Runs exceeding ConvNeXt F1: {n_above}/{len(split_80_20['test_f1'])} "
      f"({frac_above:.1%})")


# ## per class

# In[11]:


# Compute per-class F1 from 80/20 predictions
test_preds_80_20 = split_80_20["test_preds"]
n_runs = test_preds_80_20.shape[0]
classes = np.arange(n_classes)

per_class_f1 = np.zeros((n_runs, n_classes))
for run in range(n_runs):
    report = classification_report(
        labels_test_true, test_preds_80_20[run],
        labels=classes, output_dict=True, zero_division=0
    )
    for cls in classes:
        per_class_f1[run, cls] = report[str(cls)]["f1-score"]

# Build comparison table
rows = []
for cls in classes:
    name = class_names_map[cls]
    n_test_cls = int((labels_test_true == cls).sum())
    ours_mean = per_class_f1[:, cls].mean()
    ours_std = per_class_f1[:, cls].std()
    cv_f1 = convnext_f1.get(name, np.nan)
    rows.append({
        "class_name": name,
        "n": n_test_cls,
        "ours_f1_mean": ours_mean,
        "ours_f1_std": ours_std,
        "convnext_f1": cv_f1,
        "delta_f1": ours_mean - cv_f1,
    })

df_perclass = pd.DataFrame(rows)

print("Table 4: Per-class F1 at 80/20 split (n=100) vs ConvNeXt")
print("=" * 70)
print(f"{'Class':<18s} {'n':>4s} {'Ours F1':>12s} {'ConvNeXt':>9s} {'Delta':>8s}")
for _, r in df_perclass.iterrows():
    marker = "+" if r["delta_f1"] > 0 else ""
    print(f"  {r['class_name']:<16s} {r['n']:>4d} "
          f"{r['ours_f1_mean']:.3f} +/- {r['ours_f1_std']:.3f} "
          f"{r['convnext_f1']:.3f}  {marker}{r['delta_f1']:.3f}")

macro_ours = df_perclass["ours_f1_mean"].mean()
macro_ours_std = split_80_20["test_f1"].std()
print(f"\n  {'Macro avg.':<16s}      {macro_ours:.3f} +/- {macro_ours_std:.3f} "
      f"{CONVNEXT_MACRO_F1:.3f}  +{macro_ours - CONVNEXT_MACRO_F1:.3f}")

n_wins = (df_perclass["delta_f1"] > 0).sum()
print(f"\nClasses beating ConvNeXt: {n_wins}/{n_classes}")


# In[12]:


df_delta = df_perclass.sort_values("delta_f1", ascending=True).copy()

fig, ax = plt.subplots(figsize=(8, 8))
colors = ["steelblue" if d > 0 else "salmon" for d in df_delta["delta_f1"]]

ax.barh(
    df_delta["class_name"],
    df_delta["delta_f1"],
    xerr=df_delta["ours_f1_std"],
    color=colors,
    edgecolor="white",
    capsize=3,
    error_kw={"ecolor": "0.3", "linewidth": 1}
)

ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("\u0394F1 (Ours \u2212 ConvNeXt)", fontsize=12)
ax.set_title("Per-Class F1 Difference (with \u00b11 SD Error Bars)",
             fontweight="bold", fontsize=13)
ax.xaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/delta_f1_per_class_cls.pdf", dpi=300)
plt.show()


# ### Class imbalance correlation and visualisation

# In[13]:


# Class imbalance: Spearman correlation (80/20, n=100 runs)
from scipy.stats import spearmanr

_train_support = np.bincount(train_labels, minlength=n_classes)
_train_sizes = _train_support.astype(int)
_names = df_perclass["class_name"].values
_ours_f1 = df_perclass["ours_f1_mean"].values
_deltas = df_perclass["delta_f1"].values

rho_f1, pval_f1 = spearmanr(_train_sizes, _ours_f1)
rho_delta, pval_delta = spearmanr(_train_sizes, _deltas)

print("Class imbalance vs. performance (80/20, n=100 runs)")
print("=" * 55)
print(f"  Absolute F1 vs class size:  rho = {rho_f1:+.3f}, p = {pval_f1:.3f}")
print(f"  Delta F1 vs class size:     rho = {rho_delta:+.3f}, p = {pval_delta:.3f}")


# In[14]:


# Class imbalance scatter: absolute per-class F1 (80/20)
_train_sizes = np.bincount(train_labels, minlength=n_classes).astype(int)
_names = df_perclass["class_name"].values
_ours_f1 = df_perclass["ours_f1_mean"].values
_ours_sd = df_perclass["ours_f1_std"].values



_label_offsets = {
    "Octopus":         (0, -12),
    "MarineDolphin":   (0, 13),
    "Shrimp":          (10, 0),
    "Squid":           (12, -10),
    "SeaCucumber":     (12, -8),
    "Crab":            (12, 8),
    "Diver":           (12, 8),
    "Flatworm":        (12, -7),
    "Shark":           (12, -8),
    "SeaSlug":         (12, -9),
    "Jellyfish":       (12, 8),
    "SeaUrchin":       (12, 8),
    "Starfish":        (12, -8),
    "Eel":             (12, 8),
    "FishInGroups":    (12, 8),
    "Turtle":          (12, -8),
    "Rayfish":         (12, -8),
    "SeaAnemone":      (12, -8),
    "Coral":           (12, 8),
    "Fish":            (12, 8),
}

_x_ticks = [20, 50, 100, 200, 500, 1000, 2000]

fig, ax = plt.subplots(figsize=(12, 7))

ax.errorbar(
    _train_sizes, _ours_f1, yerr=_ours_sd,
    fmt="none", ecolor="0.55", elinewidth=1,
    capsize=2.5, zorder=2, alpha=0.45,
)
ax.scatter(
    _train_sizes, _ours_f1,
    s=60, c="steelblue", zorder=3, edgecolors="white",
)

ax.set_xscale("log")
ax.set_xlim(18, 2700)

_y_pad = 0.10 * ((_ours_f1 + _ours_sd).max() - (_ours_f1 - _ours_sd).min())
ax.set_ylim(
    max(0.0, (_ours_f1 - _ours_sd).min() - _y_pad),
    min(1.01, (_ours_f1 + _ours_sd).max() + _y_pad),
)

ax.set_xticks(_x_ticks)
ax.set_xticklabels([f"{x:,}" for x in _x_ticks])
ax.minorticks_off()

for i, name in enumerate(_names):
    dx, dy = _label_offsets.get(name, (10, 5))
    label = name#_display_names.get(name, name.capitalize())
    ax.annotate(
        label, (_train_sizes[i], _ours_f1[i]),
        textcoords="offset points", xytext=(dx, dy),
        fontsize=8, va="center", ha="left", annotation_clip=False,
    )

ax.text(
    0.99, 0.02,
    f"Spearman $\\rho$ = {rho_f1:+.2f}   n = {n_classes} classes",
    transform=ax.transAxes, ha="right", va="bottom",
    fontsize=10, color="0.25",
)
ax.set_xlabel("Official training-partition class size (log scale)", fontsize=12)
ax.set_ylabel("Mean per-class F1 on the official test set", fontsize=12)
ax.set_title(
    "Per-class F1 by training class size (80/20, n=100 runs)",
    loc="left", fontweight="bold", fontsize=13, pad=12,
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, which="major", linestyle="-", linewidth=0.8, alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/f1_vs_class_size.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {FIGURES_DIR}/f1_vs_class_size.pdf")


# In[15]:


# Class imbalance scatter: delta F1 vs ConvNeXt (80/20)
_train_sizes = np.bincount(train_labels, minlength=n_classes).astype(int)
_names = df_perclass["class_name"].values
_deltas = df_perclass["delta_f1"].values
_ours_sd = df_perclass["ours_f1_std"].values


_label_offsets = {
    "Octopus":         (10, 4),
    "MarineDolphin":   (10, -6),
    "Shrimp":          (10, 9),
    "Diver":           (10, 9),
    "Squid":           (10, -7),
    "Flatworm":        (10, 5),
    "Shark":           (10, -5),
    "SeaCucumber":     (10, -3),
    "SeaSlug":         (10, -6),
    "SeaAnemone":      (10, -9),
    "Crab":            (10, 5),
    "Jellyfish":       (10, -5),
    "SeaUrchin":       (10, 5),
    "Starfish":        (10, -5),
    "Turtle":          (10, 6),
    "Rayfish":         (10, 6),
    "Coral":           (10, 5),
}

_x_ticks = [20, 50, 100, 200, 500, 1000, 2000]

fig, ax = plt.subplots(figsize=(12, 7))

ax.errorbar(
    _train_sizes, _deltas, yerr=_ours_sd,
    fmt="none", ecolor="0.55", elinewidth=1,
    capsize=2.5, zorder=2, alpha=0.45,
)
ax.scatter(
    _train_sizes, _deltas,
    s=60, c="steelblue", zorder=3, edgecolors="white",
)

ax.set_xscale("log")
ax.set_xlim(_train_sizes.min() * 0.72, _train_sizes.max() * 1.50)

_y_pad = 0.10 * ((_deltas + _ours_sd).max() - (_deltas - _ours_sd).min())
ax.set_ylim((_deltas - _ours_sd).min() - _y_pad, (_deltas + _ours_sd).max() + _y_pad)

ax.set_xticks(_x_ticks)
ax.set_xticklabels([f"{x:,}" for x in _x_ticks])
ax.minorticks_off()

for i, name in enumerate(_names):
    dx, dy = _label_offsets.get(name, (10, 0))
    label = name#_display_names.get(name, name.capitalize())
    ax.annotate(
        label, (_train_sizes[i], _deltas[i]),
        textcoords="offset points", xytext=(dx, dy),
        fontsize=8, va="center", ha="left", annotation_clip=False,
    )

ax.axhline(0, color="black", linewidth=0.9, zorder=2)
ax.text(
    0.99, 0.02,
    f"Spearman $\\rho$ = {rho_delta:+.2f}   n = {n_classes} classes",
    transform=ax.transAxes, ha="right", va="bottom",
    fontsize=10, color="0.25",
)
ax.set_xlabel("Official training-partition class size (log scale)", fontsize=12)
ax.set_ylabel(
    "Mean per-class \u0394F1 on the official test set\n"
    "(ours \u2212 published ConvNeXt point estimate)",
    fontsize=12,
)
ax.set_title(
    "Per-class performance difference by training class size (80/20, n=100 runs)",
    loc="left", fontweight="bold", fontsize=13, pad=12,
)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(True, which="major", linestyle="-", linewidth=0.8, alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/delta_f1_vs_class_size.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {FIGURES_DIR}/delta_f1_vs_class_size.pdf")


# # Confusion Matrix

# In[16]:


# Figure 5: Confusion matrix (mean counts, colored by proportion)
cm_sum = np.zeros((n_classes, n_classes), dtype=float)
for run in range(test_preds_80_20.shape[0]):
    cm_sum += confusion_matrix(labels_test_true, test_preds_80_20[run],
                               labels=np.arange(n_classes))
cm_mean = cm_sum / test_preds_80_20.shape[0]
cm_norm = cm_mean / cm_mean.sum(axis=1, keepdims=True)

# Annotation array: integer mean counts
annot = np.round(cm_mean).astype(int).astype(str)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
            xticklabels=class_names_sorted, yticklabels=class_names_sorted,
            square=True, cbar_kws={"label": "Proportion"}, ax=ax,
            linewidths=0.5, linecolor="white")
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True", fontsize=12)
ax.set_title("Confusion Matrix (Full Supervision, Mean Counts over 100 Runs)",
             fontweight="bold", fontsize=13)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/confusion_matrix_cls.pdf", dpi=300)
plt.show()
print(f"Saved: {FIGURES_DIR}/confusion_matrix_cls.pdf")


# In[17]:


# ── Confusion analysis: base-rate-adjusted ──────────────────────────────────
# Raw off-diagonal counts are dominated by large classes (Fish n=538,
# Coral n=348). Row-normalised rates (cm_norm) already correct for
# true-class size and give P(pred=j | true=i), which is the fair
# comparison across class pairs.

# Top confusion pairs by RAW COUNT vs by RATE
pairs_raw = []
pairs_rate = []
for i in range(n_classes):
    for j in range(n_classes):
        if i == j:
            continue
        pairs_raw.append({
            "true": class_names_map[i],
            "pred": class_names_map[j],
            "mean_count": cm_mean[i, j],
            "rate": cm_norm[i, j],
            "n_true": int((labels_test_true == i).sum()),
        })
        pairs_rate.append(pairs_raw[-1])

df_conf_raw = pd.DataFrame(pairs_raw).sort_values("mean_count", ascending=False)
df_conf_rate = pd.DataFrame(pairs_rate).sort_values("rate", ascending=False)

total_off_diag = cm_mean.sum() - np.trace(cm_mean)

print("Top-10 confusion pairs by RAW COUNT (mean over 100 runs)")
print("=" * 75)
print(f"{'True':<18s} {'Pred':<18s} {'Count':>7s} {'Rate':>7s} {'n_true':>7s}")
for _, r in df_conf_raw.head(10).iterrows():
    print(f"  {r['true']:<16s} {r['pred']:<16s} {r['mean_count']:>7.1f} "
          f"{r['rate']:>6.1%} {r['n_true']:>7d}")

print(f"\nTotal off-diagonal (mean): {total_off_diag:.1f}")

print("\n\nTop-10 confusion pairs by RATE (row-normalised)")
print("=" * 75)
print(f"{'True':<18s} {'Pred':<18s} {'Rate':>7s} {'Count':>7s} {'n_true':>7s}")
for _, r in df_conf_rate.head(10).iterrows():
    print(f"  {r['true']:<16s} {r['pred']:<16s} {r['rate']:>6.1%} "
          f"{r['mean_count']:>7.1f} {r['n_true']:>7d}")

# ── Focus: fish/coral/anemone/fishInGroups cluster ─────────────────────────
focus = ["Fish", "Coral", "SeaAnemone", "FishInGroups"]
print("\n\nFocal cluster: Fish / Coral / SeaAnemone / FishInGroups")
print("=" * 75)
print(f"{'True':<18s} {'Pred':<18s} {'Rate':>7s} {'Count':>7s}")
for _, r in df_conf_rate.iterrows():
    if r["true"] in focus and r["pred"] in focus:
        print(f"  {r['true']:<16s} {r['pred']:<16s} {r['rate']:>6.1%} "
              f"{r['mean_count']:>7.1f}")

# Fraction of total confusions attributable to this cluster
cluster_count = df_conf_raw[
    df_conf_raw["true"].isin(focus) & df_conf_raw["pred"].isin(focus)
]["mean_count"].sum()
print(f"\nCluster accounts for {cluster_count:.1f} / {total_off_diag:.1f} "
      f"= {cluster_count / total_off_diag:.1%} of all confusions (raw count)")

# ── Rank of fish→seaAnemone by rate vs by count ───────────────────────────
for pair_name, t, p in [("Fish→SeaAnemone", "Fish", "SeaAnemone"),
                         ("SeaAnemone→Fish", "SeaAnemone", "Fish"),
                         ("Fish→FishInGroups", "Fish", "FishInGroups"),
                         ("Coral→SeaAnemone", "Coral", "SeaAnemone")]:
    rank_raw = df_conf_raw.reset_index(drop=True)
    rank_raw["rank"] = range(1, len(rank_raw) + 1)
    rank_rate = df_conf_rate.reset_index(drop=True)
    rank_rate["rank"] = range(1, len(rank_rate) + 1)

    rr = rank_raw[(rank_raw["true"] == t) & (rank_raw["pred"] == p)].iloc[0]
    rt = rank_rate[(rank_rate["true"] == t) & (rank_rate["pred"] == p)].iloc[0]
    print(f"  {pair_name:<25s}  rank by count: {rr['rank']:>3d}  "
          f"rank by rate: {rt['rank']:>3d}  rate: {rt['rate']:.1%}")


# # Weighted F1

# In[18]:


support = np.array([(labels_test_true == c).sum() for c in range(n_classes)])

weighted_f1_80_20 = np.array([
    f1_score(labels_test_true, test_preds_80_20[run],
             labels=np.arange(n_classes), average="weighted", zero_division=0)
    for run in range(test_preds_80_20.shape[0])
])

convnext_weighted_f1 = np.average(
    [convnext_f1[class_names_map[c]] for c in range(n_classes)],
    weights=support,
)

print("Weighted (support-averaged) F1 — 80/20 (n=100 runs)")
print("=" * 55)
print(f"  Ours weighted F1:     {weighted_f1_80_20.mean():.3f} +/- {weighted_f1_80_20.std():.3f}")
print(f"  ConvNeXt weighted F1: {convnext_weighted_f1:.3f}")
print(f"  Delta:               +{weighted_f1_80_20.mean() - convnext_weighted_f1:.3f}")
print(f"  (macro delta was     +{split_80_20['test_f1'].mean() - CONVNEXT_MACRO_F1:.3f})")

# 100% efit
if "test_preds" in getattr(full_refit, "files", []):
    rp = full_refit["test_preds"]
    rp = rp[0] if rp.ndim == 2 else rp
    refit_weighted = f1_score(labels_test_true, rp, labels=np.arange(n_classes),
                              average="weighted", zero_division=0)
    print(f"\n  100% refit weighted F1: {refit_weighted:.3f}"
          f"  (Delta +{refit_weighted - convnext_weighted_f1:.3f})")


# ### CIs

# In[19]:


ci_weighted = np.percentile(weighted_f1_80_20, [2.5, 97.5])
print(f"  Weighted F1 95% CI 80/20: {ci_weighted[0]:.3f}--{ci_weighted[1]:.3f}")


# ## Bootstrap uncertainty for 100% refit

# In[20]:


from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 42073

rng = np.random.default_rng(BOOTSTRAP_SEED)
classes = np.arange(n_classes)

full_refit_pred = full_refit["test_preds"]

if full_refit_pred.ndim == 2:
    assert np.all(full_refit_pred == full_refit_pred[0])
    full_refit_pred = full_refit_pred[0]

class_test_indices = {
    cls: np.where(labels_test_true == cls)[0]
    for cls in classes
}

bootstrap_f1 = np.zeros(N_BOOTSTRAP)
bootstrap_weighted_f1 = np.zeros(N_BOOTSTRAP)
bootstrap_accuracy = np.zeros(N_BOOTSTRAP)

for bootstrap_run in tqdm(
    range(N_BOOTSTRAP),
    desc="Bootstrap 100% refit",
):
    test_indices = []

    for cls in classes:
        cls_indices = class_test_indices[cls]
        sampled_indices = rng.choice(
            cls_indices,
            size=len(cls_indices),
            replace=True,
        )
        test_indices.extend(sampled_indices.tolist())

    test_indices = np.array(test_indices, dtype=int)

    bootstrap_f1[bootstrap_run] = f1_score(
        labels_test_true[test_indices],
        full_refit_pred[test_indices],
        labels=classes,
        average="macro",
        zero_division=0,
    )

    bootstrap_weighted_f1[bootstrap_run] = f1_score(
        labels_test_true[test_indices],
        full_refit_pred[test_indices],
        labels=classes,
        average="weighted",
        zero_division=0,
    )

    bootstrap_accuracy[bootstrap_run] = accuracy_score(
        labels_test_true[test_indices],
        full_refit_pred[test_indices],
    )

full_f1 = f1_score(
    labels_test_true,
    full_refit_pred,
    labels=classes,
    average="macro",
    zero_division=0,
)

full_weighted_f1 = f1_score(
    labels_test_true,
    full_refit_pred,
    labels=classes,
    average="weighted",
    zero_division=0,
)

full_accuracy = accuracy_score(
    labels_test_true,
    full_refit_pred,
)

bootstrap_summary = pd.DataFrame([
    {
        "metric": "macro_f1",
        "estimate": full_f1,
        "ci_95_low": np.percentile(bootstrap_f1, 2.5),
        "ci_95_high": np.percentile(bootstrap_f1, 97.5),
    },
    {
        "metric": "weighted_f1",
        "estimate": full_weighted_f1,
        "ci_95_low": np.percentile(bootstrap_weighted_f1, 2.5),
        "ci_95_high": np.percentile(bootstrap_weighted_f1, 97.5),
    },
    {
        "metric": "accuracy",
        "estimate": full_accuracy,
        "ci_95_low": np.percentile(bootstrap_accuracy, 2.5),
        "ci_95_high": np.percentile(bootstrap_accuracy, 97.5),
    },
])

print("100% refit")
print(f"  Macro F1:    {full_f1:.4f}")
print(
    f"  95% CI:      "
    f"{np.percentile(bootstrap_f1, 2.5):.4f}--"
    f"{np.percentile(bootstrap_f1, 97.5):.4f}"
)
print(f"  Weighted F1: {full_weighted_f1:.4f}")
print(
    f"  95% CI:      "
    f"{np.percentile(bootstrap_weighted_f1, 2.5):.4f}--"
    f"{np.percentile(bootstrap_weighted_f1, 97.5):.4f}"
)
print(f"  Accuracy:    {full_accuracy:.4f}")
print(
    f"  95% CI:      "
    f"{np.percentile(bootstrap_accuracy, 2.5):.4f}--"
    f"{np.percentile(bootstrap_accuracy, 97.5):.4f}"
)

bootstrap_summary.to_csv(
    RESULTS_DIR / "bootstrap_full_refit.csv",
    index=False,
)

np.savez_compressed(
    RESULTS_DIR / "bootstrap_full_refit.npz",
    macro_f1=bootstrap_f1,
    weighted_f1=bootstrap_weighted_f1,
    accuracy=bootstrap_accuracy,
)

print(f"Saved: {RESULTS_DIR}/bootstrap_full_refit.csv")
print(f"Saved: {RESULTS_DIR}/bootstrap_full_refit.npz")


# # Budget summary

# In[21]:


# Table 3: Mean test-set performance across absolute label budgets
BUDGETS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]

budget_summary = (
    df_budgets
    .groupby("budget_per_class")
    .agg(
        test_f1_mean=("test_f1_macro", "mean"),
        test_f1_std=("test_f1_macro", "std"),
        test_acc_mean=("test_accuracy", "mean"),
        test_acc_std=("test_accuracy", "std"),
    )
    .loc[BUDGETS]
)

# Append 80/20 and 100% rows
row_80_20 = {
    "test_f1_mean": split_80_20["test_f1"].mean(),
    "test_f1_std": split_80_20["test_f1"].std(),
    "test_acc_mean": split_80_20["test_acc"].mean(),
    "test_acc_std": split_80_20["test_acc"].std(),
}
row_full = {
    "test_f1_mean": full_refit["test_f1"].mean(),
    "test_f1_std": full_refit["test_f1"].std(),
    "test_acc_mean": full_refit["test_acc"].mean(),
    "test_acc_std": full_refit["test_acc"].std(),
}

print("Table 3: Mean test-set performance (n=100 runs)")
print("=" * 60)
for budget, row in budget_summary.iterrows():
    print(f"  {budget:>3d}/cls  F1 = {row['test_f1_mean']:.3f} +/- {row['test_f1_std']:.3f}"
          f"  Acc = {row['test_acc_mean']:.3f} +/- {row['test_acc_std']:.3f}")
print(f"  {'80/20':>6s}  F1 = {row_80_20['test_f1_mean']:.3f} +/- {row_80_20['test_f1_std']:.3f}"
      f"  Acc = {row_80_20['test_acc_mean']:.3f} +/- {row_80_20['test_acc_std']:.3f}")
print(f"  {'100%':>6s}  F1 = {row_full['test_f1_mean']:.3f} +/- {row_full['test_f1_std']:.3f}"
      f"  Acc = {row_full['test_acc_mean']:.3f} +/- {row_full['test_acc_std']:.3f}")


# In[22]:


# Per-budget: fraction of runs exceeding ConvNeXt
for budget in BUDGETS:
    mask = df_budgets["budget_per_class"] == budget
    f1s = df_budgets.loc[mask, "test_f1_macro"].values
    frac = (f1s > CONVNEXT_MACRO_F1).mean()
    print(f"  {budget:>3d}/cls: {frac:.0%} of runs exceed ConvNeXt")


# In[23]:


# Figure 3: Label efficiency curve
model_name = DINO_MODEL_NAME.split("_")[0].upper() + DINO_MODEL_NAME.split("_")[1]
budget_agg = df_budgets.groupby("budget_per_class").agg(
    f1_mean=("test_f1_macro", "mean"),
    f1_std=("test_f1_macro", "std"),
).loc[BUDGETS]

means = budget_agg["f1_mean"].values
stds = budget_agg["f1_std"].values

fig, ax = plt.subplots(figsize=(8, 5))
ax.fill_between(BUDGETS, means - stds, means + stds, alpha=0.2, color="steelblue")
ax.plot(BUDGETS, means, "o-", color="steelblue", linewidth=2, markersize=6,
        label=f"Frozen {model_name} CLS + Logistic Regression")
ax.axhline(CONVNEXT_MACRO_F1, ls="--", color="crimson", linewidth=1.5,
           label=f"ConvNeXt fully supervised ({CONVNEXT_MACRO_F1:.3f})")
ax.set_xlabel("Labeled examples per class", fontsize=12)
ax.set_ylabel("Test Macro F1", fontsize=12)
ax.set_title(f"Label Efficiency: Frozen {model_name} CLS + LR vs. Fully Supervised ConvNeXt",
             fontweight="bold", fontsize=13)
ax.set_xscale("log")
ax.set_xticks(BUDGETS)
ax.set_xticklabels(BUDGETS)
ax.legend(fontsize=10, frameon=True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/f1_vs_budget_cls.pdf", dpi=300)
plt.show()
print(f"Saved: {FIGURES_DIR}/f1_vs_budget_cls.pdf")


# ## per class budget

# In[24]:


import numpy as np
from sklearn.metrics import classification_report

BUDGETS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]

data = np.load(f"{RESULTS_DIR}/budgets.npz")
test_preds_array = data["test_preds"]  # (n_budgets, n_runs, n_test)
labels_test_true = data["test_true"]

n_runs = test_preds_array.shape[1]

print("Per-class F1 (mean ± std, n=100) across absolute label budgets")
print("=" * 140)

header = f"{'Class':<18s}"
for b in BUDGETS:
    header += f"  {b:>10d}/cls"
print(header)
print("-" * 140)

for cls in range(n_classes):
    name = class_names_map[cls]
    line = f"  {name:<16s}"
    for bi, budget in enumerate(BUDGETS):
        f1s = np.array([
            classification_report(
                labels_test_true, test_preds_array[bi, run],
                labels=np.arange(n_classes), output_dict=True, zero_division=0
            )[str(cls)]["f1-score"]
            for run in range(n_runs)
        ])
        line += f"  {f1s.mean():.3f}±{f1s.std():.3f}"
    print(line)


# # Appendix

# In[ ]:


combined_emb_patch = np.load(os.path.join(RESULTS_DIR, "embeddings_patch_mean.npy"))
print(f"Patch-mean embeddings: {combined_emb_patch.shape}")

print("Computing t-SNE for patch-mean (this may take a moment)...")
tsne_patch = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
patch_2d = tsne_patch.fit_transform(combined_emb_patch)
print(f"  KL divergence: {tsne_patch.kl_divergence_:.3f}")

str_labels = [class_names_map[int(l)] for l in combined_labels]

fig, ax = plt.subplots(figsize=(12, 9))
sns.scatterplot(
    x=patch_2d[:, 0], y=patch_2d[:, 1],
    hue=str_labels, palette="tab20",
    alpha=0.7, s=40, ax=ax
)
ax.set_title("t-SNE Manifold Visualization", fontsize=14, fontweight="bold")
ax.legend(title="Species", bbox_to_anchor=(1.05, 1), loc="upper left")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(f"{FIGURES_DIR}/tsne_patchmean.png", dpi=150, bbox_inches="tight")
fig.savefig(f"{FIGURES_DIR}/tsne_patchmean.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {FIGURES_DIR}/tsne_patchmean.pdf")


# # save to CSV

# In[ ]:


# Export all manuscript-relevant AQUA20 outcomes to one tidy CSV

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix

OUTPUT_CSV = Path(RESULTS_DIR) / "paper_results_summary.csv"
rows = []


def add_result(
    section,
    metric,
    estimate=np.nan,
    std=np.nan,
    ci_95_low=np.nan,
    ci_95_high=np.nan,
    regime="",
    class_name="",
    budget_per_class=np.nan,
    C=np.nan,
    benchmark=np.nan,
    delta=np.nan,
    n_runs=np.nan,
    n_train=np.nan,
    n_test=np.nan,
    count=np.nan,
    fraction=np.nan,
    true_class="",
    predicted_class="",
    notes="",
):
    rows.append({
        "section": section,
        "regime": regime,
        "class_name": class_name,
        "budget_per_class": budget_per_class,
        "C": C,
        "true_class": true_class,
        "predicted_class": predicted_class,
        "metric": metric,
        "estimate": estimate,
        "std": std,
        "ci_95_low": ci_95_low,
        "ci_95_high": ci_95_high,
        "benchmark": benchmark,
        "delta": delta,
        "n_runs": n_runs,
        "n_train": n_train,
        "n_test": n_test,
        "count": count,
        "fraction": fraction,
        "notes": notes,
    })


classes = np.arange(n_classes)
train_support = np.bincount(train_labels, minlength=n_classes)
test_support = np.bincount(labels_test_true, minlength=n_classes)

# ------------------------------------------------------------------
# Dataset information
# ------------------------------------------------------------------
add_result("dataset", "number_of_classes", n_classes)
add_result("dataset", "training_images", n_train)
add_result("dataset", "test_images", n_test)
add_result("dataset", "total_images", n_train + n_test)

for cls in classes:
    add_result(
        "dataset_class_counts",
        "class_support",
        class_name=class_names_map[cls],
        n_train=int(train_support[cls]),
        n_test=int(test_support[cls]),
    )

# ------------------------------------------------------------------
# ConvNeXt reference values
# ------------------------------------------------------------------
convnext_weighted = np.average(
    [convnext_f1[class_names_map[c]] for c in classes],
    weights=test_support,
)

add_result("convnext_baseline", "macro_f1", CONVNEXT_MACRO_F1)
add_result("convnext_baseline", "weighted_f1", convnext_weighted)
add_result("convnext_baseline", "accuracy", CONVNEXT_ACC)

for cls in classes:
    name = class_names_map[cls]
    add_result(
        "convnext_per_class",
        "f1",
        estimate=convnext_f1[name],
        class_name=name,
        n_test=int(test_support[cls]),
    )
    add_result(
        "convnext_per_class",
        "precision",
        estimate=convnext_precision[name],
        class_name=name,
        n_test=int(test_support[cls]),
    )
    add_result(
        "convnext_per_class",
        "recall",
        estimate=convnext_recall[name],
        class_name=name,
        n_test=int(test_support[cls]),
    )

# ------------------------------------------------------------------
# Hyperparameter search
# ------------------------------------------------------------------
for C_value, group in hp_search.groupby("C"):
    add_result(
        "hyperparameter_search",
        "validation_macro_f1",
        estimate=group["val_f1_macro"].mean(),
        std=group["val_f1_macro"].std(),
        regime="80/20 validation",
        C=float(C_value),
        n_runs=len(group),
        notes="selected" if C_value == hp_summary["val_f1_mean"].idxmax() else "",
    )

# ------------------------------------------------------------------
# Repeated 80/20 results
# ------------------------------------------------------------------
split_preds = split_80_20["test_preds"]
split_macro = np.asarray(split_80_20["test_f1"])
split_acc = np.asarray(split_80_20["test_acc"])
split_val = np.asarray(split_80_20["val_f1"])

split_weighted = np.array([
    f1_score(
        labels_test_true,
        pred,
        labels=classes,
        average="weighted",
        zero_division=0,
    )
    for pred in split_preds
])

overall_80_20 = [
    ("macro_f1", split_macro, CONVNEXT_MACRO_F1),
    ("weighted_f1", split_weighted, convnext_weighted),
    ("accuracy", split_acc, CONVNEXT_ACC),
]

for metric, values, baseline in overall_80_20:
    add_result(
        "headline_results",
        metric,
        estimate=values.mean(),
        std=values.std(),
        regime="80/20",
        benchmark=baseline,
        delta=values.mean() - baseline,
        n_runs=len(values),
        n_train=n_train,
        n_test=n_test,
    )

add_result(
    "headline_results",
    "validation_macro_f1",
    estimate=split_val.mean(),
    std=split_val.std(),
    regime="80/20",
    n_runs=len(split_val),
)

n_above = int((split_macro > CONVNEXT_MACRO_F1).sum())
add_result(
    "headline_results",
    "runs_above_convnext_macro_f1",
    regime="80/20",
    count=n_above,
    fraction=n_above / len(split_macro),
    n_runs=len(split_macro),
)

# ------------------------------------------------------------------
# Full-training result and bootstrap confidence intervals
# ------------------------------------------------------------------
full_pred = np.asarray(full_refit["test_preds"])
if full_pred.ndim == 2:
    full_pred = full_pred[0]

full_metrics = {
    "macro_f1": f1_score(
        labels_test_true, full_pred,
        labels=classes, average="macro", zero_division=0
    ),
    "weighted_f1": f1_score(
        labels_test_true, full_pred,
        labels=classes, average="weighted", zero_division=0
    ),
    "accuracy": accuracy_score(labels_test_true, full_pred),
}

full_baselines = {
    "macro_f1": CONVNEXT_MACRO_F1,
    "weighted_f1": convnext_weighted,
    "accuracy": CONVNEXT_ACC,
}

bootstrap_lookup = (
    bootstrap_summary.set_index("metric").to_dict("index")
    if "bootstrap_summary" in globals()
    else {}
)

for metric, estimate in full_metrics.items():
    boot = bootstrap_lookup.get(metric, {})
    baseline = full_baselines[metric]

    add_result(
        "headline_results",
        metric,
        estimate=estimate,
        ci_95_low=boot.get("ci_95_low", np.nan),
        ci_95_high=boot.get("ci_95_high", np.nan),
        regime="100% refit",
        benchmark=baseline,
        delta=estimate - baseline,
        n_runs=1,
        n_train=n_train,
        n_test=n_test,
    )

# ------------------------------------------------------------------
# Absolute label-budget results
# ------------------------------------------------------------------
for budget, group in df_budgets.groupby("budget_per_class"):
    macro_values = group["test_f1_macro"].to_numpy()
    acc_values = group["test_accuracy"].to_numpy()

    actual_labels = int(np.minimum(train_support, int(budget)).sum())
    label_fraction = actual_labels / n_train
    budget_n_above = int((macro_values > CONVNEXT_MACRO_F1).sum())

    add_result(
        "label_budgets",
        "macro_f1",
        estimate=macro_values.mean(),
        std=macro_values.std(ddof=1),
        regime="absolute budget",
        budget_per_class=int(budget),
        benchmark=CONVNEXT_MACRO_F1,
        delta=macro_values.mean() - CONVNEXT_MACRO_F1,
        n_runs=len(group),
        n_train=actual_labels,
        n_test=n_test,
    )

    add_result(
        "label_budgets",
        "accuracy",
        estimate=acc_values.mean(),
        std=acc_values.std(ddof=1),
        regime="absolute budget",
        budget_per_class=int(budget),
        benchmark=CONVNEXT_ACC,
        delta=acc_values.mean() - CONVNEXT_ACC,
        n_runs=len(group),
        n_train=actual_labels,
        n_test=n_test,
    )

    add_result(
        "label_budgets",
        "actual_training_labels",
        estimate=actual_labels,
        regime="absolute budget",
        budget_per_class=int(budget),
        fraction=label_fraction,
    )

    add_result(
        "label_budgets",
        "runs_above_convnext_macro_f1",
        regime="absolute budget",
        budget_per_class=int(budget),
        count=budget_n_above,
        fraction=budget_n_above / len(group),
        n_runs=len(group),
    )

# ------------------------------------------------------------------
# Per-class results for the repeated 80/20 experiment
# ------------------------------------------------------------------
per_class_split_f1 = np.array([
    f1_score(
        labels_test_true,
        pred,
        labels=classes,
        average=None,
        zero_division=0,
    )
    for pred in split_preds
])

for cls in classes:
    name = class_names_map[cls]
    values = per_class_split_f1[:, cls]
    baseline = convnext_f1[name]

    add_result(
        "per_class_80_20",
        "f1",
        estimate=values.mean(),
        std=values.std(),
        regime="80/20",
        class_name=name,
        benchmark=baseline,
        delta=values.mean() - baseline,
        n_runs=len(values),
        n_train=int(train_support[cls]),
        n_test=int(test_support[cls]),
    )

add_result(
    "per_class_80_20",
    "classes_above_convnext",
    regime="80/20",
    count=int(
        sum(
            per_class_split_f1[:, cls].mean()
            > convnext_f1[class_names_map[cls]]
            for cls in classes
        )
    ),
    fraction=np.mean([
        per_class_split_f1[:, cls].mean()
        > convnext_f1[class_names_map[cls]]
        for cls in classes
    ]),
)

# ------------------------------------------------------------------
# Per-class F1 across all absolute budgets
# ------------------------------------------------------------------
budget_preds = budgets_npz["test_preds"]
budget_true = (
    budgets_npz["test_true"]
    if "test_true" in budgets_npz.files
    else labels_test_true
)

for budget_index, budget in enumerate(BUDGETS):
    predictions = budget_preds[budget_index]

    scores = np.array([
        f1_score(
            budget_true,
            pred,
            labels=classes,
            average=None,
            zero_division=0,
        )
        for pred in predictions
    ])

    for cls in classes:
        name = class_names_map[cls]
        values = scores[:, cls]
        baseline = convnext_f1[name]

        add_result(
            "per_class_label_budgets",
            "f1",
            estimate=values.mean(),
            std=values.std(),
            regime="absolute budget",
            class_name=name,
            budget_per_class=int(budget),
            benchmark=baseline,
            delta=values.mean() - baseline,
            n_runs=len(values),
            n_train=int(min(train_support[cls], budget)),
            n_test=int(test_support[cls]),
        )

# ------------------------------------------------------------------
# Mean confusion-matrix counts and row-normalised rates
# ------------------------------------------------------------------
cm_total = np.zeros((n_classes, n_classes), dtype=float)

for pred in split_preds:
    cm_total += confusion_matrix(
        labels_test_true,
        pred,
        labels=classes,
    )

cm_mean_export = cm_total / len(split_preds)
cm_rate_export = np.divide(
    cm_mean_export,
    cm_mean_export.sum(axis=1, keepdims=True),
    out=np.zeros_like(cm_mean_export),
    where=cm_mean_export.sum(axis=1, keepdims=True) != 0,
)

for true_cls in classes:
    for pred_cls in classes:
        add_result(
            "confusion_matrix",
            "confusion",
            regime="80/20",
            true_class=class_names_map[true_cls],
            predicted_class=class_names_map[pred_cls],
            count=cm_mean_export[true_cls, pred_cls],
            fraction=cm_rate_export[true_cls, pred_cls],
            n_runs=len(split_preds),
            n_test=int(test_support[true_cls]),
        )

# ------------------------------------------------------------------
# Save
# ------------------------------------------------------------------
results_export = pd.DataFrame(rows)

sort_columns = [
    "section",
    "regime",
    "budget_per_class",
    "class_name",
    "true_class",
    "predicted_class",
    "metric",
]

results_export = results_export.sort_values(
    sort_columns,
    na_position="last",
).reset_index(drop=True)

results_export.to_csv(
    OUTPUT_CSV,
    index=False,
    float_format="%.8f",
)

print(f"Saved {len(results_export):,} result rows to:")
print(OUTPUT_CSV)
display(results_export.head(20))


# In[ ]:


get_ipython().system('jupyter nbconvert --to script 04_analysis.ipynb')


# In[ ]:




