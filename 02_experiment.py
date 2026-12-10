#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import time
import numpy as np
import pandas as pd
from datetime import datetime
from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm


# In[2]:


# Note: This suppresses warnings about having fewer features than test samples. Given that this is expected in our absolute budget situation, it should be alright to do so.
import warnings

warnings.filterwarnings(
    "ignore",
    message="The number of unique classes is greater than 50% of the number of samples.*",
    category=UserWarning,
)


# In[3]:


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


# In[4]:


from pathlib import Path
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


# -----------------------------
# Experiment settings
# -----------------------------
DINO_MODEL_NAME = "dino_v2"  # "dino_v3"

IMAGE_SIZE = 384 #512 #384 #224 

RANDOM_SEED = 42
N_RUNS = 100
N_RUNS_HYPER = 10
RANDOM_SEED_HYPER = 42072

BUDGETS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
TARGET_VAL = 50


# -----------------------------
# Machine-specific paths
# -----------------------------
PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))

EXP_PATH = Path(os.getenv(
    "EXPERIMENT_ROOT",
    PROJECT_PATH / f"{IMAGE_SIZE}_label_efficient_classification",
))

DATASET_PATH = Path(os.getenv(
    "DATASET_PATH",
    PROJECT_PATH / "label_efficient_classification" / "data" / "local_aqua20_data",
))

CACHE_DIR = EXP_PATH / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"


# -----------------------------
# Classifier configs
# -----------------------------
lr_configs = [
    {"C": 0.1,    "class_weight": "balanced", "label": "C=0.1_Balanced"},
    {"C": 1.0,    "class_weight": "balanced", "label": "C=1.0_Balanced"},
    {"C": 10.0,   "class_weight": "balanced", "label": "C=10.0_Balanced"},
    {"C": 100.0,  "class_weight": "balanced", "label": "C=100.0_Balanced"},
    {"C": 1000.0, "class_weight": "balanced", "label": "C=1000.0_Balanced"},
]

LR_MAX_ITER = 5000
LR_TOL = 1e-8


# -----------------------------
# Output directory
# -----------------------------
_date_str = datetime.now().strftime("%Y%m%d")

RESULTS_DIR = EXP_PATH / f"{DINO_MODEL_NAME}_results" / f"{N_RUNS}_runs_cls_only"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Resolution: {IMAGE_SIZE} × {IMAGE_SIZE}")
print(f"Results:    {RESULTS_DIR}")
print(f"Cache:      {CACHE_DIR}")
print(f"Dataset:    {DATASET_PATH}")
print(f"Outcomes:   {EXP_PATH}")


# In[5]:


full_ds = load_from_disk(DATASET_PATH)
aq_train_ds = full_ds["train"]
aq_test_ds  = full_ds["test"]

all_train_labels = np.array([ex["label"] for ex in aq_train_ds])
all_test_labels  = np.array([ex["label"] for ex in aq_test_ds])

CLASS_NAMES = (
    aq_train_ds.features["label"].names
    if hasattr(aq_train_ds.features["label"], "names")
    else [str(i) for i in range(20)]
)
print("Classes:", CLASS_NAMES)


# Remap to contiguous labels

eligible_classes = sorted(np.unique(all_train_labels).tolist())
label_remap = {orig: new for new, orig in enumerate(eligible_classes)}

train_labels = np.array([label_remap[l] for l in all_train_labels])
test_labels  = np.array([label_remap[l] for l in all_test_labels])

n_train    = len(train_labels)
n_test     = len(test_labels)
n_classes  = len(eligible_classes)
n_combined = n_train + n_test

test_idx_fixed  = np.arange(n_train, n_combined)
combined_labels = np.concatenate([train_labels, test_labels])
class_names_map = {i: CLASS_NAMES[eligible_classes[i]] for i in range(n_classes)}

print(f"Train: {n_train}  Test: {n_test}  Classes: {n_classes}")


# In[6]:


def create_fractional_split(train_labels, n_combined, val_frac, seed_int):
    """Split training data into seed (labeled) and validation sets by fraction.

    When val_frac <= 0, all training data goes to seed (no validation holdout).
    The RNG is still advanced via permutation to keep seed consumption consistent.
    """
    rng = np.random.default_rng(seed_int)
    classes = np.unique(train_labels)
    val_indices, seed_indices = [], []

    for cls in classes:
        cls_idx = np.where(train_labels == cls)[0]
        n_cls = len(cls_idx)
        perm = rng.permutation(n_cls)

        if val_frac <= 0:
            n_val = 0
        else:
            n_val = max(1, round(n_cls * val_frac))
            n_val = min(n_val, n_cls - 1)  # keep at least 1 seed

        val_indices.extend(cls_idx[perm[:n_val]].tolist())
        seed_indices.extend(cls_idx[perm[n_val:]].tolist())

    seed_mask = np.zeros(n_combined, dtype=bool)
    seed_mask[np.array(seed_indices, dtype=int)] = True
    return seed_mask, np.array(val_indices, dtype=int)


def create_absolute_split(train_labels, n_combined, target_seeds, seed_int):
    """Sample min(b, n_cls) training examples per class. No validation holdout."""
    rng = np.random.default_rng(seed_int)
    classes = np.unique(train_labels)
    seed_indices = []

    for cls in classes:
        cls_idx = np.where(train_labels == cls)[0]
        n_seeds = min(target_seeds, len(cls_idx))
        perm = rng.permutation(len(cls_idx))
        seed_indices.extend(cls_idx[perm[:n_seeds]].tolist())

    seed_mask = np.zeros(n_combined, dtype=bool)
    seed_mask[np.array(seed_indices, dtype=int)] = True
    return seed_mask


# In[7]:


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

# Train at indices [0, n_train), test at [n_train, n_combined)
# test_idx_fixed indexes into this combined array for evaluation
combined_emb_raw = np.vstack([cls_train, cls_test])
del cls_train, cls_test

assert combined_emb_raw.shape[0] == n_combined
print(f"CLS embedding dim: {combined_emb_raw.shape[1]}")


# # Hyperparameter search 

# In[8]:


VAL_FRAC_HYPER = 0.2
labels_test_true = combined_labels[test_idx_fixed]

grid_search_rows = []
grid_predictions = {}

for cfg in lr_configs:
    for run in tqdm(range(N_RUNS_HYPER), desc=f"Grid {cfg['label']}"):
        seed_int = (RANDOM_SEED_HYPER + run) if RANDOM_SEED_HYPER is not None else None

        seed_mask, val_idx = create_fractional_split(
            train_labels, n_combined, VAL_FRAC_HYPER, seed_int)
        labels_val_true = combined_labels[val_idx]

        clf = LogisticRegression(
            C=cfg["C"],
            class_weight=cfg["class_weight"],
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
            solver="lbfgs"
        )
        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_val = clf.predict(combined_emb_raw[val_idx])
        val_f1 = float(f1_score(labels_val_true, pred_val, average="macro", zero_division=0))

        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])

        grid_search_rows.append({
            "config_label": cfg["label"],
            "C": cfg["C"],
            "run": run,
            "val_f1_macro": val_f1,

        })
        grid_predictions[(cfg["label"], run)] = {

            "val_true": labels_val_true,
            "val_pred": pred_val,
            "seed_mask": seed_mask,
        }

# Select best config by validation F1
grid_df = pd.DataFrame(grid_search_rows)
grid_summary = grid_df.groupby("config_label").agg(
    val_f1_mean=("val_f1_macro", "mean"),
    val_f1_std=("val_f1_macro", "std"),
).sort_values("val_f1_mean", ascending=False)

print(grid_summary)

best_label = grid_summary.index[0]
lr_config = [c for c in lr_configs if c["label"] == best_label][0]
print(f"\nSelected: {lr_config}")

# Save
grid_df.to_csv(f"{RESULTS_DIR}/hp_search.csv", index=False)
np.savez_compressed(
    f"{RESULTS_DIR}/hp_search.npz",
    C_values=np.array([c["C"] for c in lr_configs]),
    val_f1=grid_df.pivot(index="run", columns="C", values="val_f1_macro").values,
)
print(f"Saved: {RESULTS_DIR}/hp_search.npz")


# # full validation run with 80/20 train/val split

# In[9]:


VAL_FRAC = 0.2
split_80_20_rows = []
split_80_20_preds = np.zeros((N_RUNS, n_test), dtype=int)

for run in tqdm(range(N_RUNS), desc="80/20 split"):
    seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

    seed_mask, val_idx = create_fractional_split(
        train_labels, n_combined, VAL_FRAC, seed_int)
    labels_val_true = combined_labels[val_idx]

    clf = LogisticRegression(
        C=lr_config["C"],
        class_weight=lr_config["class_weight"],
        max_iter=LR_MAX_ITER,
        tol=LR_TOL,
        solver="lbfgs"
    )
    clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

    pred_val = clf.predict(combined_emb_raw[val_idx])
    val_f1 = float(f1_score(labels_val_true, pred_val, average="macro", zero_division=0))

    pred_test = clf.predict(combined_emb_raw[test_idx_fixed])
    test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
    test_acc = float(accuracy_score(labels_test_true, pred_test))

    split_80_20_rows.append({
        "run": run,
        "val_f1_macro": val_f1,
        "test_f1_macro": test_f1,
        "test_accuracy": test_acc,
    })
    split_80_20_preds[run] = pred_test

df_80_20 = pd.DataFrame(split_80_20_rows)
print(df_80_20[["val_f1_macro", "test_f1_macro", "test_accuracy"]].agg(["mean", "std"]))

np.savez_compressed(
    f"{RESULTS_DIR}/split_80_20.npz",
    val_f1=df_80_20["val_f1_macro"].values,
    test_f1=df_80_20["test_f1_macro"].values,
    test_acc=df_80_20["test_accuracy"].values,
    test_preds=split_80_20_preds,
    test_true=labels_test_true,
)
print(f"Saved: {RESULTS_DIR}/split_80_20.npz")


# # Full 100% refit on hyperparam validated parameters

# In[10]:


VAL_FRAC_FULL = 0.0
full_refit_rows = []
full_refit_preds = np.zeros((N_RUNS, n_test), dtype=int)

for run in tqdm(range(N_RUNS), desc="100% refit"):
        seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

        seed_mask, val_idx = create_fractional_split(
            train_labels, n_combined, VAL_FRAC_FULL, seed_int)

        clf = LogisticRegression(
            C=lr_config["C"],
            class_weight=lr_config["class_weight"],
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
            solver="lbfgs"
        )
        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])
        test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
        test_acc = float(accuracy_score(labels_test_true, pred_test))

        full_refit_rows.append({
            "run": run,
            "test_f1_macro": test_f1,
            "test_accuracy": test_acc,
        })
        full_refit_preds[run] = pred_test

df_full = pd.DataFrame(full_refit_rows)
print(df_full[["test_f1_macro", "test_accuracy"]].agg(["mean", "std"]))

np.savez_compressed(
    f"{RESULTS_DIR}/full_refit.npz",
    test_f1=df_full["test_f1_macro"].values,
    test_acc=df_full["test_accuracy"].values,
    test_preds=full_refit_preds,
    test_true=labels_test_true,
)
print(f"Saved: {RESULTS_DIR}/full_refit.npz")


# # Absolute budget test run

# In[11]:


budget_rows = []
budget_preds = {}

for budget in BUDGETS:
    budget_preds[budget] = []

    for run in tqdm(range(N_RUNS), desc=f"Budget {budget}/cls"):
        seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

        seed_mask = create_absolute_split(
            train_labels, n_combined, budget, seed_int)

        clf = LogisticRegression(
            C=lr_config["C"],
            class_weight=lr_config["class_weight"],
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
            solver="lbfgs"
        )
        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])
        test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
        test_acc = float(accuracy_score(labels_test_true, pred_test))

        budget_rows.append({
            "run": run,
            "budget_per_class": budget,
            "test_f1_macro": test_f1,
            "test_accuracy": test_acc,
        })
        budget_preds[budget].append({"test_true": labels_test_true, "test_pred": pred_test})

df_budgets = pd.DataFrame(budget_rows)
print(df_budgets.groupby("budget_per_class")[["test_f1_macro", "test_accuracy"]].agg(["mean", "std"]))

# Save metrics
df_budgets.to_csv(f"{RESULTS_DIR}/budgets.csv", index=False)

# Save predictions per budget
test_preds_array = np.zeros((len(BUDGETS), N_RUNS, n_test), dtype=int)
for bi, budget in enumerate(BUDGETS):
    for run in range(N_RUNS):
        test_preds_array[bi, run] = budget_preds[budget][run]["test_pred"]

np.savez_compressed(
    f"{RESULTS_DIR}/budgets.npz",
    budgets=np.array(BUDGETS),
    test_preds=test_preds_array,
    test_true=labels_test_true,
)
print(f"Saved: {RESULTS_DIR}/budgets.csv")
print(f"Saved: {RESULTS_DIR}/budgets.npz")


# # Ablations
# 
# ## sensitivity analysis for C=10 on absolute budget

# In[12]:


C_SENSITIVITY = 10.0

sensitivity_rows = []
sensitivity_preds = {}

for budget in BUDGETS:
    sensitivity_preds[budget] = []

    for run in tqdm(range(N_RUNS), desc=f"C={C_SENSITIVITY} budget={budget}"):
        seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

        seed_mask = create_absolute_split(
            train_labels, n_combined, budget, seed_int)

        clf = LogisticRegression(
            C=C_SENSITIVITY,
            class_weight="balanced",
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
            solver="lbfgs"
        )
        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])
        test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
        test_acc = float(accuracy_score(labels_test_true, pred_test))

        sensitivity_rows.append({
            "run": run,
            "budget_per_class": budget,
            "test_f1_macro": test_f1,
            "test_accuracy": test_acc,
        })
        sensitivity_preds[budget].append({"test_true": labels_test_true, "test_pred": pred_test})

# Also run 80/20 at C=10 for the last row of the sensitivity table
for run in tqdm(range(N_RUNS), desc=f"C={C_SENSITIVITY} 80/20"):
    seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

    seed_mask, val_idx = create_fractional_split(
        train_labels, n_combined, 0.2, seed_int)

    clf = LogisticRegression(
        C=C_SENSITIVITY,
        class_weight="balanced",
        max_iter=LR_MAX_ITER,
        tol=LR_TOL,
        solver="lbfgs"
    )
    clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

    pred_test = clf.predict(combined_emb_raw[test_idx_fixed])
    test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
    test_acc = float(accuracy_score(labels_test_true, pred_test))

    sensitivity_rows.append({
        "run": run,
        "budget_per_class": "80/20",
        "test_f1_macro": test_f1,
        "test_accuracy": test_acc,
    })

df_sensitivity = pd.DataFrame(sensitivity_rows)
print(df_sensitivity.groupby("budget_per_class")[["test_f1_macro"]].agg(["mean", "std"]))

df_sensitivity.to_csv(f"{RESULTS_DIR}/sensitivity_C10.csv", index=False)
print(f"Saved: {RESULTS_DIR}/sensitivity_C10.csv")


# # Ablation 2: Patch Mean

# In[ ]:


# Load patch-mean embeddings
train_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_train_embeddings.npz"))
patch_train = train_npz["patch_mean"].astype(np.float32)
del train_npz

test_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_test_embeddings.npz"))
patch_test = test_npz["patch_mean"].astype(np.float32)
del test_npz

combined_emb_patch = np.vstack([patch_train, patch_test])
del patch_train, patch_test
assert combined_emb_patch.shape[0] == n_combined
print(f"Patch-mean embedding dim: {combined_emb_patch.shape[1]}")

# --- Absolute budgets with patch-mean ---
patch_budget_rows = []
patch_budget_preds = {}

for budget in BUDGETS:
    patch_budget_preds[budget] = []

    for run in tqdm(range(N_RUNS), desc=f"Patch-mean budget={budget}"):
        seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

        seed_mask = create_absolute_split(
            train_labels, n_combined, budget, seed_int)

        clf = LogisticRegression(
            C=lr_config["C"],
            class_weight=lr_config["class_weight"],
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
            solver="lbfgs"
        )
        clf.fit(combined_emb_patch[seed_mask], combined_labels[seed_mask])

        pred_test = clf.predict(combined_emb_patch[test_idx_fixed])
        test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
        test_acc = float(accuracy_score(labels_test_true, pred_test))

        patch_budget_rows.append({
            "run": run,
            "budget_per_class": budget,
            "test_f1_macro": test_f1,
            "test_accuracy": test_acc,
        })
        patch_budget_preds[budget].append({"test_true": labels_test_true, "test_pred": pred_test})

# --- 80/20 with patch-mean ---
patch_80_20_preds = np.zeros((N_RUNS, n_test), dtype=int)

for run in tqdm(range(N_RUNS), desc="Patch-mean 80/20"):
    seed_int = (RANDOM_SEED + run) if RANDOM_SEED is not None else None

    seed_mask, val_idx = create_fractional_split(
        train_labels, n_combined, 0.2, seed_int)

    clf = LogisticRegression(
        C=lr_config["C"],
        class_weight=lr_config["class_weight"],
        max_iter=LR_MAX_ITER,
        tol=LR_TOL,
        solver="lbfgs"
    )
    clf.fit(combined_emb_patch[seed_mask], combined_labels[seed_mask])

    pred_test = clf.predict(combined_emb_patch[test_idx_fixed])
    test_f1 = float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0))
    test_acc = float(accuracy_score(labels_test_true, pred_test))

    patch_budget_rows.append({
        "run": run,
        "budget_per_class": "80/20",
        "test_f1_macro": test_f1,
        "test_accuracy": test_acc,
    })
    patch_80_20_preds[run] = pred_test

# --- Save ---
df_patch = pd.DataFrame(patch_budget_rows)
print(df_patch.groupby("budget_per_class")[["test_f1_macro"]].agg(["mean", "std"]))

df_patch.to_csv(f"{RESULTS_DIR}/patch_mean_ablation.csv", index=False)

patch_preds_array = np.zeros((len(BUDGETS), N_RUNS, n_test), dtype=int)
for bi, budget in enumerate(BUDGETS):
    for run in range(N_RUNS):
        patch_preds_array[bi, run] = patch_budget_preds[budget][run]["test_pred"]

np.savez_compressed(
    f"{RESULTS_DIR}/patch_mean_ablation.npz",
    budgets=np.array(BUDGETS),
    test_preds_budgets=patch_preds_array,
    test_preds_80_20=patch_80_20_preds,
    test_true=labels_test_true,
)

np.save(os.path.join(RESULTS_DIR, "embeddings_patch_mean.npy"), combined_emb_patch)

print(f"Saved: {RESULTS_DIR}/patch_mean_ablation.csv")
print(f"Saved: {RESULTS_DIR}/patch_mean_ablation.npz")
print(f"Saved: {RESULTS_DIR}/embeddings_patch_mean.npy")


# In[ ]:


# --- Patch-mean per-class F1 ---
_labels_range = list(range(len(CLASS_NAMES)))

_patch_perclass_rows = []

for bi, budget in enumerate(BUDGETS):
    _f1_matrix = np.zeros((N_RUNS, len(CLASS_NAMES)))
    for run in range(N_RUNS):
        _f1_matrix[run] = f1_score(
            labels_test_true, patch_preds_array[bi, run],
            average=None, labels=_labels_range, zero_division=0)
    for ci, cname in enumerate(CLASS_NAMES):
        _patch_perclass_rows.append({
            "budget": budget, "class": cname,
            "f1_mean": _f1_matrix[:, ci].mean(),
            "f1_std": _f1_matrix[:, ci].std(),
        })

_f1_matrix_80 = np.zeros((N_RUNS, len(CLASS_NAMES)))
for run in range(N_RUNS):
    _f1_matrix_80[run] = f1_score(
        labels_test_true, patch_80_20_preds[run],
        average=None, labels=_labels_range, zero_division=0)
for ci, cname in enumerate(CLASS_NAMES):
    _patch_perclass_rows.append({
        "budget": "80/20", "class": cname,
        "f1_mean": _f1_matrix_80[:, ci].mean(),
        "f1_std": _f1_matrix_80[:, ci].std(),
    })

df_patch_perclass = pd.DataFrame(_patch_perclass_rows)

print("Patch-mean per-class F1 at 80/20 (n=100)")
print("=" * 60)
_df_80 = df_patch_perclass[df_patch_perclass["budget"] == "80/20"]
for _, r in _df_80.iterrows():
    print(f"  {r['class']:20s}  {r['f1_mean']:.3f} +/- {r['f1_std']:.3f}")
print(f"  {'Macro avg':20s}  {_df_80['f1_mean'].mean():.3f}")

df_patch_perclass.to_csv(f"{RESULTS_DIR}/patch_mean_perclass.csv", index=False)
print(f"\nSaved: {RESULTS_DIR}/patch_mean_perclass.csv")


# In[ ]:


get_ipython().system('jupyter nbconvert --to script 02_experiment.ipynb')


# In[ ]:




