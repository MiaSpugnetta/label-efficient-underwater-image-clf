#!/usr/bin/env python
# coding: utf-8

# # Note: These ablations are fully AI generated 

# # Sensitivty to tolerance and max iter

# In[1]:


# Print relative instead of absolute paths throughout the notebook
import os
import builtins

_original_print = builtins.print
root = os.getcwd()

def relative_print(*args, **kwargs):
    args = tuple(
        str(arg).replace(root, ".") if isinstance(arg, (str, Path))
        else arg
        for arg in args
    )
    _original_print(*args, **kwargs)

builtins.print = relative_print


# In[2]:


from pathlib import Path
import os
import time
import numpy as np
import pandas as pd

from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from dotenv import load_dotenv

load_dotenv()

IMAGE_SIZE = 384  #224 #384 #512

DINO_MODEL_NAME = "dino_v2"  # "dino_v3"

PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))
EXP_PATH = Path(os.getenv(
        "EXPERIMENT_ROOT",
        PROJECT_PATH / f"{IMAGE_SIZE}_label_efficient_classification",
))

# Shared resources: no need to duplicate them for every resolution
DATASET_PATH = Path(os.getenv(
    "DATASET_PATH",
    PROJECT_PATH / "label_efficient_classification" / "data" / "local_aqua20_data",
))

CACHE_DIR = EXP_PATH / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"
OUTPUT_DIR = EXP_PATH / f"{DINO_MODEL_NAME}_results" / "solver_ablation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_RUNS = 10
C_VALUE = 100.0

SOLVER_SETTINGS = [
    {"label": "default",   "max_iter": 1000,  "tol": 1e-4},
    {"label": "moderate",  "max_iter": 2000,  "tol": 1e-6},
    {"label": "strict",    "max_iter": 5000,  "tol": 1e-8},
    {"label": "reference", "max_iter": 20000, "tol": 1e-10},
]


def _l2_normalize(embedding_array, axis=-1, eps=1e-12):
    norms = np.linalg.norm(embedding_array, axis=axis, keepdims=True)
    return embedding_array / np.maximum(norms, eps)


def create_fractional_split(train_labels, n_combined, val_frac, seed_int):
    rng = np.random.default_rng(seed_int)
    classes = np.unique(train_labels)
    val_indices = []
    seed_indices = []

    for cls in classes:
        cls_idx = np.where(train_labels == cls)[0]
        n_cls = len(cls_idx)
        perm = rng.permutation(n_cls)

        if val_frac <= 0:
            n_val = 0
        else:
            n_val = max(1, round(n_cls * val_frac))
            n_val = min(n_val, n_cls - 1)

        val_indices.extend(cls_idx[perm[:n_val]].tolist())
        seed_indices.extend(cls_idx[perm[n_val:]].tolist())

    seed_mask = np.zeros(n_combined, dtype=bool)
    seed_mask[np.array(seed_indices, dtype=int)] = True

    return seed_mask, np.array(val_indices, dtype=int)


def load_labels():
    full_ds = load_from_disk(DATASET_PATH)

    aq_train_ds = full_ds["train"]
    aq_test_ds = full_ds["test"]

    all_train_labels = np.array([example["label"] for example in aq_train_ds])
    all_test_labels = np.array([example["label"] for example in aq_test_ds])

    eligible_classes = sorted(np.unique(all_train_labels).tolist())
    label_remap = {
        original_label: new_label
        for new_label, original_label in enumerate(eligible_classes)
    }

    train_labels = np.array([label_remap[label] for label in all_train_labels])
    test_labels = np.array([label_remap[label] for label in all_test_labels])

    n_train = len(train_labels)
    n_test = len(test_labels)
    n_combined = n_train + n_test

    combined_labels = np.concatenate([train_labels, test_labels])
    test_idx_fixed = np.arange(n_train, n_combined)
    labels_test_true = combined_labels[test_idx_fixed]

    print("Labels loaded")
    print(f"Train: {n_train}")
    print(f"Test:  {n_test}")
    print(f"Classes: {len(eligible_classes)}")

    return train_labels, test_labels, combined_labels, labels_test_true, test_idx_fixed, n_combined


def load_combined_cls_embeddings():
    with np.load(CACHE_DIR / f"{IMAGE_SIZE}_official_train_embeddings.npz") as train_npz:
        cls_train = _l2_normalize(train_npz["cls_tokens"].astype(np.float32))

    with np.load(CACHE_DIR / f"{IMAGE_SIZE}_official_test_embeddings.npz") as test_npz:
        cls_test = _l2_normalize(test_npz["cls_tokens"].astype(np.float32))

    combined_emb_raw = np.vstack([cls_train, cls_test])

    print("\nEmbeddings loaded")
    print(f"Combined embeddings: {combined_emb_raw.shape}")

    return combined_emb_raw


def run_80_20_for_setting(
    setting,
    combined_emb_raw,
    train_labels,
    combined_labels,
    labels_test_true,
    test_idx_fixed,
    n_combined,
):
    start_time = time.perf_counter()

    test_preds = np.zeros((N_RUNS, len(labels_test_true)), dtype=int)
    val_preds_by_run = []
    val_labels_by_run = []
    rows = []
    n_iters = []

    for run in range(N_RUNS):
        seed_int = RANDOM_SEED + run

        seed_mask, val_idx = create_fractional_split(
            train_labels=train_labels,
            n_combined=n_combined,
            val_frac=0.2,
            seed_int=seed_int,
        )

        labels_val_true = combined_labels[val_idx]

        clf = LogisticRegression(
            C=C_VALUE,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=setting["max_iter"],
            tol=setting["tol"],
        )

        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_val = clf.predict(combined_emb_raw[val_idx])
        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])

        rows.append({
            "setting": setting["label"],
            "run": run,
            "max_iter": setting["max_iter"],
            "tol": setting["tol"],
            "n_iter": int(clf.n_iter_[0]),
            "val_f1_macro": float(f1_score(labels_val_true, pred_val, average="macro", zero_division=0)),
            "test_f1_macro": float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0)),
            "test_accuracy": float(accuracy_score(labels_test_true, pred_test)),
        })

        test_preds[run] = pred_test
        val_preds_by_run.append(pred_val)
        val_labels_by_run.append(labels_val_true)
        n_iters.append(int(clf.n_iter_[0]))

    elapsed_seconds = time.perf_counter() - start_time

    return {
        "setting": setting["label"],
        "max_iter": setting["max_iter"],
        "tol": setting["tol"],
        "runtime_seconds": elapsed_seconds,
        "n_iter_mean": float(np.mean(n_iters)),
        "n_iter_max": int(np.max(n_iters)),
        "df": pd.DataFrame(rows),
        "test_preds": test_preds,
        "val_preds_by_run": val_preds_by_run,
        "val_labels_by_run": val_labels_by_run,
    }


train_labels, test_labels, combined_labels, labels_test_true, test_idx_fixed, n_combined = load_labels()
combined_emb_raw = load_combined_cls_embeddings()

all_results = []

print("\nRunning 80/20 solver ablation")
print("=" * 100)

for setting in SOLVER_SETTINGS:
    result = run_80_20_for_setting(
        setting=setting,
        combined_emb_raw=combined_emb_raw,
        train_labels=train_labels,
        combined_labels=combined_labels,
        labels_test_true=labels_test_true,
        test_idx_fixed=test_idx_fixed,
        n_combined=n_combined,
    )

    all_results.append(result)

    df = result["df"]

    print(
        f"{result['setting']:<10} "
        f"max_iter={result['max_iter']:<6} "
        f"tol={result['tol']:<10.0e} "
        f"time={result['runtime_seconds']:.2f}s "
        f"n_iter_mean={result['n_iter_mean']:.1f} "
        f"n_iter_max={result['n_iter_max']} "
        f"val_F1={df['val_f1_macro'].mean():.6f}±{df['val_f1_macro'].std():.6f} "
        f"test_F1={df['test_f1_macro'].mean():.6f}±{df['test_f1_macro'].std():.6f} "
        f"acc={df['test_accuracy'].mean():.6f}±{df['test_accuracy'].std():.6f}"
    )

reference_result = all_results[-1]
reference_preds = reference_result["test_preds"]

summary_rows = []

for result in all_results:
    df = result["df"]
    changed_test_predictions = int(np.count_nonzero(result["test_preds"] != reference_preds))

    summary_rows.append({
        "setting": result["setting"],
        "max_iter": result["max_iter"],
        "tol": result["tol"],
        "runtime_seconds": result["runtime_seconds"],
        "n_iter_mean": result["n_iter_mean"],
        "n_iter_max": result["n_iter_max"],
        "val_f1_mean": df["val_f1_macro"].mean(),
        "val_f1_std": df["val_f1_macro"].std(),
        "test_f1_mean": df["test_f1_macro"].mean(),
        "test_f1_std": df["test_f1_macro"].std(),
        "test_acc_mean": df["test_accuracy"].mean(),
        "test_acc_std": df["test_accuracy"].std(),
        "changed_test_predictions_vs_reference": changed_test_predictions,
    })

summary_df = pd.DataFrame(summary_rows)

all_run_rows = pd.concat([result["df"] for result in all_results], ignore_index=True)

summary_path = OUTPUT_DIR / "solver_ablation_80_20_summary.csv"
runs_path = OUTPUT_DIR / "solver_ablation_80_20_runs.csv"
preds_path = OUTPUT_DIR / "solver_ablation_80_20_predictions.npz"

summary_df.to_csv(summary_path, index=False)
all_run_rows.to_csv(runs_path, index=False)

np.savez(
    preds_path,
    **{result["setting"]: result["test_preds"] for result in all_results},
)

print("\nSaved:")
print(summary_path)
print(runs_path)
print(preds_path)

print("\nSummary")
print("=" * 100)
print(summary_df)


# # Dimensionality Reduction Tests

# In[3]:


from sklearn.decomposition import PCA
from tqdm import tqdm
PCA_COMPONENT_SETTINGS = [
    {"label": "no_pca", "n_components": None},
    {"label": "pca_256", "n_components": 256},
    {"label": "pca_512", "n_components": 512},
    {"label": "pca_95pct", "n_components": 0.95},
]
import time

pca_results = []

for pca_setting in PCA_COMPONENT_SETTINGS:

    start_time = time.perf_counter()

    rows = []

    for run in range(N_RUNS):
        seed_int = RANDOM_SEED + run

        seed_mask, val_idx = create_fractional_split(
            train_labels=train_labels,
            n_combined=n_combined,
            val_frac=0.2,
            seed_int=seed_int,
        )

        labels_val_true = combined_labels[val_idx]

        if pca_setting["n_components"] is not None:
            pca_model = PCA(
                n_components=pca_setting["n_components"],
                random_state=seed_int,
                svd_solver="full",
            )
            train_emb = pca_model.fit_transform(combined_emb_raw[seed_mask])
            val_emb = pca_model.transform(combined_emb_raw[val_idx])
            test_emb = pca_model.transform(combined_emb_raw[test_idx_fixed])
        else:
            pca_model = None
            train_emb = combined_emb_raw[seed_mask]
            val_emb = combined_emb_raw[val_idx]
            test_emb = combined_emb_raw[test_idx_fixed]

        clf = LogisticRegression(
            C=C_VALUE,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=5000,
            tol=1e-8,
        )
        clf.fit(train_emb, combined_labels[seed_mask])

        pred_val = clf.predict(val_emb)
        pred_test = clf.predict(test_emb)

        if pca_model is None:
            effective_components = combined_emb_raw.shape[1]
            explained_variance = np.nan
            n_iter = int(clf.n_iter_[0])
        else:
            effective_components = int(pca_model.n_components_)
            explained_variance = float(np.sum(pca_model.explained_variance_ratio_))
            n_iter = int(clf.n_iter_[0])

        rows.append({
            "setting": pca_setting["label"],
            "run": run,
            "n_components_requested": pca_setting["n_components"],
            "n_components_effective": effective_components,
            "explained_variance": explained_variance,
            "n_iter": n_iter,
            "val_f1_macro": float(f1_score(labels_val_true, pred_val, average="macro", zero_division=0)),
            "test_f1_macro": float(f1_score(labels_test_true, pred_test, average="macro", zero_division=0)),
            "test_accuracy": float(accuracy_score(labels_test_true, pred_test)),
        })

    elapsed_seconds = time.perf_counter() - start_time
    result_df = pd.DataFrame(rows)

    result= {"setting": pca_setting["label"],
        "runtime_seconds": elapsed_seconds,
        "df": result_df,
    }
    pca_results.append(result)

    result_df = result["df"]


pca_run_rows = pd.concat([result["df"] for result in pca_results], ignore_index=True)

pca_summary_rows = []

for result in pca_results:
    result_df = result["df"]

    pca_summary_rows.append({
        "setting": result["setting"],
        "runtime_seconds": result["runtime_seconds"],
        "n_components_effective_mean": result_df["n_components_effective"].mean(),
        "explained_variance_mean": result_df["explained_variance"].mean(),
        "n_iter_mean": result_df["n_iter"].mean(),
        "n_iter_max": result_df["n_iter"].max(),
        "val_f1_mean": result_df["val_f1_macro"].mean(),
        "val_f1_std": result_df["val_f1_macro"].std(),
        "test_f1_mean": result_df["test_f1_macro"].mean(),
        "test_f1_std": result_df["test_f1_macro"].std(),
        "test_acc_mean": result_df["test_accuracy"].mean(),
        "test_acc_std": result_df["test_accuracy"].std(),
    })

pca_summary_df = pd.DataFrame(pca_summary_rows)

pca_summary_path = OUTPUT_DIR / "pca_ablation_80_20_summary.csv"
pca_runs_path = OUTPUT_DIR / "pca_ablation_80_20_runs.csv"

pca_summary_df.to_csv(pca_summary_path, index=False)
pca_run_rows.to_csv(pca_runs_path, index=False)

print("\nSaved:")
print(pca_summary_path)
print(pca_runs_path)

print("\nPCA summary")
print("=" * 100)
print(pca_summary_df)


# # Classifiers

# In[4]:


# --- Classifier comparison ablation ---

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

N_RUNS_CLS = 10
N_RUNS_HYPER_CLS = 10
RANDOM_SEED_HYPER_CLS = 42072
_n_classes = len(np.unique(train_labels))

classifier_grids = {
    "dummy_prior": {
        "cls": DummyClassifier,
        "fixed": {"strategy": "prior"},
        "grid": [{}],
    },
    "gaussian_nb": {
        "cls": GaussianNB,
        "fixed": {},
        "grid": [{"var_smoothing": v} for v in [1e-12, 1e-9, 1e-6, 1e-3]],
    },
    "knn": {
        "cls": KNeighborsClassifier,
        "fixed": {"weights": "distance"},
        "grid": [{"n_neighbors": k} for k in [3, 5, 11, 21]],
    },

    "lda": {
        "cls": LinearDiscriminantAnalysis,
        "fixed": {"priors": np.ones(_n_classes) / _n_classes},
        "grid": [
            {"solver": "svd"},
            {"solver": "lsqr", "shrinkage": "auto"},
        ],
    },
}


# Phase 1: Hyperparam search (val F1, 80/20)

best_configs = {}

for clf_name, spec in classifier_grids.items():
    best_f1, best_params = -1, {}

    for params in spec["grid"]:
        val_f1s = []

        for run in range(N_RUNS_HYPER_CLS):
            seed_int = RANDOM_SEED_HYPER_CLS + run

            seed_mask, val_idx = create_fractional_split(
                train_labels, n_combined, 0.2, seed_int)
            labels_val_true = combined_labels[val_idx]

            all_params = {**spec["fixed"], **params}

            clf = spec["cls"](**all_params)
            clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

            pred_val = clf.predict(combined_emb_raw[val_idx])
            val_f1s.append(f1_score(
                labels_val_true, pred_val, average="macro", zero_division=0))

        mean_f1 = np.mean(val_f1s)
        if mean_f1 > best_f1:
            best_f1 = mean_f1
            best_params = params

    best_configs[clf_name] = best_params
    print(f"{clf_name:15s}  best={best_params}  val_f1={best_f1:.4f}")


# Phase 2: Final eval (N=10, 80/20, RANDOM_SEED)

eval_classifiers = {
    "dummy_prior":   (DummyClassifier, {**classifier_grids["dummy_prior"]["fixed"], **best_configs["dummy_prior"]}),
    "gaussian_nb":   (GaussianNB, {**classifier_grids["gaussian_nb"]["fixed"], **best_configs["gaussian_nb"]}),
    "knn":           (KNeighborsClassifier, {**classifier_grids["knn"]["fixed"], **best_configs["knn"]}),
    "lda":           (LinearDiscriminantAnalysis, {**classifier_grids["lda"]["fixed"], **best_configs["lda"]}),
    "logreg":        (LogisticRegression, {"C": C_VALUE, "class_weight": "balanced", "max_iter": 5000, "tol": 1e-8, "solver": "lbfgs"}),
}

eval_rows = []

for clf_name, (clf_class, params) in eval_classifiers.items():
    for run in tqdm(range(N_RUNS_CLS), desc=clf_name):
        seed_int = RANDOM_SEED + run

        seed_mask, val_idx = create_fractional_split(
            train_labels, n_combined, 0.2, seed_int)

        run_params = dict(params)
        if clf_name == "random_forest":
            run_params["random_state"] = seed_int

        clf = clf_class(**run_params)
        clf.fit(combined_emb_raw[seed_mask], combined_labels[seed_mask])

        pred_test = clf.predict(combined_emb_raw[test_idx_fixed])

        eval_rows.append({
            "classifier": clf_name,
            "run": run,
            "test_f1_macro": float(f1_score(
                labels_test_true, pred_test, average="macro", zero_division=0)),
            "test_accuracy": float(accuracy_score(labels_test_true, pred_test)),
        })

df_clf = pd.DataFrame(eval_rows)

print("\n" + "=" * 80)
print(df_clf.groupby("classifier")[["test_f1_macro", "test_accuracy"]].agg(["mean", "std"]))

df_clf.to_csv(OUTPUT_DIR / "classifier_comparison.csv", index=False)
print(f"\nSaved: {OUTPUT_DIR / 'classifier_comparison.csv'}")


# # Input resolution choices

# In[6]:


# ============================================================
# Training-only input-resolution selection: 224 vs 512
# ============================================================
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_from_disk
from scipy.stats import t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from tqdm.auto import tqdm


# -----------------------------
# Experiment settings
# -----------------------------
# DINO_MODEL_NAME = "dino_v3"  # "dino_v2"
DINO_MODEL_NAME = "dino_v2"

RESOLUTIONS = ["224", "384", "512"]
C_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]

N_TUNE_RUNS = 10
N_COMPARE_RUNS = 100

TUNE_SEED = 42072
COMPARE_SEED = 52072
VAL_FRAC = 0.20

LR_MAX_ITER = 5000
LR_TOL = 1e-8


# -----------------------------
# Paths
# -----------------------------
PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))

ROOTS = {
    res: PROJECT_PATH / f"{res}_label_efficient_classification"
    for res in RESOLUTIONS
}

DATASET_PATH = Path(os.getenv(
    "DATASET_PATH",
    PROJECT_PATH / "label_efficient_classification" / "data" / "local_aqua20_data",
))

OUTPUT_DIR = PROJECT_PATH / "resolution_validation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_DIRS = {}

for resolution in RESOLUTIONS:
    cache_dir = ROOTS[resolution] / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"

    if not (cache_dir / f"{resolution}_official_train_embeddings.npz").exists():
        raise FileNotFoundError(
            f"Could not find official_train_embeddings.npz for {resolution} "
            f"under {ROOTS[resolution]}"
        )

    CACHE_DIRS[resolution] = cache_dir

if not DATASET_PATH.exists():
    raise FileNotFoundError(f"Could not find the AQUA20 dataset at {DATASET_PATH}")

print(f"Dataset: {DATASET_PATH}")

for resolution in RESOLUTIONS:
    print(f"{resolution} cache: {CACHE_DIRS[resolution]}")


# -----------------------------
# Data loading
# -----------------------------
full_ds = load_from_disk(DATASET_PATH)
train_ds = full_ds["train"]

original_train_labels = np.array([
    example["label"]
    for example in train_ds
])

eligible_classes = sorted(np.unique(original_train_labels).tolist())

label_remap = {
    original: new
    for new, original in enumerate(eligible_classes)
}

train_labels_resolution = np.array(
    [label_remap[label] for label in original_train_labels],
    dtype=int,
)

train_embeddings = {}

for resolution in RESOLUTIONS:
    embedding_path = (
        CACHE_DIRS[resolution]
        / f"{resolution}_official_train_embeddings.npz"
    )

    with np.load(embedding_path) as data:
        if "cls_tokens" not in data.files:
            raise KeyError(
                f"{embedding_path} does not contain 'cls_tokens'. "
                f"Available arrays: {data.files}"
            )

        embeddings = data["cls_tokens"].astype(np.float32)

    norms = np.linalg.norm(
        embeddings,
        axis=-1,
        keepdims=True,
    )

    train_embeddings[resolution] = (
        embeddings / np.maximum(norms, 1e-12)
    )

    assert len(train_embeddings[resolution]) == len(train_labels_resolution), (
        f"{resolution}: embedding count "
        f"{len(train_embeddings[resolution])} does not match label count "
        f"{len(train_labels_resolution)}"
    )

    print(
        f"{resolution}: loaded training embeddings "
        f"{train_embeddings[resolution].shape}"
    )

assert train_embeddings["224"].shape == train_embeddings["512"].shape, (
    "The 224 and 512 embedding arrays have different shapes."
)


# -----------------------------
# Paired stratified split
# -----------------------------
def create_fractional_split(labels, val_frac, seed_int):
    rng = np.random.default_rng(seed_int)

    fit_indices = []
    val_indices = []

    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        permutation = rng.permutation(len(cls_indices))

        n_val = max(
            1,
            round(len(cls_indices) * val_frac),
        )
        n_val = min(
            n_val,
            len(cls_indices) - 1,
        )

        val_indices.extend(
            cls_indices[permutation[:n_val]]
        )
        fit_indices.extend(
            cls_indices[permutation[n_val:]]
        )

    return (
        np.array(fit_indices, dtype=int),
        np.array(val_indices, dtype=int),
    )


# -----------------------------
# Phase 1: tune C separately for each resolution
# -----------------------------
tuning_rows = []

for run in tqdm(
    range(N_TUNE_RUNS),
    desc="Resolution hyperparameter tuning",
):
    fit_idx, val_idx = create_fractional_split(
        train_labels_resolution,
        VAL_FRAC,
        TUNE_SEED + run,
    )

    for resolution in RESOLUTIONS:
        for c_value in C_GRID:
            clf = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=LR_MAX_ITER,
                tol=LR_TOL,
            )

            clf.fit(
                train_embeddings[resolution][fit_idx],
                train_labels_resolution[fit_idx],
            )

            pred_val = clf.predict(
                train_embeddings[resolution][val_idx]
            )

            val_f1 = float(
                f1_score(
                    train_labels_resolution[val_idx],
                    pred_val,
                    average="macro",
                    zero_division=0,
                )
            )

            tuning_rows.append({
                "phase": "C_tuning",
                "resolution": resolution,
                "run": run,
                "seed": TUNE_SEED + run,
                "C": c_value,
                "val_f1_macro": val_f1,
                "n_iter": int(clf.n_iter_[0]),
            })

tuning_df = pd.DataFrame(tuning_rows)

tuning_summary = (
    tuning_df
    .groupby(
        ["resolution", "C"],
        as_index=False,
    )
    .agg(
        val_f1_mean=("val_f1_macro", "mean"),
        val_f1_std=("val_f1_macro", "std"),
        n_iter_mean=("n_iter", "mean"),
    )
    .sort_values(
        ["resolution", "val_f1_mean"],
        ascending=[True, False],
    )
)

best_c = (
    tuning_summary
    .drop_duplicates("resolution")
    .set_index("resolution")["C"]
    .to_dict()
)

print("\nC tuning summary")
print("=" * 80)
print(tuning_summary.to_string(index=False))

print("\nSelected C values")
print(best_c)


# -----------------------------
# Phase 2: paired comparison on fresh splits
# -----------------------------
comparison_rows = []

for run in tqdm(
    range(N_COMPARE_RUNS),
    desc="Paired resolution comparison",
):
    fit_idx, val_idx = create_fractional_split(
        train_labels_resolution,
        VAL_FRAC,
        COMPARE_SEED + run,
    )

    for resolution in RESOLUTIONS:
        clf = LogisticRegression(
            C=best_c[resolution],
            class_weight="balanced",
            solver="lbfgs",
            max_iter=LR_MAX_ITER,
            tol=LR_TOL,
        )

        clf.fit(
            train_embeddings[resolution][fit_idx],
            train_labels_resolution[fit_idx],
        )

        pred_val = clf.predict(
            train_embeddings[resolution][val_idx]
        )

        val_f1 = float(
            f1_score(
                train_labels_resolution[val_idx],
                pred_val,
                average="macro",
                zero_division=0,
            )
        )

        comparison_rows.append({
            "phase": "resolution_comparison",
            "resolution": resolution,
            "run": run,
            "seed": COMPARE_SEED + run,
            "C": best_c[resolution],
            "val_f1_macro": val_f1,
            "n_iter": int(clf.n_iter_[0]),
        })

comparison_df = pd.DataFrame(comparison_rows)

paired_df = (
    comparison_df
    .pivot(
        index=["run", "seed"],
        columns="resolution",
        values="val_f1_macro",
    )
    .reset_index()
)

paired_df["difference_512_minus_224"] = (
    paired_df["512"] - paired_df["224"]
)

differences = (
    paired_df["difference_512_minus_224"]
    .to_numpy()
)

difference_mean = float(np.mean(differences))
difference_std = float(np.std(differences, ddof=1))
difference_se = difference_std / np.sqrt(N_COMPARE_RUNS)

t_critical = float(
    t.ppf(
        0.975,
        df=N_COMPARE_RUNS - 1,
    )
)

difference_ci_low = (
    difference_mean
    - t_critical * difference_se
)

difference_ci_high = (
    difference_mean
    + t_critical * difference_se
)

comparison_summary = (
    comparison_df
    .groupby(
        "resolution",
        as_index=False,
    )
    .agg(
        selected_C=("C", "first"),
        val_f1_mean=("val_f1_macro", "mean"),
        val_f1_std=("val_f1_macro", "std"),
        n_iter_mean=("n_iter", "mean"),
    )
)

difference_summary = pd.DataFrame([{
    "n_paired_runs": N_COMPARE_RUNS,
    "mean_difference_512_minus_224": difference_mean,
    "std_difference": difference_std,
    "ci95_low": difference_ci_low,
    "ci95_high": difference_ci_high,
    "runs_512_better": int(np.sum(differences > 0)),
    "runs_equal": int(np.sum(differences == 0)),
    "runs_224_better": int(np.sum(differences < 0)),
}])


# -----------------------------
# Display and save
# -----------------------------
print("\nFresh-split resolution comparison")
print("=" * 80)
print(comparison_summary.to_string(index=False))

print("\nPaired difference: 512 minus 224")
print("=" * 80)
print(difference_summary.to_string(index=False))

print("\nPer-run paired results")
print("=" * 80)
print(paired_df.to_string(index=False))

tuning_df.to_csv(
    OUTPUT_DIR / "resolution_C_tuning_runs.csv",
    index=False,
)

tuning_summary.to_csv(
    OUTPUT_DIR / "resolution_C_tuning_summary.csv",
    index=False,
)

comparison_df.to_csv(
    OUTPUT_DIR / "resolution_comparison_runs.csv",
    index=False,
)

paired_df.to_csv(
    OUTPUT_DIR / "resolution_comparison_paired.csv",
    index=False,
)

comparison_summary.to_csv(
    OUTPUT_DIR / "resolution_comparison_summary.csv",
    index=False,
)

difference_summary.to_csv(
    OUTPUT_DIR / "resolution_comparison_difference.csv",
    index=False,
)

print("\nSaved results to:")
print(OUTPUT_DIR)


# In[5]:


get_ipython().system('jupyter nbconvert --to script Ablations.ipynb')


# In[ ]:




