#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import numpy as np
from pathlib import Path
from datasets import load_dataset, load_from_disk, DatasetDict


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
from dotenv import load_dotenv

# Load .env from the current working directory
load_dotenv()

DINO_MODEL_NAME = "dino_v2"  #"dino_v3" 

IMAGE_SIZE=384  #512 #384 #224 
BATCH_SIZE=4

PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))

EXPERIMENT_ROOT = Path(os.getenv(
    "EXPERIMENT_ROOT",
    PROJECT_PATH / f"{IMAGE_SIZE}_label_efficient_classification",
))

# Shared resources: no need to duplicate them for every resolution
DATASET_PATH = Path(os.getenv(
    "DATASET_PATH",
    PROJECT_PATH / "label_efficient_classification" / "data" / "local_aqua20_data",
))

# Resolution-specific outputs
CACHE_DIR = EXPERIMENT_ROOT / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"
RESULTS_DIR = EXPERIMENT_ROOT / f"{DINO_MODEL_NAME}_results"

# CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


print(f"Dataset: {DATASET_PATH}")
print(f"Cache:   {CACHE_DIR}")


# In[4]:


if os.path.exists(DATASET_PATH):
    print(f"Loading AQUA20 from local: {DATASET_PATH}")
    full_ds = load_from_disk(DATASET_PATH)
    aq_train_ds = full_ds["train"]
    aq_test_ds  = full_ds["test"]
else:
    print("Loading AQUA20 from HuggingFace...")
    aq_train_ds = load_dataset("taufiktrf/AQUA20", split="train")
    aq_test_ds  = load_dataset("taufiktrf/AQUA20", split="test")
    print(f"Saving to {DATASET_PATH}...")
    DatasetDict({"train": aq_train_ds, "test": aq_test_ds}).save_to_disk(DATASET_PATH)

train_labels = np.array([ex["label"] for ex in aq_train_ds])
test_labels  = np.array([ex["label"] for ex in aq_test_ds])

CLASS_NAMES = (
    aq_train_ds.features["label"].names
    if hasattr(aq_train_ds.features["label"], "names")
    else [str(i) for i in range(20)]
)
# Rename classes to be in line with global naming conventions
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

n_train = len(train_labels)
n_test  = len(test_labels)

print(f"Train: {n_train} images")
print(f"Test:  {n_test} images")
print(f"Classes: {CLASS_NAMES}")


# In[5]:


import hashlib
from collections import defaultdict
from datasets import Image as _HFImage

try:
    import imagehash
    _HAVE_IMAGEHASH = True
except ImportError:
    _HAVE_IMAGEHASH = False
    print("[audit] imagehash not installed -> perceptual pass DISABLED "
          "(exact byte+pixel only). Install: pip install imagehash")

PHASH_MAX_HAMMING = 4   # near-duplicate threshold in bits (0 disables fuzzy pass)


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n)); self.r = [0] * n
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb: return
        if self.r[ra] < self.r[rb]: ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]: self.r[ra] += 1


class _BKTree:
    def __init__(self): self.tree = None
    def add(self, item):
        if self.tree is None:
            self.tree = [item, {}]; return
        node = self.tree
        while True:
            parent, children = node
            d = item[1] - parent[1]
            if d in children: node = children[d]
            else: children[d] = [item, {}]; break
    def query(self, item, t):
        if self.tree is None: return []
        out, stack = [], [self.tree]
        while stack:
            parent, children = stack.pop()
            d = item[1] - parent[1]
            if d <= t: out.append(parent[0])
            for k, child in children.items():
                if d - t <= k <= d + t: stack.append(child)
        return out


def _pixel_sha(img):
    arr = np.asarray(img.convert("RGB"))
    h = hashlib.sha256(); h.update(repr(arr.shape).encode()); h.update(arr.tobytes())
    return h.hexdigest()


# ---- 1. inventory the official split (train then test) -------------------
records = []                          # dict(idx, split, i, cls)
byte_buckets, pix_buckets = defaultdict(list), defaultdict(list)
phashes, dhashes = [], []

for split_name, ds in [("train", aq_train_ds), ("test", aq_test_ds)]:
    try:                              # raw stored bytes without decoding
        raw = [row["image"].get("bytes")
               for row in ds.cast_column("image", _HFImage(decode=False))]
    except Exception:
        raw = [None] * len(ds)
    for i, row in enumerate(ds):
        img = row["image"].convert("RGB")
        idx = len(records)
        records.append(dict(idx=idx, split=split_name, i=i, cls=int(row["label"])))
        if raw[i] is not None:
            byte_buckets[hashlib.sha256(raw[i]).hexdigest()].append(idx)
        pix_buckets[_pixel_sha(img)].append(idx)
        if _HAVE_IMAGEHASH and PHASH_MAX_HAMMING > 0:
            phashes.append(imagehash.phash(img)); dhashes.append(imagehash.dhash(img))
        if (idx + 1) % 1000 == 0:
            print(f"  {idx + 1} images hashed")

n = len(records)

# ---- 2. exact-only components (byte + pixel) -----------------------------
uf_exact = _UnionFind(n)
for buckets in (byte_buckets, pix_buckets):
    for idxs in buckets.values():
        for j in idxs[1:]:
            uf_exact.union(idxs[0], j)
n_exact_components = len({uf_exact.find(k) for k in range(n)})

def _straddle_stats(uf):
    comps = defaultdict(list)
    for r in records:
        comps[uf.find(r["idx"])].append(r)
    strad_groups, strad_test_imgs, crossclass_groups, intra_dupe_groups = 0, 0, 0, 0
    dupe_groups, crossclass_strad = 0, 0
    examples = []
    for members in comps.values():
        splits = {m["split"] for m in members}
        labels = {m["cls"] for m in members}
        if len(members) > 1:
            dupe_groups += 1
            if len(splits) == 1:
                intra_dupe_groups += 1
        if len(splits) > 1:
            strad_groups += 1
            strad_test_imgs += sum(1 for m in members if m["split"] == "test")
            if len(labels) > 1:
                crossclass_strad += 1
            examples.append(members)          # ALL groups, no cap
        if len(labels) > 1:
            crossclass_groups += 1
    return (strad_groups, strad_test_imgs, crossclass_groups,
            intra_dupe_groups, dupe_groups, crossclass_strad, examples)

(exact_strad, exact_strad_test, exact_cross,
 exact_intra, exact_dupe, exact_cross_strad, _) = _straddle_stats(uf_exact)

# ---- 3. add perceptual near-duplicate links ------------------------------
uf = _UnionFind(n)
for buckets in (byte_buckets, pix_buckets):
    for idxs in buckets.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
if _HAVE_IMAGEHASH and PHASH_MAX_HAMMING > 0:
    bk = _BKTree()
    for k in range(n):
        bk.add((k, phashes[k]))
    for k in range(n):
        for j in bk.query((k, phashes[k]), PHASH_MAX_HAMMING):
            if j != k and (dhashes[k] - dhashes[j]) <= PHASH_MAX_HAMMING:
                uf.union(k, j)
n_full_components = len({uf.find(k) for k in range(n)})
n_perceptual_merges = n_exact_components - n_full_components

(full_strad, full_strad_test, full_cross,
 full_intra, full_dupe, full_cross_strad, strad_examples) = _straddle_stats(uf)

# ---- 4. report -----------------------------------------------------------
print("\n[audit] AQUA20 official split  (n = {} images)".format(n))
print("=" * 60)
print("  EXACT (byte + pixel):")
print(f"    train/test-straddling groups : {exact_strad}")
print(f"    straddling test images       : {exact_strad_test}")
print(f"    cross-class groups           : {exact_cross}")
print(f"    cross-class straddling groups: {exact_cross_strad}")
print(f"    intra-split duplicate groups : {exact_intra}")
print(f"    multi-member groups (total)  : {exact_dupe}")
print("  + PERCEPTUAL (pHash & dHash <= {} bits):".format(PHASH_MAX_HAMMING))
print(f"    component merges from pass   : {n_perceptual_merges}")
print(f"    train/test-straddling groups : {full_strad}")
print(f"    straddling test images       : {full_strad_test}")
print(f"    cross-class groups           : {full_cross}")
print(f"    cross-class straddling groups: {full_cross_strad}")
print(f"    intra-split duplicate groups : {full_intra}")
print(f"    multi-member groups (total)  : {full_dupe}")

AQUA20_AUDIT = dict(
    n=n, exact_straddling=exact_strad, exact_straddling_test=exact_strad_test,
    perceptual_component_merges=n_perceptual_merges,
    straddling_groups=full_strad, straddling_test_images=full_strad_test,
    cross_class_groups=full_cross, cross_class_straddling=full_cross_strad,
    intra_split_dupe_groups=full_intra, multi_member_groups=full_dupe,
    phash_threshold=PHASH_MAX_HAMMING,
)

# ---- 5. dump ALL straddling groups for MANUAL verification ---------------
# Perceptual matches at threshold 4 can flag look-alikes that are not literally
# the same photo; eyeball the PERC-tagged ones before reporting N as leakage.
# EXACT = some byte/pixel-identical pair in the group spans train and test.
if strad_examples:
    print(f"\n[audit] all {len(strad_examples)} straddling groups:")
    for g in strad_examples:
        er = defaultdict(set)
        for m in g:
            er[uf_exact.find(m["idx"])].add(m["split"])
        tag = "EXACT" if any(len(s) > 1 for s in er.values()) else "PERC "
        flag = "  <-- LABEL CONFLICT" if len({m["cls"] for m in g}) > 1 else ""
        desc = ", ".join(f"{m['split']}#{m['i']}({CLASS_NAMES[m['cls']]})" for m in g)
        print(f"    [{tag}] {desc}{flag}")
else:
    print("\n[audit] no straddling groups found at this threshold.")

# test-split indices in straddling groups, for optional clean-test re-evaluation
STRADDLING_TEST_IDX = np.array(sorted(
    m["i"] for g in strad_examples for m in g if m["split"] == "test"))

# test-split indices whose group carries more than one label: errors the
# classifier cannot avoid, so removing them raises F1
CONFLICT_TEST_IDX = np.array(sorted(
    m["i"] for g in strad_examples if len({m["cls"] for m in g}) > 1
    for m in g if m["split"] == "test"))


# In[ ]:


import matplotlib.pyplot as plt

RESULTS_DIR = EXPERIMENT_ROOT / f"{DINO_MODEL_NAME}_results" / "100_runs_cls_only" 

FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

_ds = {"train": aq_train_ds, "test": aq_test_ds}
for g in strad_examples:
    if len({m["cls"] for m in g}) < 2:   # conflicts only; delete to see all 93
        continue
    fig, axes = plt.subplots(1, len(g), figsize=(3 * len(g), 3.4))
    for ax, m in zip(np.atleast_1d(axes), g):
        ax.imshow(_ds[m["split"]][m["i"]]["image"].convert("RGB"))
        ax.set_title(f"{m['split']}#{m['i']} {CLASS_NAMES[m['cls']]}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    plt.show()
    fig.savefig(f"{FIGURES_DIR}/label_conflicts.pdf", dpi=300, bbox_inches="tight")

print(f"Saved: {FIGURES_DIR}/label_conflicts.pdf")


# In[ ]:


_ds = {"train": aq_train_ds, "test": aq_test_ds}
pairs = [g for g in strad_examples if len({m["cls"] for m in g}) > 1]

fig, axes = plt.subplots(len(pairs), 2, figsize=(6.4, 3.3 * len(pairs)))
for row, g in enumerate(pairs):
    ordered = sorted(g, key=lambda m: m["split"] != "train")
    for col, m in enumerate(ordered[:2]):
        ax = axes[row, col]
        ax.imshow(_ds[m["split"]][m["i"]]["image"].convert("RGB"))
        ax.set_title(f"{m['split']}: {CLASS_NAMES[m['cls']]}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(FIGURES_DIR / "label_conflicts.pdf", dpi=200, bbox_inches="tight")
print(f"Saved: {FIGURES_DIR}/label_conflicts.pdf")


# In[ ]:


# ---- 6. visual verification of EVERY straddling group --------------------
# Run after the audit cell. Displays all members of each cross-split group
# side by side, so every flagged image is inspected together with its
# counterpart(s). Note the index of any group that is NOT the same photograph.

VERIFY_DIR = CACHE_DIR / ".." / "figures" / "straddle_verify"
VERIFY_DIR.mkdir(parents=True, exist_ok=True)
_ds = {"train": aq_train_ds, "test": aq_test_ds}
NCOL = 5

for gi, g in enumerate(strad_examples):
    er = defaultdict(set)
    for m in g:
        er[uf_exact.find(m["idx"])].add(m["split"])
    tag = "EXACT" if any(len(s) > 1 for s in er.values()) else "PERC"
    conflict = "  <-- LABEL CONFLICT" if len({m["cls"] for m in g}) > 1 else ""

    ncol = min(len(g), NCOL)
    nrow = -(-len(g) // NCOL)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.4 * nrow),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, m in zip(axes.ravel(), g):
        ax.imshow(_ds[m["split"]][m["i"]]["image"].convert("RGB"))
        ax.set_title(f"{m['split']}#{m['i']} {CLASS_NAMES[m['cls']]}", fontsize=9)
    fig.suptitle(f"group {gi:02d}/{len(strad_examples) - 1}  [{tag}]"
                 f"  n={len(g)}{conflict}", fontsize=11)
    fig.savefig(VERIFY_DIR / f"group_{gi:02d}_{tag}.png", dpi=100,
                bbox_inches="tight")
    plt.show()

print(f"\n[verify] {len(strad_examples)} groups shown and saved to {VERIFY_DIR}")

# Record the indices of any group whose members are NOT the same photograph,
# then rerun this line to get the number to report in the paper.
NOT_SAME_PHOTO = []          # e.g. [7, 41]
print(f"[verify] confirmed same photograph: "
      f"{len(strad_examples) - len(NOT_SAME_PHOTO)}/{len(strad_examples)} groups")


# In[ ]:


# # Leakage re-evaluation: test set with duplicated images removed
#
# Same fitted classifier, same training data. Only the set of test images
# that are scored changes: the 94 test images that have a duplicate or
# near-duplicate in the training set are excluded. This isolates how much
# of the reported score comes from test images the classifier had already
# seen in near-identical form during training.

from pathlib import Path
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from datasets import load_from_disk
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score, accuracy_score

assert RESULTS_DIR.is_dir(), f"Results directory not found: {RESULTS_DIR}"

C_VALUE = 100.0
MAX_ITER = 5000
TOL = 1e-8
R_RUNS = 100
SEED = 0

print(f"Results: {RESULTS_DIR}")
print(f"Cache:   {CACHE_DIR}")
print(f"Dataset: {DATASET_PATH}")


# In[ ]:


all_train_labels = np.array([ex["label"] for ex in aq_train_ds])
all_test_labels = np.array([ex["label"] for ex in full_ds["test"]])

eligible_classes = sorted(np.unique(all_train_labels).tolist())
label_remap = {orig: new for new, orig in enumerate(eligible_classes)}
train_labels = np.array([label_remap[l] for l in all_train_labels])
test_labels = np.array([label_remap[l] for l in all_test_labels])

n_train = len(train_labels)
n_test = len(test_labels)
n_classes = len(eligible_classes)
n_combined = n_train + n_test

class_names_sorted = [CLASS_NAMES[eligible_classes[i]] for i in range(n_classes)]

print(f"Train: {n_train}  Test: {n_test}  Classes: {n_classes}")


# In[ ]:


# -----------------------------
# Load CLS embeddings
# -----------------------------
def _l2_normalize(x, axis=-1, eps=1e-12):
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


train_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_train_embeddings.npz"))
emb_train = _l2_normalize(train_npz["cls_tokens"].astype(np.float32))
del train_npz

test_npz = np.load(os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_test_embeddings.npz"))
emb_test = _l2_normalize(test_npz["cls_tokens"].astype(np.float32))
del test_npz

assert emb_train.shape[0] == n_train and emb_test.shape[0] == n_test
print(f"CLS embedding dim: {emb_train.shape[1]}")


# In[ ]:


# -----------------------------
# Test images with a duplicate in the training set (from the audit cell above)
# -----------------------------
DUP_TEST_IDX = STRADDLING_TEST_IDX


clean_mask = np.ones(n_test, dtype=bool)
clean_mask[DUP_TEST_IDX] = False
n_clean = int(clean_mask.sum())

print(f"Removed {len(DUP_TEST_IDX)} of {n_test} test images "
      f"({100 * len(DUP_TEST_IDX) / n_test:.1f}%) -> clean test set: {n_clean}")
print(f"  of which label-conflicting: {len(CONFLICT_TEST_IDX)}")


# In[ ]:


# -----------------------------
# Predictions: reuse the archived ones if present, else refit
# -----------------------------
def _find_preds(path, n_test, n_classes):
    """Locate an integer prediction array of shape (R, n_test) or (n_test,)."""
    if not path.exists():
        return None
    with np.load(path) as z:
        for key in z.files:
            a = z[key]
            if not np.issubdtype(a.dtype, np.integer):
                continue
            if a.shape == (n_test,) or (a.ndim == 2 and a.shape[1] == n_test):
                if a.max() < n_classes:
                    print(f"  reusing '{key}' {a.shape} from {path.name}")
                    return np.atleast_2d(a)
    print(f"  no prediction array found in {path.name}")
    return None


def _fit_predict(X_fit, y_fit):
    clf = LogisticRegression(
        C=C_VALUE, class_weight="balanced", solver="lbfgs",
        max_iter=MAX_ITER, tol=TOL,
    ).fit(X_fit, y_fit)
    return clf.predict(emb_test)


preds_8020 = _find_preds(RESULTS_DIR / "split_80_20.npz", n_test, n_classes)
if preds_8020 is None:
    print(f"  refitting {R_RUNS} x 80/20 runs")
    sss = StratifiedShuffleSplit(n_splits=R_RUNS, train_size=0.8, random_state=SEED)
    preds_8020 = np.stack([
        _fit_predict(emb_train[fit_idx], train_labels[fit_idx])
        for fit_idx, _ in sss.split(emb_train, train_labels)
    ])

preds_refit = _find_preds(RESULTS_DIR / "full_refit.npz", n_test, n_classes)
if preds_refit is None:
    print("  refitting on 100% of the training split")
    preds_refit = _fit_predict(emb_train, train_labels)[None, :]


# In[ ]:


# -----------------------------
# Score on the full and the clean test set
# -----------------------------
def _scores(preds, mask):
    y = test_labels[mask]
    f1 = np.array([f1_score(y, p[mask], average="macro") for p in preds])
    acc = np.array([accuracy_score(y, p[mask]) for p in preds])
    return f1, acc


full_mask = np.ones(n_test, dtype=bool)
rows = []
for name, preds in [("80/20", preds_8020), ("100% refit", preds_refit)]:
    f1_f, acc_f = _scores(preds, full_mask)
    f1_c, acc_c = _scores(preds, clean_mask)
    rows.append(dict(
        setting=name, runs=len(preds),
        f1_full=f1_f.mean(), f1_full_sd=f1_f.std(),
        f1_clean=f1_c.mean(), f1_clean_sd=f1_c.std(),
        f1_delta=f1_c.mean() - f1_f.mean(),
        acc_full=acc_f.mean(), acc_full_sd=acc_f.std(),
        acc_clean=acc_c.mean(), acc_clean_sd=acc_c.std(),
        acc_delta=acc_c.mean() - acc_f.mean(),
    ))

df_leak = pd.DataFrame(rows)
pd.set_option("display.float_format", lambda v: f"{v:.4f}")
print(f"\nMacro F1 / accuracy, full test (n={n_test}) vs clean test (n={n_clean})")
print("=" * 72)
print(df_leak.to_string(index=False))
print("\nDelta is clean minus full. Removing the duplicated test images drops")
print("images the classifier saw in near-identical form during training (pushes")
print(f"F1 down) and also drops {len(CONFLICT_TEST_IDX)} unavoidable label-conflict errors (pushes F1 up).")


# In[ ]:


# -----------------------------
# Per-class breakdown, 80/20
# -----------------------------
pc_full = np.stack([f1_score(test_labels, p, average=None, labels=range(n_classes))
                    for p in preds_8020])
pc_clean = np.stack([f1_score(test_labels[clean_mask], p[clean_mask],
                              average=None, labels=range(n_classes))
                     for p in preds_8020])

removed = np.bincount(test_labels[DUP_TEST_IDX], minlength=n_classes)
support = np.bincount(test_labels, minlength=n_classes)

df_pc = pd.DataFrame({
    "class": class_names_sorted,
    "test_n": support,
    "removed": removed,
    "removed_pct": 100 * removed / support,
    "f1_full": pc_full.mean(0),
    "f1_clean": pc_clean.mean(0),
    "delta": pc_clean.mean(0) - pc_full.mean(0),
}).sort_values("removed_pct", ascending=False)

print("\nPer-class, 80/20 (classes with no duplicated test images are unchanged)")
print("=" * 72)
print(df_pc.to_string(index=False))

df_leak.to_csv(RESULTS_DIR / "leakage_reeval_summary.csv", index=False)
df_pc.to_csv(RESULTS_DIR / "leakage_reeval_per_class.csv", index=False)
print(f"\nSaved: {RESULTS_DIR / 'leakage_reeval_summary.csv'}")
print(f"Saved: {RESULTS_DIR / 'leakage_reeval_per_class.csv'}")


# In[ ]:


get_ipython().system('jupyter nbconvert --to script 03_AQUA20_duplicates.ipynb')


# In[ ]:




