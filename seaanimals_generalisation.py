#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import gc
import time
import json
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import requests
from pathlib import Path
from datetime import datetime
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.manifold import TSNE
from tqdm import tqdm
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


# Note: This suppresses warnings about having fewer features than test samples. 
# Given that this is expected in our absolute budget situation, it should be alright to do so.
import warnings

warnings.filterwarnings(
    "ignore",
    message="The number of unique classes is greater than 50% of the number of samples.*",
    category=UserWarning,
)


# Reruns are not consistent without this
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"  # macOS Accelerate


# In[4]:


from pathlib import Path
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()


DINO_MODEL = "facebook/dinov2-with-registers-base"  # "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_MODEL_NAME = "dino_v2"  # "dino_v3"


IMAGE_SIZE = 384 #512 #384 #224
BATCH_SIZE = 4

# Sea Animals has no official train/test partition, so we construct one
# deterministically here and treat it as the dataset's fixed partition for all
# downstream experiments, mirroring the role of AQUA20's official split.
TEST_FRAC = 0.2
SPLIT_SEED = 42

# Folders inside the extracted archive to ignore (some dataset versions ship
# non-animal extras). Discovered folders are printed below for verification.
EXCLUDE_FOLDERS = set()


# -----------------------------
# Experiment settings (identical to the AQUA20 run)
# -----------------------------
RANDOM_SEED = 42
N_RUNS = 100
N_RUNS_HYPER = 10
RANDOM_SEED_HYPER = 42072

BUDGETS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144]
TARGET_VAL = 50

lr_configs = [
    {"C": 0.1,   "class_weight": "balanced", "label": "C=0.1_Balanced"},
    {"C": 1.0,   "class_weight": "balanced", "label": "C=1.0_Balanced"},
    {"C": 10.0,  "class_weight": "balanced", "label": "C=10.0_Balanced"},
    {"C": 100.0, "class_weight": "balanced", "label": "C=100.0_Balanced"},
    {"C": 1000.0, "class_weight": "balanced", "label": "C=1000.0_Balanced"},
]

LR_MAX_ITER = 5000
LR_TOL = 1e-8


# -----------------------------
# Machine-specific paths (own folders, distinct from the AQUA20 run)
# -----------------------------
PROJECT_PATH = Path(os.getenv("PROJECT_PATH"))
EXP_PATH = Path(os.getenv(
        "EXPERIMENT_ROOT",
        PROJECT_PATH / f"{IMAGE_SIZE}_label_efficient_classification",
))

CACHE_DIR = EXP_PATH / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy_seaanimals"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "vencerlanz09/sea-animals-image-dataste")

DATASET_PATH = Path(os.getenv(
    "SEA_ANIMALS_PATH",
    PROJECT_PATH / "data" / "sea_animals_dataset"
))

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH",
    PROJECT_PATH / "model" / f"{DINO_MODEL_NAME}_weights"
))

RESULTS_DIR = EXP_PATH / f"{DINO_MODEL_NAME}_results" / f"seaanimals_{N_RUNS}_runs_cls_only"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

TORCH_DTYPE = torch.float32

print(f"Device:  {DEVICE}")
print(f"Dataset: {DATASET_PATH}")
print(f"Model:   {MODEL_PATH}")
print(f"Cache:   {CACHE_DIR}")
print(f"Results: {RESULTS_DIR}")


# In[5]:


if os.path.isdir(MODEL_PATH):
    print(f"Loading {DINO_MODEL_NAME.upper()} from local: {MODEL_PATH}")
    source = MODEL_PATH
else:
    print(f"Loading {DINO_MODEL_NAME.upper()} from Hub: {DINO_MODEL}")
    source = DINO_MODEL

processor = AutoImageProcessor.from_pretrained(source)
model = AutoModel.from_pretrained(source, torch_dtype=TORCH_DTYPE).to(DEVICE).eval()

# Save locally for next time
if not os.path.isdir(MODEL_PATH):
    print(f"Saving model to: {MODEL_PATH}")
    model.save_pretrained(MODEL_PATH)
    processor.save_pretrained(MODEL_PATH)


if DINO_MODEL_NAME == "dino_v2":
    n_layers = len(model.encoder.layer)
else:
    n_layers = len(model.layer)


print(f"{DINO_MODEL_NAME.upper()} ready: {n_layers} encoder layers on {DEVICE}")
assert n_layers == 12, f"Expected 12 for ViT-B, got {n_layers}"


# In[6]:


# ---------------------------------------------------------------------------
# Download Kaggle Sea Animals via REST API (bearer token, no kaggle CLI
# dependency). Requires a token at ~/.kaggle/access_token or KAGGLE_API_TOKEN.
# ---------------------------------------------------------------------------

def download_kaggle_dataset(owner_slash_dataset, dest_dir):
    dest_dir = Path(dest_dir)
    if dest_dir.exists() and any(dest_dir.iterdir()):
        print(f"Already downloaded: {dest_dir}")
        return dest_dir

    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner_slash_dataset}"
    token_env = os.getenv("KAGGLE_API_TOKEN")
    token_file = Path.home() / ".kaggle" / "access_token"
    token = token_env or (token_file.read_text().strip() if token_file.exists() else None)
    if not token:
        raise RuntimeError("No token found at ~/.kaggle/access_token or KAGGLE_API_TOKEN env var.")

    print(f"Downloading {owner_slash_dataset} (bearer token auth)...")
    resp = requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True)
    resp.raise_for_status()

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir.parent / f"{dest_dir.name}.zip"
    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_dir)
    zip_path.unlink()
    print(f"Extracted to: {dest_dir}")
    return dest_dir


DATASET_ROOT = download_kaggle_dataset(KAGGLE_DATASET, DATASET_PATH)

# Some Kaggle archives wrap everything in a single top-level directory; descend
# into it so class folders are found directly.
_subdirs = [p for p in DATASET_ROOT.iterdir() if p.is_dir()]
_has_imgs = any(p.suffix.lower() in (".jpg", ".jpeg", ".png") for p in DATASET_ROOT.iterdir())
if len(_subdirs) == 1 and not _has_imgs:
    DATASET_ROOT = _subdirs[0]

class_folders = sorted(
    p.name for p in DATASET_ROOT.iterdir()
    if p.is_dir() and p.name not in EXCLUDE_FOLDERS
)
print(f"Class folders found in {DATASET_ROOT}:")
print(class_folders)


# # Dedup

# In[7]:


# ---------------------------------------------------------------------------
# Signatures:
#   1. SHA-256 of raw file bytes          -> exact file duplicates
#   2. SHA-256 of decoded RGB pixels      -> re-encoded but pixel-identical
#   3. perceptual pHash + dHash (Hamming) -> resized / recompressed near-dupes
#      (a pair is fused only if BOTH pHash and dHash are within threshold, to
#       keep perceptual false positives low)
#
# Requires: pip install imagehash   (falls back to signatures 1+2 if absent)
# ---------------------------------------------------------------------------
import hashlib
from collections import defaultdict

try:
    import imagehash
    _HAVE_IMAGEHASH = True
except ImportError:
    _HAVE_IMAGEHASH = False
    print("[dedup] imagehash not installed -> perceptual pass DISABLED "
          "(exact byte+pixel only). Install: pip install imagehash")

PHASH_MAX_HAMMING = 4   # near-duplicate threshold in bits (0 disables fuzzy pass)
IMG_EXTS = (".jpg", ".jpeg", ".png")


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
    """Metric tree over Hamming space for fast near-duplicate queries."""
    def __init__(self): self.tree = None
    def add(self, item):                       # item = (idx, ImageHash)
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


def _byte_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def _pixel_sha(img):
    arr = np.asarray(img.convert("RGB"))
    h = hashlib.sha256(); h.update(repr(arr.shape).encode()); h.update(arr.tobytes())
    return h.hexdigest()


# ---- 1. inventory every image across all class folders -------------------
records = []   # each: dict(idx, path, cls, w, h, bytes)
byte_buckets, pix_buckets = defaultdict(list), defaultdict(list)
phashes, dhashes = [], []

flat_paths = []
for name in class_folders:
    for p in sorted((DATASET_ROOT / name).iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            flat_paths.append((name, p))

print(f"[dedup] scanning {len(flat_paths)} files ...")
for i, (name, p) in enumerate(flat_paths):
    try:
        img = Image.open(p).convert("RGB")
    except Exception as e:
        print(f"  [skip unreadable] {p}: {e}"); continue
    idx = len(records)
    records.append(dict(idx=idx, path=str(p), cls=name,
                        w=img.size[0], h=img.size[1], bytes=p.stat().st_size))
    byte_buckets[_byte_sha(p)].append(idx)
    pix_buckets[_pixel_sha(img)].append(idx)
    if _HAVE_IMAGEHASH and PHASH_MAX_HAMMING > 0:
        phashes.append(imagehash.phash(img)); dhashes.append(imagehash.dhash(img))
    if (i + 1) % 1000 == 0:
        print(f"  {i + 1}/{len(flat_paths)}")

n = len(records)

# ---- 2a. exact unions (byte + pixel) -------------------------------------
uf_exact = _UnionFind(n)
for buckets in (byte_buckets, pix_buckets):
    for idxs in buckets.values():
        for j in idxs[1:]:
            uf_exact.union(idxs[0], j)
n_exact_dup_groups = sum(
    1 for root in {uf_exact.find(r["idx"]) for r in records}
    if sum(uf_exact.find(r["idx"]) == root for r in records) > 1
)
n_exact_components = len({uf_exact.find(r["idx"]) for r in records})

# ---- 2b. full unions (exact + perceptual) --------------------------------
uf = _UnionFind(n)
for buckets in (byte_buckets, pix_buckets):
    for idxs in buckets.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
if _HAVE_IMAGEHASH and PHASH_MAX_HAMMING > 0:
    bk = _BKTree()
    for i in range(n):
        bk.add((i, phashes[i]))
    for i in range(n):
        for j in bk.query((i, phashes[i]), PHASH_MAX_HAMMING):
            if j != i and (dhashes[i] - dhashes[j]) <= PHASH_MAX_HAMMING:
                uf.union(i, j)
n_full_components = len({uf.find(r["idx"]) for r in records})
n_perceptual_merges = n_exact_components - n_full_components   # sets glued only by perceptual pass

# ---- 3. resolve components: drop conflicts, keep one canonical -----------
comps = defaultdict(list)
for r in records:
    comps[uf.find(r["idx"])].append(r)

kept, dropped_conflict, dropped_redundant, n_conflict_groups = [], 0, 0, 0
for members in comps.values():
    labels = {m["cls"] for m in members}
    if len(labels) > 1:                       # unresolvable label -> drop whole group
        n_conflict_groups += 1
        dropped_conflict += len(members)
        continue
    canonical = max(members, key=lambda m: (m["w"] * m["h"], m["bytes"], m["path"]))
    kept.append(canonical)
    dropped_redundant += len(members) - 1

# ---- 4. rebuild paths_by_class from kept canonical images ----------------
paths_by_class = defaultdict(list)
for m in kept:
    paths_by_class[m["cls"]].append(m["path"])
paths_by_class = {k: sorted(v) for k, v in sorted(paths_by_class.items())}

DEDUP_SUMMARY = dict(
    n_raw=n,
    n_exact_dup_groups=n_exact_dup_groups,
    n_perceptual_merges=n_perceptual_merges,
    n_conflict_groups=n_conflict_groups,
    dropped_conflict=dropped_conflict,
    dropped_redundant=dropped_redundant,
    n_final=len(kept),
    perceptual_enabled=bool(_HAVE_IMAGEHASH and PHASH_MAX_HAMMING > 0),
    phash_threshold=PHASH_MAX_HAMMING,
)

# ---- 5. optional manifest for the supplement -----------------------------
_kept_paths = {m["path"] for m in kept}
manifest = pd.DataFrame([
    dict(path=r["path"], cls=r["cls"], component=int(uf.find(r["idx"])),
         kept=(r["path"] in _kept_paths))
    for r in records
])
manifest.to_csv(f"{RESULTS_DIR}/dedup_manifest.csv", index=False)

print("\n[dedup] summary")
print("=" * 52)
for k, v in DEDUP_SUMMARY.items():
    print(f"  {k:<22s}: {v}")
print(f"  removed total          : {dropped_conflict + dropped_redundant} "
      f"({n} -> {len(kept)})")
print(f"  manifest               : {RESULTS_DIR}/dedup_manifest.csv")


# # Re-build dataset

# In[8]:


# ---------------------------------------------------------------------------
# Build the image inventory and the fixed stratified train/test partition over
# the FULL dataset (no per-class cap). Classes with fewer than 2 usable images
# are dropped so every retained class appears in both splits; retained classes
# are relabelled 0..K-1 contiguously.
# ---------------------------------------------------------------------------

IMG_EXTS = (".jpg", ".jpeg", ".png")

# paths_by_class comes from the dedup cell; only enforce >=2 per class to allow a split
for name in list(paths_by_class):
    if len(paths_by_class[name]) < 2:
        print(f"  [!!] {name}: only {len(paths_by_class[name])} images after dedup -- dropped")
        del paths_by_class[name]

CLASS_NAMES = sorted(paths_by_class)
class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}

rng = np.random.default_rng(SPLIT_SEED)
train_paths, train_labels = [], []
test_paths, test_labels = [], []

for name in CLASS_NAMES:
    paths = paths_by_class[name]
    n_cls = len(paths)
    perm = rng.permutation(n_cls)
    n_test_cls = max(1, round(n_cls * TEST_FRAC))
    n_test_cls = min(n_test_cls, n_cls - 1)  # keep at least 1 train image
    test_sel = set(int(i) for i in perm[:n_test_cls])
    for i, p in enumerate(paths):
        if i in test_sel:
            test_paths.append(str(p))
            test_labels.append(class_to_idx[name])
        else:
            train_paths.append(str(p))
            train_labels.append(class_to_idx[name])

train_labels = np.array(train_labels)
test_labels = np.array(test_labels)

n_train = len(train_paths)
n_test = len(test_paths)

print(f"Train: {n_train} images")
print(f"Test:  {n_test} images")
print(f"Classes ({len(CLASS_NAMES)}): {CLASS_NAMES}")

with open(os.path.join(CACHE_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)


# In[9]:


def get_embeddings(images, processor, model, device, batch_size=16, verbose=True):
    """
    Extract CLS token and patch-mean pooled embeddings from frozen DINO model.
    Pools each batch on the fly to avoid accumulating raw patch tokens.

    Returns dict with:
      cls_tokens: (N, 768) unnormalised CLS tokens
      patch_mean: (N, 768) L2-normalised patch-mean pooled embeddings
    """
    all_cls, all_patch_mean = [], []
    n = len(images)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        inputs = processor(
            images=images[start:end], return_tensors="pt",
            do_resize=True, size={"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        ).to(device)

        with torch.inference_mode():
            outputs = model(**inputs)

        hidden = outputs.last_hidden_state
        pv = inputs["pixel_values"]
        n_patches = (pv.shape[2] // 16) * (pv.shape[3] // 16)
        extra = hidden.shape[1] - n_patches

        cls = hidden[:, 0].float().cpu().numpy().copy()
        all_cls.append(cls)

        patches = hidden[:, extra:].float()
        patches = F.normalize(patches, dim=-1)
        pooled = F.normalize(patches.mean(dim=1), dim=-1)
        all_patch_mean.append(pooled.cpu().numpy().copy())

        if verbose and (end % max(50, batch_size) == 0 or end == n):
            print(f"  {end}/{n}")

        del inputs, outputs, hidden, patches, pooled, cls
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return {
        "cls_tokens": np.concatenate(all_cls, axis=0),
        "patch_mean": np.concatenate(all_patch_mean, axis=0),
    }


# In[10]:


man = pd.read_csv(Path(RESULTS_DIR) / "dedup_manifest.csv")
kept = man[man["kept"]]

paths_by_class = {cls: sorted(g["path"].tolist()) for cls, g in kept.groupby("cls")}
paths_by_class = {k: v for k, v in sorted(paths_by_class.items()) if len(v) >= 2}

CLASS_NAMES = sorted(paths_by_class)
class_to_idx = {name: i for i, name in enumerate(CLASS_NAMES)}

rng = np.random.default_rng(SPLIT_SEED)
train_paths, train_labels, test_paths, test_labels = [], [], [], []
for name in CLASS_NAMES:
    paths = paths_by_class[name]
    n_cls = len(paths)
    perm = rng.permutation(n_cls)
    n_test_cls = min(max(1, round(n_cls * TEST_FRAC)), n_cls - 1)
    test_sel = set(int(i) for i in perm[:n_test_cls])
    for i, p in enumerate(paths):
        (test_paths if i in test_sel else train_paths).append(str(p))
        (test_labels if i in test_sel else train_labels).append(class_to_idx[name])

train_labels = np.array(train_labels); test_labels = np.array(test_labels)
n_train, n_test = len(train_paths), len(test_paths)

with open(os.path.join(CACHE_DIR, "class_names.json"), "w") as f:
    json.dump(CLASS_NAMES, f, indent=2)

train_cache = os.path.join(CACHE_DIR, "seaanimals_train_embeddings.npz")
test_cache  = os.path.join(CACHE_DIR, "seaanimals_test_embeddings.npz")

if os.path.exists(train_cache) and os.path.exists(test_cache):
    _tr = dict(np.load(train_cache).items())
    _te = dict(np.load(test_cache).items())
    assert _tr["cls_tokens"].shape[0] == n_train, (_tr["cls_tokens"].shape[0], n_train)
    assert _te["cls_tokens"].shape[0] == n_test,  (_te["cls_tokens"].shape[0],  n_test)
    assert np.array_equal(_te["labels"], test_labels), \
        "replayed split does not reproduce embedded test labels — ABORTED, nothing overwritten"
    _tr["labels"] = train_labels
    _te["labels"] = test_labels
    np.savez_compressed(train_cache, paths=np.array(train_paths),
                        **{k: v for k, v in _tr.items() if k != "paths"})
    np.savez_compressed(test_cache,  paths=np.array(test_paths),
                        **{k: v for k, v in _te.items() if k != "paths"})
    print("aligned: npz labels rewritten (train labels 10969 -> {}).".format(n_train))
else:
    print("npz missing — split constructed; embedding cells will embed exactly these paths.")

print(f"train {n_train} / test {n_test} / classes {len(CLASS_NAMES)}")


# In[11]:


train_cache = os.path.join(CACHE_DIR, "seaanimals_train_embeddings.npz")

if os.path.exists(train_cache):
    print(f"Loading cached train embeddings: {train_cache}")
    _npz = np.load(train_cache)
    train_emb = {k: _npz[k] for k in _npz.files}
    train_labels = train_emb["labels"]
    assert train_emb["cls_tokens"].shape[0] == n_train
else:
    print(f"Loading train images ({n_train})...")
    train_images = [Image.open(p).convert("RGB") for p in train_paths]
    print(f"Extracting train embeddings ({n_train} images)...")
    t0 = time.time()
    train_emb = get_embeddings(
        train_images, processor, model, DEVICE,
        batch_size=BATCH_SIZE, verbose=True
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({elapsed/n_train:.2f}s per image)")
    del train_images
    gc.collect()
    np.savez_compressed(train_cache, labels=train_labels, **train_emb)
    print(f"  Saved: {train_cache}")

print(f"  cls_tokens: {train_emb['cls_tokens'].shape}")
print(f"  patch_mean: {train_emb['patch_mean'].shape}")


# In[12]:


test_cache = os.path.join(CACHE_DIR, "seaanimals_test_embeddings.npz")

if os.path.exists(test_cache):
    print(f"Loading cached test embeddings: {test_cache}")
    _npz = np.load(test_cache)
    test_emb = {k: _npz[k] for k in _npz.files}
    test_labels = test_emb["labels"]
    assert test_emb["cls_tokens"].shape[0] == n_test
else:
    print(f"Loading test images ({n_test})...")
    test_images = [Image.open(p).convert("RGB") for p in test_paths]
    print(f"Extracting test embeddings ({n_test} images)...")
    t0 = time.time()
    test_emb = get_embeddings(
        test_images, processor, model, DEVICE,
        batch_size=BATCH_SIZE, verbose=True
    )
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({elapsed/n_test:.2f}s per image)")
    del test_images
    gc.collect()
    np.savez_compressed(test_cache, labels=test_labels, **test_emb)
    print(f"  Saved: {test_cache}")

print(f"  cls_tokens: {test_emb['cls_tokens'].shape}")
print(f"  patch_mean: {test_emb['patch_mean'].shape}")


# In[13]:


# ---------------------------------------------------------------------------
# Sample grids for the appendix figure
# ---------------------------------------------------------------------------
from collections import Counter
import random as _random
def _show_sample_grid(images, labels, title, n=10, n_samples=3,
                      class_names=None, seed=42, save_path=None):
    """Grid of sample images: one row per class, n_samples columns."""
    _random.seed(seed)
    label_arr = np.array(labels)
    counts = Counter(label_arr.tolist())
    classes = [cls for cls, _ in counts.most_common(n)]
    classes = sorted(classes)

    pool = {cls: list(np.where(label_arr == cls)[0]) for cls in classes}

    cell_size = 2.4
    fig, axes = plt.subplots(
        len(classes), n_samples,
        figsize=(cell_size * n_samples, cell_size * len(classes)),
        constrained_layout=True,
    )
    if len(classes) == 1:
        axes = axes[np.newaxis, :]

    for r, cls in enumerate(classes):
        idxs = pool.get(cls, [])
        chosen = _random.sample(idxs, min(n_samples, len(idxs)))
        chosen += [None] * (n_samples - len(chosen))

        name = class_names[cls] if class_names else f"Class {cls}"

        for c, idx in enumerate(chosen):
            ax = axes[r, c]
            ax.axis("off")
            if idx is not None:
                ax.imshow(Image.open(images[idx]).convert("RGB"), interpolation="lanczos")

        axes[r, 0].set_ylabel(
            name, fontsize=10, rotation=0,
            labelpad=6, va="center", ha="right",
        )

    fig.suptitle(title, fontsize=14, fontweight="bold")
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    return fig


GRID_DIR = CACHE_DIR / ".." / "figures"
GRID_DIR.mkdir(parents=True, exist_ok=True)

_show_sample_grid(
    train_paths, train_labels, "Sea Animals constructed TRAIN",
    n=10, class_names=CLASS_NAMES, seed=43,
    save_path=f"{GRID_DIR}/sample_grid_train_seaanimals.png",
)
_show_sample_grid(
    test_paths, test_labels, "Sea Animals constructed TEST",
    n=10, class_names=CLASS_NAMES, seed=43,
    save_path=f"{GRID_DIR}/sample_grid_test_seaanimals.png",
)
print(f"Saved sample grids to {GRID_DIR}")


# In[14]:


def _l2_normalize(x, axis=-1, eps=1e-12):
    norms = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norms, eps)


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


# In[15]:


_tr = np.load(train_cache); _te = np.load(test_cache)
print("mem   train:", len(train_paths), "paths |", len(train_labels), "labels |", train_emb["cls_tokens"].shape[0], "emb")
print("mem   test :", len(test_paths),  "paths |", len(test_labels),  "labels |", test_emb["cls_tokens"].shape[0],  "emb")
print("cache train:", _tr["labels"].shape[0], "labels |", _tr["cls_tokens"].shape[0], "emb")
print("cache test :", _te["labels"].shape[0], "labels |", _te["cls_tokens"].shape[0], "emb")


# In[16]:


# Rebuild labels/combined arrays from the cache (identical layout to AQUA20).
with open(os.path.join(CACHE_DIR, "class_names.json")) as f:
    CLASS_NAMES = json.load(f)

eligible_classes = sorted(np.unique(train_labels).tolist())
label_remap = {orig: new for new, orig in enumerate(eligible_classes)}

train_labels = np.array([label_remap[l] for l in train_labels])
test_labels  = np.array([label_remap[l] for l in test_labels])

n_train    = len(train_labels)
n_test     = len(test_labels)
n_classes  = len(eligible_classes)
n_combined = n_train + n_test

test_idx_fixed  = np.arange(n_train, n_combined)
combined_labels = np.concatenate([train_labels, test_labels])
class_names_map = {i: CLASS_NAMES[eligible_classes[i]] for i in range(n_classes)}
class_names_sorted = [class_names_map[i] for i in range(n_classes)]
labels_test_true = combined_labels[test_idx_fixed]

# CLS tokens: L2 normalise and stack (train then test)
cls_train = _l2_normalize(train_emb["cls_tokens"].astype(np.float32))
cls_test  = _l2_normalize(test_emb["cls_tokens"].astype(np.float32))
combined_emb_raw = np.vstack([cls_train, cls_test])
del cls_train, cls_test

assert combined_emb_raw.shape[0] == n_combined
print(f"Train: {n_train}  Test: {n_test}  Classes: {n_classes}")
print(f"CLS embedding dim: {combined_emb_raw.shape[1]}")


# ## Hyperparameter search

# In[17]:


# ---------------------------------------------------------------------------
# Standalone anchors for the Sea Animals result (no external upper baseline):
# a predict-by-prior floor, plus dataset descriptors for the Methods paragraph.
# ---------------------------------------------------------------------------
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, accuracy_score

# Predict-by-prior floor (majority class for every test image; prior from train).
# Features are ignored by strategy="prior", so a placeholder X of correct shape.
dummy = DummyClassifier(strategy="prior")
dummy.fit(np.zeros((n_train, 1)), train_labels)
pred_dummy = dummy.predict(np.zeros((n_test, 1)))
dummy_f1 = f1_score(labels_test_true, pred_dummy, average="macro", zero_division=0)
dummy_acc = accuracy_score(labels_test_true, pred_dummy)

counts = np.bincount(labels_test_true, minlength=n_classes)
maj_cls = int(counts.argmax())
maj_prev = counts[maj_cls] / counts.sum()

print("Sea Animals descriptors (for Methods)")
print("=" * 50)
print(f"  Classes retained : {n_classes}")
print(f"  Train images     : {n_train}")
print(f"  Test images      : {n_test}")
print(f"  Total images     : {n_train + n_test}")
print(f"  Majority class   : {class_names_map[maj_cls]} "
      f"({counts[maj_cls]}/{counts.sum()} = {maj_prev:.1%})")
print("\nStandalone anchor (for Results)")
print("=" * 50)
print(f"  Dummy (prior)  macro F1 = {dummy_f1:.3f}   accuracy = {dummy_acc:.3f}")


# In[18]:


VAL_FRAC_HYPER = 0.2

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

grid_df = pd.DataFrame(grid_search_rows)
grid_summary = grid_df.groupby("config_label").agg(
    val_f1_mean=("val_f1_macro", "mean"),
    val_f1_std=("val_f1_macro", "std"),
).sort_values("val_f1_mean", ascending=False)

print(grid_summary)

best_label = grid_summary.index[0]
lr_config = [c for c in lr_configs if c["label"] == best_label][0]
print(f"\nSelected: {lr_config}")

grid_df.to_csv(f"{RESULTS_DIR}/hp_search.csv", index=False)
np.savez_compressed(
    f"{RESULTS_DIR}/hp_search.npz",
    C_values=np.array([c["C"] for c in lr_configs]),
    val_f1=grid_df.pivot(index="run", columns="C", values="val_f1_macro").values,
)
print(f"Saved: {RESULTS_DIR}/hp_search.npz")


# ## full validation run with 80/20 train/val split

# In[19]:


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


# ## Full 100% refit on hyperparam validated parameters

# In[20]:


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


# ## Absolute budget test run

# In[21]:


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

df_budgets.to_csv(f"{RESULTS_DIR}/budgets.csv", index=False)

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

#  ## sensitivity analysis for C=10 on absolute budget

# In[22]:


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


# ## Ablation 2: Patch Mean

# In[23]:


patch_train = train_emb["patch_mean"].astype(np.float32)
patch_test  = test_emb["patch_mean"].astype(np.float32)

combined_emb_patch = np.vstack([patch_train, patch_test])
del patch_train, patch_test
assert combined_emb_patch.shape[0] == n_combined
print(f"Patch-mean embedding dim: {combined_emb_patch.shape[1]}")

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


# # Analysis / figures

# ## t-SNE

# In[24]:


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
fig.savefig(f"{RESULTS_DIR}/tsne_cls.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {RESULTS_DIR}/tsne_cls.pdf")


# ## Headline numbers

# In[25]:


hp_summary = (
    grid_df.groupby("C")
    .agg(val_f1_mean=("val_f1_macro", "mean"), val_f1_std=("val_f1_macro", "std"))
    .sort_values("val_f1_mean", ascending=False)
)
print("Hyperparameter search (n=10, 80/20 stratified split)")
print("=" * 60)
for C, row in hp_summary.iterrows():
    marker = " <-- selected" if C == hp_summary.index[0] else ""
    print(f"  C={C:<6.1f}  Val F1 = {row['val_f1_mean']:.3f} +/- {row['val_f1_std']:.3f}{marker}")

print("\n100% Refit (n=100 runs)")
print("=" * 50)
print(f"  Test macro F1:  {df_full['test_f1_macro'].mean():.3f} +/- {df_full['test_f1_macro'].std():.3f}")
print(f"  Test accuracy:  {df_full['test_accuracy'].mean():.3f} +/- {df_full['test_accuracy'].std():.3f}")

print("\n80/20 Split (n=100 runs)")
print("=" * 50)
print(f"  Val macro F1:   {df_80_20['val_f1_macro'].mean():.3f} +/- {df_80_20['val_f1_macro'].std():.3f}")
print(f"  Test macro F1:  {df_80_20['test_f1_macro'].mean():.3f} +/- {df_80_20['test_f1_macro'].std():.3f}")
print(f"  Test accuracy:  {df_80_20['test_accuracy'].mean():.3f} +/- {df_80_20['test_accuracy'].std():.3f}")


# ## Per class

# In[26]:


test_preds_80_20 = split_80_20_preds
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

rows = []
for cls in classes:
    name = class_names_map[cls]
    n_test_cls = int((labels_test_true == cls).sum())
    rows.append({
        "class_name": name,
        "n": n_test_cls,
        "ours_f1_mean": per_class_f1[:, cls].mean(),
        "ours_f1_std": per_class_f1[:, cls].std(),
    })

df_perclass = pd.DataFrame(rows)

print("Per-class F1 at 80/20 split (n=100)")
print("=" * 60)
print(f"{'Class':<18s} {'n':>4s} {'Ours F1':>14s}")
for _, r in df_perclass.iterrows():
    print(f"  {r['class_name']:<16s} {r['n']:>4d} {r['ours_f1_mean']:.3f} +/- {r['ours_f1_std']:.3f}")
print(f"\n  {'Macro avg.':<16s}      {df_perclass['ours_f1_mean'].mean():.3f} "
      f"+/- {df_80_20['test_f1_macro'].std():.3f}")

df_perclass.to_csv(f"{RESULTS_DIR}/perclass_80_20.csv", index=False)


# In[27]:


df_sorted = df_perclass.sort_values("ours_f1_mean", ascending=True).copy()

fig, ax = plt.subplots(figsize=(8, 8))
ax.barh(
    df_sorted["class_name"], df_sorted["ours_f1_mean"],
    xerr=df_sorted["ours_f1_std"], color="steelblue",
    edgecolor="white", capsize=3, error_kw={"ecolor": "0.3", "linewidth": 1}
)
model_name = DINO_MODEL_NAME.split("_")[0].upper() + DINO_MODEL_NAME.split("_")[1]
ax.set_xlabel(f"Test F1 (Frozen {model_name} CLS + Logistic Regression)", fontsize=12)
ax.set_title("Per-Class F1 at 80/20 (with \u00b11 SD Error Bars)", fontweight="bold", fontsize=13)
ax.set_xlim(0, 1.0)
ax.xaxis.grid(True, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{RESULTS_DIR}/f1_per_class_cls.pdf", dpi=300)
plt.show()


# In[28]:


cm_sum = np.zeros((n_classes, n_classes), dtype=float)
for run in range(test_preds_80_20.shape[0]):
    cm_sum += confusion_matrix(labels_test_true, test_preds_80_20[run],
                               labels=np.arange(n_classes))
cm_mean = cm_sum / test_preds_80_20.shape[0]
cm_norm = cm_mean / cm_mean.sum(axis=1, keepdims=True)
annot = np.round(cm_mean).astype(int).astype(str)

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
            xticklabels=class_names_sorted, yticklabels=class_names_sorted,
            square=True, cbar_kws={"label": "Proportion"}, ax=ax,
            linewidths=0.5, linecolor="white")
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True", fontsize=12)
ax.set_title("Confusion Matrix (Full Supervision, Mean Counts over 100 Runs)", fontweight="bold", fontsize=13)
plt.xticks(rotation=45, ha="right", fontsize=9)
plt.yticks(rotation=0, fontsize=9)
fig.tight_layout()
fig.savefig(f"{RESULTS_DIR}/confusion_matrix_cls.pdf", dpi=300)
plt.show()
print(f"Saved: {RESULTS_DIR}/confusion_matrix_cls.pdf")


# ## Budget summary + label-efficiency curve

# In[29]:


budget_summary = (
    df_budgets.groupby("budget_per_class")
    .agg(
        test_f1_mean=("test_f1_macro", "mean"),
        test_f1_std=("test_f1_macro", "std"),
        test_acc_mean=("test_accuracy", "mean"),
        test_acc_std=("test_accuracy", "std"),
    ).loc[BUDGETS]
)

row_full = {
    "test_f1_mean": df_full["test_f1_macro"].mean(),
    "test_f1_std": df_full["test_f1_macro"].std(),
}
row_80_20 = {
    "test_f1_mean": df_80_20["test_f1_macro"].mean(),
    "test_f1_std": df_80_20["test_f1_macro"].std(),
}

print("Mean test-set performance (n=100 runs)")
print("=" * 60)
for budget, row in budget_summary.iterrows():
    print(f"  {budget:>3d}/cls  F1 = {row['test_f1_mean']:.3f} +/- {row['test_f1_std']:.3f}"
          f"  Acc = {row['test_acc_mean']:.3f} +/- {row['test_acc_std']:.3f}")
print(f"  {'80/20':>6s}  F1 = {row_80_20['test_f1_mean']:.3f} +/- {row_80_20['test_f1_std']:.3f}")
print(f"  {'100%':>6s}  F1 = {row_full['test_f1_mean']:.3f} +/- {row_full['test_f1_std']:.3f}")


# In[30]:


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
ax.axhline(row_full["test_f1_mean"], ls="--", color="0.4", linewidth=1.2,
           label=f"100% train refit ({row_full['test_f1_mean']:.3f})")
ax.set_xlabel("Labeled examples per class", fontsize=12)
ax.set_ylabel("Test Macro F1", fontsize=12)
ax.set_title(f"Label Efficiency: Frozen {model_name} CLS + LR (Sea Animals)", fontweight="bold", fontsize=13)
ax.set_xscale("log")
ax.set_xticks(BUDGETS)
ax.set_xticklabels(BUDGETS)
ax.legend(fontsize=10, frameon=True)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(f"{RESULTS_DIR}/sea_aninmals_f1_vs_budget_cls.pdf", dpi=300)
plt.show()
print(f"Saved: {RESULTS_DIR}/sea_ainmals_f1_vs_budget_cls.pdf")


# In[31]:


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
            for run in range(N_RUNS)
        ])
        line += f"  {f1s.mean():.3f}±{f1s.std():.3f}"
    print(line)


# ## Appendix: patch-mean t-SNE

# In[ ]:


print("Computing t-SNE for patch-mean (this may take a moment)...")
tsne_patch = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
patch_2d = tsne_patch.fit_transform(combined_emb_patch)
print(f"  KL divergence: {tsne_patch.kl_divergence_:.3f}")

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
fig.savefig(f"{RESULTS_DIR}/tsne_patchmean.pdf", dpi=300, bbox_inches="tight")
plt.show()
print(f"Saved: {RESULTS_DIR}/tsne_patchmean.pdf")


# In[ ]:


get_ipython().system('jupyter nbconvert --to script seaanimals_generalisation.ipynb')


# In[ ]:




