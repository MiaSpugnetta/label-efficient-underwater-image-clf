#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from datasets import load_dataset, load_from_disk, DatasetDict
from transformers import AutoImageProcessor, AutoModel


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
import torch
from dotenv import load_dotenv

load_dotenv()


# ------------------------------------------------------------
# Experiment configuration
# ------------------------------------------------------------
DINO_MODEL = "facebook/dinov2-with-registers-base"  # "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_MODEL_NAME = "dino_v2"  # "dino_v3"

IMAGE_SIZE = 384  #512 #384 #224
BATCH_SIZE = 4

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

MODEL_PATH = Path(os.getenv(
    "MODEL_PATH",
    PROJECT_PATH / "label_efficient_classification" / "model" / f"{DINO_MODEL_NAME}_weights",
))

# Resolution-specific outputs
CACHE_DIR = EXPERIMENT_ROOT / "cache" / f"{DINO_MODEL_NAME}_embeddings_npy"
RESULTS_DIR = EXPERIMENT_ROOT / f"{DINO_MODEL_NAME}_results"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------
if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

TORCH_DTYPE = torch.float32

print(f"Resolution: {IMAGE_SIZE} × {IMAGE_SIZE}")
print(f"Device:     {DEVICE}")
print(f"Experiment: {EXPERIMENT_ROOT}")
print(f"Dataset:    {DATASET_PATH}")
print(f"Model:      {MODEL_PATH}")
print(f"Cache:      {CACHE_DIR}")
print(f"Results:    {RESULTS_DIR}")


# In[4]:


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


# In[5]:


model.eval()


# In[6]:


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

train_images = [ex["image"].convert("RGB") for ex in aq_train_ds]
train_labels = np.array([ex["label"] for ex in aq_train_ds])
test_images  = [ex["image"].convert("RGB") for ex in aq_test_ds]
test_labels  = np.array([ex["label"] for ex in aq_test_ds])

CLASS_NAMES = (
    aq_train_ds.features["label"].names
    if hasattr(aq_train_ds.features["label"], "names")
    else [str(i) for i in range(20)]
)

n_train = len(train_images)
n_test  = len(test_images)

print(f"Train: {n_train} images")
print(f"Test:  {n_test} images")
print(f"Classes: {CLASS_NAMES}")


# In[7]:


# ---------------------------------------------------------------------------
# Generate sample grids for publication (Figure 1)
# ---------------------------------------------------------------------------
from collections import Counter
import random as _random
import matplotlib.pyplot as plt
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
                ax.imshow(images[idx], interpolation="lanczos")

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
    train_images, train_labels, "AQUA20 official TRAIN",
    n=10, class_names=CLASS_NAMES, seed=43,
    save_path=f"{GRID_DIR}/sample_grid_train.png",
)
_show_sample_grid(
    test_images, test_labels, "AQUA20 official TEST",
    n=10, class_names=CLASS_NAMES, seed=43,
    save_path=f"{GRID_DIR}/sample_grid_test.png",
)
print(f"Saved: {GRID_DIR}/sample_grid_train.png")
print(f"Saved: {GRID_DIR}/sample_grid_test.png")


# In[8]:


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


# In[9]:


import gc

train_cache = os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_train_embeddings.npz")

if os.path.exists(train_cache):
    print(f"Loading cached train embeddings: {train_cache}")
    train_emb = np.load(train_cache)
    train_emb = {k: train_emb[k] for k in train_emb.files}
    assert train_emb["cls_tokens"].shape[0] == n_train
else:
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
    np.savez_compressed(train_cache, **train_emb)
    print(f"  Saved: {train_cache}")

print(f"  cls_tokens: {train_emb['cls_tokens'].shape}")
print(f"  patch_mean: {train_emb['patch_mean'].shape}")


# In[ ]:


test_cache = os.path.join(CACHE_DIR, f"{IMAGE_SIZE}_official_test_embeddings.npz")

if os.path.exists(test_cache):
    print(f"Loading cached test embeddings: {test_cache}")
    test_emb = np.load(test_cache)
    test_emb = {k: test_emb[k] for k in test_emb.files}
    assert test_emb["cls_tokens"].shape[0] == n_test
else:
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
    np.savez_compressed(test_cache, **test_emb)
    print(f"  Saved: {test_cache}")

print(f"  cls_tokens: {test_emb['cls_tokens'].shape}")
print(f"  patch_mean: {test_emb['patch_mean'].shape}")


# In[ ]:


# ---------------------------------------------------------------------------
# Reproducibility metadata
# ---------------------------------------------------------------------------
import json
import platform
import subprocess
import sys
import sklearn
import transformers
import datasets
import PIL


def _safe_sysctl(name):
    try:
        return subprocess.check_output(
            ["sysctl", "-n", name],
            text=True,
        ).strip()
    except Exception:
        return None


if torch.cuda.is_available():
    accelerator_name = torch.cuda.get_device_name(0)
elif torch.backends.mps.is_available():
    accelerator_name = _safe_sysctl("machdep.cpu.brand_string") or "Apple MPS"
else:
    accelerator_name = platform.processor() or "CPU"

reproducibility_metadata = {
    "model_name": DINO_MODEL,
    "model_source": str(source),
    "model_commit_hash": getattr(model.config, "_commit_hash", None),
    "processor_commit_hash": getattr(processor, "_commit_hash", None),
    "model_config": model.config.to_dict(),
    "processor_config": processor.to_dict(),
    "image_size_requested": IMAGE_SIZE,
    "batch_size": BATCH_SIZE,
    "device": DEVICE,
    "accelerator_name": accelerator_name,
    "torch_dtype": str(TORCH_DTYPE),
    "python_version": sys.version,
    "platform": platform.platform(),
    "machine": platform.machine(),
    "numpy_version": np.__version__,
    "torch_version": torch.__version__,
    "transformers_version": transformers.__version__,
    "datasets_version": datasets.__version__,
    "scikit_learn_version": sklearn.__version__,
    "pillow_version": PIL.__version__,
    "random_seed_main": 42,
    "random_seed_hyperparameter_search": 42072,
    "tsne_seed": 42,
}

def make_paths_relative(obj):
    if isinstance(obj, dict):
        return {k: make_paths_relative(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [make_paths_relative(v) for v in obj]
    elif isinstance(obj, str):
        return obj.replace(str(PROJECT_PATH), ".")
    return obj

reproducibility_metadata = make_paths_relative(reproducibility_metadata)

metadata_path = CACHE_DIR / f"{IMAGE_SIZE}_reproducibility_metadata.json"
with open(metadata_path, "w") as f:
    json.dump(reproducibility_metadata, f, indent=2)

print(f"Saved: {metadata_path}")
print("Processor settings:")
for key in [
    "do_resize",
    "size",
    "resample",
    "do_center_crop",
    "crop_size",
    "do_rescale",
    "rescale_factor",
    "do_normalize",
    "image_mean",
    "image_std",
]:
    print(f"  {key}: {getattr(processor, key, None)}")


# In[ ]:


get_ipython().system('jupyter nbconvert --to script 01_embedding.ipynb')


# In[ ]:




