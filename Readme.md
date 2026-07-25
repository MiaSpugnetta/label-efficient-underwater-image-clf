# Label-efficient underwater species classification with frozen foundation model embeddings

This repository contains the code for the paper **“Label-efficient underwater image classification with logistic regression on frozen foundation model embeddings.”**

The project evaluates a simple pipeline for underwater species classification: frozen DINOv3 embeddings are extracted from AQUA20 images (a separate evaluation on the sea animals dataset is provided as well), then logistic regression classifiers are trained on top of those embeddings.

## Data and model access

This project requires access to both the DINOv3 model checkpoint and the AQUA20 dataset on Hugging Face.

DINOv3 Vision Transformer B/16 pretrained model:

https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m

The paper uses DINOv3 ViT-B/16 with 12 transformer blocks, hidden size 768, CLS-token extraction, L2 normalisation, and float32 embeddings. The resulting representation is one 768-dimensional vector per image.

AQUA20 dataset:

https://huggingface.co/datasets/taufiktrf/AQUA20

Please make sure both are accessible before running the notebooks.

Once you have access, log in to huggingface, e.g with 

```python
from huggingface_hub import login
from getpass import getpass

login(token=getpass("HF token: "))
```


For the sea animals dataset, please go to http://kaggle.com/docs/api and follow the description on how to authenticate on Kaggle to load the dataset. 
## Repository structure

```text
01_embedding.ipynb
02_experiment.ipynb
AQUA20_duplicates.ipynb
03_analysis.ipynb
Ablations.ipynb
seaanimals_generalisation.ipynb
requirements.txt
env-example
```

`01_embedding.ipynb` extracts frozen DINOv3 embeddings for the official AQUA20 train and test splits.

`02_experiment.ipynb` runs the classification experiments, including the 80/20 train/validation setup, absolute label-budget experiments, regularisation checks, and pooling comparisons.

`AQUA20_duplicates.ipynb` performs a duplicate analysis on the dataset and evaluates the trained classifiers on the deduplicated test-set.

`03_analysis.ipynb` generates result tables, figures, per-class analyses, confusion matrices, and visualisations.

`Ablations.ipynb` runs most of the ablations mentioned in the supplementary material, such as alternative classifiers, resolutions and dimensionality reduction.

`seaanimals_generalisation.ipynb` runs the main pipeline on a separate but comparable datset to evaluate generalisation beyond AQUA20 data. 

`requirements.txt` lists the Python dependencies.

`env-example` gives the expected local path configuration.

## Setup

Install PyTorch following the official instructions for your operating system and hardware:

https://pytorch.org/get-started/locally/

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Copy the example environment file:

```bash
cp env-example .env
```

Edit `.env` for your local setup. The repository expects the following path variables:

```text
PROJECT_PATH
DATASET_PATH
MODEL_PATH
```
`PROJECT_PATH` points to the project's working directory where all generated data, including cached embedding, intermediate files, experiment outputs, result tables, and generated figures will be stored. The required subdirectories will be created automatically under this location if they don't already exist.

`DATASET_PATH` points to the local location where the AQUA20 dataset should be stored. If the dataset is not found there, it is downloaded automatically from Hugging Face.

`MODEL_PATH` points to the local location where the DINOv3 model should be stored. If the model is not found there, it is downloaded automatically from Hugging Face.


## Expected runtime

After installation and data/model access are configured, the full pipeline should take less than one hour on an Apple M4 MacBook Air with 16 GB RAM, or comparable hardware, for all 8,171 AQUA20 images.


## Reproduction workflow

Run the notebooks in order:

```text
01_embedding_pubred.ipynb
02_experiment_pubred.ipynb
03_AQUA2_duplicates
04_analysis_pubred.ipynb
```

The first notebook extracts and caches embeddings. The second notebook runs the experiments. The third notebook creates the analysis outputs. 
For exact reproduction, we provide the original embeddings used in the paper at [10.5281/zenodo.20853142](https://doi.org/10.5281/zenodo.20853142).

```text
seaanimals_generalisation.ipynb
Ablations.ipynb
```

The ablation notebooks can be run to verify the performance on a separate dataset as well as to derive the reported supplementary material.

## Method summary

The workflow uses the official AQUA20 train/test split. DINOv3 embeddings are extracted once and then reused for the downstream experiments.

The main experiments train logistic regression classifiers on frozen embeddings under different label budgets. The official AQUA20 test split is reserved for final reporting and is not used for model selection.

## Results summary

The associated paper reports that frozen DINOv3 embeddings with logistic regression provide a strong label-efficient baseline for AQUA20. In the main 80/20 setup, the method reaches 91.4% macro F1. With 13 labeled examples per class, macro F1 already exceeds 80%.

## Citation

If you use this repository, please cite the associated paper:

```text
Rost, T. M., Figlia, M., Morgado-Dias, F., and Radeta, M.
Label-efficient underwater species classification with logistic regression on frozen foundation model embeddings.
```

## License and third-party resources

This repository contains code only. It does not redistribute the AQUA20 dataset or DINOv3 model weights.

The DINOv3 model is made available by Meta under the DINOv3 License. Users must review and accept the applicable model license and access conditions before downloading or using the model:

https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m

The AQUA20 dataset is made available separately on Hugging Face. Users must check and comply with the dataset terms provided by the dataset authors:

https://huggingface.co/datasets/taufiktrf/AQUA20

If you use this repository, please also cite the original DINOv3 and AQUA20 sources as appropriate.