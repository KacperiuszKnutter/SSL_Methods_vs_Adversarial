# SSL_Methods_vs_Adversarial

This repository contains the code accompanying an engineering thesis on self-supervised visual representations: how they use the feature space, how far they can be compressed, and how robust they are to adversarial attacks and natural image corruptions.

The code is a thin wrapper around the **[solo-learn](https://github.com/vturrisi/solo-learn)** library (SimCLR, DINO, Barlow Twins, VICReg, SimSiam) plus a self-contained module with adversarial and feature-space attacks.

## What is (and is not) in this repository

**Included**

* `project/src/` – the wrapper around solo-learn: model loading, feature extraction, k-NN / linear evaluation, feature-space analysis and knowledge distillation.
* `project/src/robustness/` – implementations of the attacks, natural corruptions and their evaluation loops.
* `project/configs/` – YAML configurations for benchmarks, pretraining and the distillation / data-quantity experiments.
* `project/tests/` – unit tests of the attacks (CPU only, no dataset needed).
* `solo-learn/` – a copy of solo-learn with small modifications (training on a fixed subset of a dataset, see below).

**Not included**

* datasets, model checkpoints, extracted embeddings and all experiment outputs (`project/models_out/`, `datasets/`, `outputs/`);
* the scripts that orchestrated the individual thesis experiments (sweeps over models and hyperparameters, figure and table generation) and the analysis notebooks;
* the thesis text itself.

The included code is enough to evaluate any supported SSL checkpoint, run the distillation variants and attack any frozen encoder with a linear head.

## Credits & Acknowledgements

The self-supervised methods, their training code and most of the data pipeline come from **[solo-learn](https://github.com/vturrisi/solo-learn)**. All credit for these implementations goes to its authors. The attacks follow the original papers: FGSM (Goodfellow et al., 2015), PGD (Madry et al., 2018), DeepFool (Moosavi-Dezfooli et al., 2016), Carlini & Wagner L2 (2017) and CosPGD (Agnihotri et al., 2024); CIFAR-10-C comes from Hendrycks & Dietterich (2019).

## Project structure

```
project/
├── main.py                 # entry point: benchmark / training / fine-tuning from a YAML config
├── fetch_data_set.py       # dataset download (CIFAR-10, STL-10, ...)
├── convert_vissl.py        # conversion of VISSL checkpoints
├── configs/
│   ├── benchmark/          # evaluation configs (ResNet-50 from ImageNet, ResNet-18 from STL-10)
│   │   ├── kd_v2/          # distillation students (variants A–F), best / last checkpoint
│   │   ├── kd_ablation/    # earlier distillation ablation
│   │   └── stl_subsets/    # SimCLR ResNet-18 trained on subsets of STL-10
│   ├── pretrain/
│   └── finetune/
├── src/
│   ├── benchmark_runner.py # feature extraction, k-NN, linear probe, UMAP
│   ├── feature_analyzer.py # SVD, effective rank, redundancy, dense similarity
│   ├── compression_runner.py # PCA, MLP head and knowledge distillation ResNet-50 -> ResNet-18
│   ├── model_registry.py, model_trainer.py, fine_tuner.py, report_builder.py, utils.py
│   └── robustness/         # attacks and robustness evaluation (see below)
├── notebooks/templates/    # report templates
└── tests/                  # tests of the attacks
```

### Robustness module (`project/src/robustness/`)

| File | Content |
|---|---|
| `model_zoo.py` | `RobustClassifier`: image in [0, 1] → normalisation → frozen encoder → linear head, so attacks work directly in pixel space |
| `linear_head.py` | differentiable linear probe trained on clean features |
| `attacks/fgsm.py`, `attacks/pgd.py` | FGSM and PGD (L∞), with optional random restarts (`Restarts`) |
| `attacks/deepfool.py`, `attacks/cw.py` | minimum-norm L2 attacks: DeepFool and Carlini & Wagner L2 |
| `attacks/feature.py` | attacks on the representation without labels or head: `CosinePGD`, `SVDTopPGD`, `SVDTailPGD` |
| `svd_basis.py` | SVD basis of the feature space, effective rank, energy shares |
| `evaluator.py` | shared evaluation loops with sanity checks (budget, pixel range) for all attack types |
| `corruptions.py` | evaluation on CIFAR-10-C (15 corruptions × 5 severities) |
| `gallery.py` | visual gallery of one image attacked across a hyperparameter sweep |
| `plots*.py`, `specs.py` | figures and tables built from result CSV files |

New attacks only need to implement `perturb(x, y) -> x_adv` (`attacks/base.py`); evaluation and logging work automatically.

### Modifications of solo-learn

* `main_pretrain.py`, `solo/data/pretrain_dataloader.py` – optional `data.subset_file` / `data.subset_size`: training on the first *n* indices of a fixed permutation of the dataset (nested subsets for data-quantity experiments).
* `solo/utils/checkpointer.py` – the final model state is also saved at the end of training if the last epoch was not saved already.

## What can be studied with this code

* **Feature-space analysis** – effective rank, singular value spectrum, redundancy and dead dimensions of any supported SSL encoder, together with k-NN and linear accuracy.
* **Compression** – PCA and MLP reduction of the feature vector, knowledge distillation from ResNet-50 to ResNet-18 with or without labels (CE, KL on logits, MSE on feature maps, in any combination).
* **Effect of input resolution and training-set size** – evaluation at different input sizes and SSL training on nested subsets of STL-10.
* **Adversarial robustness** – FGSM, PGD, DeepFool and C&W against a frozen encoder with a linear head, minimal perturbation norms, accuracy vs. budget curves.
* **Robustness of the representation itself** – label-free attacks on the feature vector and on its leading / trailing SVD directions.
* **Natural corruptions** – accuracy on CIFAR-10-C.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/KacperiuszKnutter/SSL_Methods_vs_Adversarial.git
   cd SSL_Methods_vs_Adversarial
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r project/reqiurements.txt
   ```

## Usage

All commands are run from the repository root.

**Datasets**
```bash
python -m project.fetch_data_set
```

**Benchmark of a model** (feature analysis, k-NN, linear probe, UMAP):
```bash
python -m project.main --b --config project/configs/benchmark/dino-resnet50-imagenet1k-to-cifar10.yaml
```
Configs in `kd_v2/` and `stl_subsets/` point to local checkpoints that are not part of the repository – set `checkpoint.path` to your own file.

**Attacking a model**
```python
import torch
from project.src.robustness.model_zoo import RobustClassifier
from project.src.robustness.attacks import PGD, DeepFool

clf = RobustClassifier(encoder, head).eval()     # any frozen encoder + linear head
x_adv = PGD(clf, eps=8 / 255, steps=20).perturb(x, y)   # x in [0, 1]
x_min = DeepFool(clf).perturb(x, y)                     # minimal L2 perturbation
```
Ready-made evaluation loops (accuracy under attack, perturbation norms, feature metrics) are in `project/src/robustness/evaluator.py`.

**Tests**
```bash
python -m pytest project/tests -q
```

Outputs (reports, embeddings, figures) are written to `project/models_out/`, which is ignored by git.
