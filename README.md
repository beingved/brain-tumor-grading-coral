# Brain tumor grading with CORAL ordinal regression

Classifies glioma MRI slices as **low grade (LGG)** or **high grade (HGG)** using an ImageNet-pretrained
**ConvNeXt-V2** backbone and a **CORAL** ordinal head, trained on the **BraTS 2020** dataset.

> Ongoing research project. Results are from my own training runs and are not clinically validated.
> This is not a diagnostic tool.

## Why ordinal regression?

Tumor grades have a natural order, and confusing low grade with high grade is not the same kind of mistake as
confusing two unrelated classes. CORAL (Cao, Mirjalili & Raschka, 2020) turns K ordered classes into K−1
binary "is the grade above k?" tasks that share one set of weights, so predictions are always rank-consistent.
The current version uses two grades (LGG/HGG), the labels BraTS 2020 provides. The same head extends to finer
grades without changing the architecture.

## Pipeline

| Step | Script | What it does |
|---|---|---|
| 1 | `scripts/process_brats.py` | Reads each patient's T1-contrast-enhanced (T1ce) volume, keeps the middle 30% of axial slices, drops near-empty slices, min-max normalises and saves JPEGs |
| 2 | `scripts/organize_by_grade.py` | Sorts slices into `LGG/` and `HGG/` using BraTS's `name_mapping.csv` |
| 3 | `scripts/split_data.py` | **Patient-level** 75 / 15 / 10 train / val / test split, so no patient's slices appear in two splits (prevents leakage) |
| 4 | `train.py` | Trains ConvNeXt-V2 + CORAL with AdamW, cosine schedule, mixed precision and gradient accumulation; keeps the checkpoint with the best validation QWK |

**Handling a small, imbalanced dataset**

- HGG slices outnumber LGG, so training batches are drawn with a weighted sampler (inverse class frequency).
- Anatomy-safe augmentation: horizontal flips, ±15° rotation, small shifts and mild intensity jitter.
- Dropout of 0.5 before the head and weight decay of 0.1 against overfitting.
- Fits on a 4 GB GPU: micro-batches of 8 with 4-step gradient accumulation (effective batch 32) and mixed precision.

## Results

| Metric | Value |
|---|---|
| Slices | 17,000+ (BraTS 2020 training set, T1ce) |
| Accuracy | ~91% |
| Quadratic weighted kappa (QWK) | 0.72 |

QWK measures agreement beyond chance and penalises predictions that are further from the true grade more heavily.

## Run it

```bash
pip install -r requirements.txt
# 1. Download BraTS 2020 training data (registration required) and extract it to ./archive/
python scripts/process_brats.py
python scripts/organize_by_grade.py
python scripts/split_data.py
python src/dataset.py      # sanity check: class balance and normalisation
python train.py
```

The BraTS data and trained weights are **not included**: the data is distributed by its owners under its own terms,
and the weights are too large for git.

## In progress

- Grad-CAM heatmaps to check that the model attends to the tumor region rather than shortcuts
- Using all four MRI sequences (T1, T1ce, T2, FLAIR) as input channels
- Patient-level evaluation (aggregating slice predictions per patient)

## Project layout

```
src/model.py        ConvNeXt-V2 backbone + CORAL ordinal head
src/dataset.py      dataset, augmentation, weighted sampling, data-loader sanity check
train.py            training loop with validation accuracy and QWK
scripts/            BraTS preprocessing, grade sorting, patient-level split, slice viewer
```

## References

- W. Cao, V. Mirjalili, S. Raschka. *Rank consistent ordinal regression for neural networks with application to age estimation.* Pattern Recognition Letters, 2020.
- S. Woo et al. *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders.* CVPR 2023.
- BraTS 2020: B. Menze et al., IEEE TMI 2015; S. Bakas et al., Scientific Data 2017; S. Bakas et al., arXiv:1811.02629.

Author: **Vedansh Parashar** · [LinkedIn](https://linkedin.com/in/vedansh-parashar-93a6652a9)
