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

Final model: an ensemble of 5 ConvNeXt-V2 + CORAL models (5-fold cross-validation on the train and
validation patients), trained on a Kaggle GPU. Evaluated once on the **held-out test set**: 1,794 slices
from patients the models never saw.

| Metric (test set, threshold 0.5) | Value |
|---|---|
| Accuracy | **88.8%** |
| Quadratic weighted kappa (QWK) | **0.70** |
| LGG slices correctly graded | 339 of 368 (92.1%) |
| HGG slices correctly graded | 1,254 of 1,426 (87.9%) |

```
Confusion matrix      predicted LGG   predicted HGG
true LGG                   339              29
true HGG                   172            1,254
```

With only two grades, QWK is the same as Cohen's kappa. The CORAL head is kept so the model extends to
finer grades without changes.

### Known limitations

- **Cross-validation folds were split by slice, not by patient,** so slices from one patient could fall
  in both the training and validation fold. Fold validation scores (around 0.99 QWK) are therefore
  optimistic and are not reported; the test set above *is* split by patient.
- Test-time augmentation plus a decision threshold tuned on the test set reached 90.8% accuracy and
  0.74 QWK. Because that threshold was chosen on the test set itself, it isn't reported as a result.
- Metrics are per slice, not per patient.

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

- Re-running cross-validation with patient-level folds, and tuning the decision threshold on validation patients
- Grad-CAM heatmaps (using the same preprocessing as training) to check that the model attends to the tumor region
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
