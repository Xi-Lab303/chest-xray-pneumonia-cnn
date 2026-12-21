# Three-epoch pilot results

This is an educational run, not clinical validation. The public dataset's test folder was explored in the earlier notebook. This rerun does not make it an independent holdout. Patient-level separation could not be verified.

## Run and split

The pilot used the canonical outer `chest_xray/` tree of [Kaggle version 2](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia), with 5,856 images. The 16 images in the supplied `val/` folder were not used. We removed 32 exact decoded grayscale duplicates (26 within the supplied training fold and six within the supplied test fold), then made a seeded, class-stratified image-level validation split from the deduplicated training fold. Exact pixel matches are not a check for near duplicates or patient identity.

| Partition | NORMAL | PNEUMONIA | Total |
|---|---:|---:|---:|
| Train | 1,072 | 3,080 | 4,152 |
| Validation | 268 | 770 | 1,038 |
| Exploratory test | 231 | 387 | 618 |

Exact pilot command (see [README](README.md) for installing dependencies and locating the dataset):

```bash
python run.py --data /path/to/chest_xray --output ./pilot-results --epochs 3 --threads 7
```

Checkpoint: epoch 3 of 3, chosen by validation ROC-AUC. The decision threshold of **0.40** was selected on validation scores only, by highest specificity among candidates from 0.30 to 0.90 in 0.05 increments with sensitivity of at least 90% and nonzero specificity, with sensitivity and then the higher threshold as tie-breakers. The 90% target is a project constraint, not a medical standard. This pilot met the validation constraint and used no fallback threshold.

## Confusion matrix and metrics

`PNEUMONIA` is the positive class. Rows are actual labels; columns are predicted labels. On the exploratory test partition:

| Actual ↓ / predicted → | NORMAL | PNEUMONIA |
|---|---:|---:|
| NORMAL | 91 | 140 |
| PNEUMONIA | 22 | 365 |

At that threshold the model correctly classified 365 pneumonia-labelled images and missed 22; it correctly classified 91 normal images and falsely flagged 140. The sensitivity constraint guided **validation** selection; it is not a guarantee of sensitivity on another split.

| Partition | Sensitivity | Specificity | Precision | Accuracy | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 90.8% | 84.0% | 94.2% | 89.0% | 0.949 | 0.982 |
| Exploratory test | 94.3% | 39.4% | 72.3% | 73.8% | 0.872 | 0.928 |

The denominators are images, not confirmed unique patients. These figures are not directly comparable to the prior notebook, because this run uses deduplication, a different validation split, and a three-epoch budget. The [machine-readable summary](pilot-metrics.json) contains aggregate statistics only; images, weights, credentials, and row-level predictions are not included.
