# PathMNIST

The PathMNIST is based on a prior study for predicting survival from colorectal cancer histology slides, providing a dataset (NCT-CRC-HE-100K) of 100,000 non-overlapping image patches from hematoxylin & eosin stained histological images, and a test dataset (CRC-VAL-HE-7K) of 7,180 image patches from a different clinical center. The dataset is comprised of 9 types of tissues, resulting in a multi-class classification task. We resize the source images of 3×224×224 into 3×28×28, and split NCT-CRC-HE-100K into training and validation set with a ratio of 9:1. The CRC-VAL-HE-7K is treated as the test set.

| | |
|---|---|
| Modality | Colon pathology |
| Task | multi-class (9 classes) |
| Input | 28×28, 3 channels |
| Train / val / test | 89,996 / 10,004 / 7,180 |
| Epochs | 30 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | 0.982 | 0.905 | 11.17 M | 9.3 min | 17 |
| EfficientNet-B0 | 0.975 | 0.832 | 4.02 M | 14.1 min | 30 |
| ViT | 0.965 | 0.780 | 2.69 M | 6.2 min | 24 |
| U-Net (ours) | **0.989** | 0.884 | 2.40 M | 6.2 min | 21 |

## Run

From the repo root:

```bash
uv run python projects/pathmnist/train.py                # all 4 models, seed 0
uv run python projects/pathmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
