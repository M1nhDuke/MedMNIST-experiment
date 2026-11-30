# BreastMNIST

The BreastMNIST is based on a dataset of 780 breast ultrasound images. It is categorized into 3 classes: normal, benign, and malignant. As we use low-resolution images, we simplify the task into binary classification by combining normal and benign as positive and classifying them against malignant as negative. We split the source dataset with a ratio of 7:1:2 into training, validation and test set. The source images of 1×500×500 are resized into 1×28×28.

| | |
|---|---|
| Modality | Breast ultrasound |
| Task | binary-class (2 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 546 / 78 / 156 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | 0.864 | 0.833 | 11.17 M | 0.2 min | 17 |
| EfficientNet-B0 | 0.622 | 0.731 | 4.01 M | 0.5 min | 97 |
| ViT | 0.767 | 0.737 | 2.68 M | 0.2 min | 74 |
| U-Net (ours) | **0.870** | 0.840 | 2.40 M | 0.2 min | 26 |

## Run

From the repo root:

```bash
uv run python projects/breastmnist/train.py                # all 4 models, seed 0
uv run python projects/breastmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
