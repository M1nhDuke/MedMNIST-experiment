# RetinaMNIST

The RetinaMNIST is based on the DeepDRiD challenge, which provides a dataset of 1,600 retina fundus images. The task is ordinal regression for 5-level grading of diabetic retinopathy severity. We split the source training set with a ratio of 9:1 into training and validation set, and use the source validation set as the test set. The source images of 3×1,736×1,824 are center-cropped and resized into 3×28×28.

| | |
|---|---|
| Modality | Fundus camera |
| Task | ordinal-regression (5 classes) |
| Input | 28×28, 3 channels |
| Train / val / test | 1,080 / 120 / 400 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | 0.746 | 0.530 | 11.17 M | 0.4 min | 5 |
| EfficientNet-B0 | 0.720 | 0.435 | 4.01 M | 0.6 min | 58 |
| ViT | 0.713 | 0.510 | 2.69 M | 0.2 min | 24 |
| U-Net (ours) | **0.750** | 0.540 | 2.40 M | 0.3 min | 8 |

## Run

From the repo root:

```bash
uv run python projects/retinamnist/train.py                # all 4 models, seed 0
uv run python projects/retinamnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
