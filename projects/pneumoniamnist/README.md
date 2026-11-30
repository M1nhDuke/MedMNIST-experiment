# PneumoniaMNIST

The PneumoniaMNIST is based on a prior dataset of 5,856 pediatric chest X-Ray images. The task is binary-class classification of pneumonia against normal. We split the source training set with a ratio of 9:1 into training and validation set and use its source validation set as the test set. The source images are gray-scale, and their sizes are (384−2,916)×(127−2,713). We center-crop the images and resize them into 1×28×28.

| | |
|---|---|
| Modality | Chest X-ray |
| Task | binary-class (2 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 4,708 / 524 / 624 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.938** | 0.869 | 11.17 M | 1.6 min | 19 |
| EfficientNet-B0 | 0.931 | 0.843 | 4.01 M | 2.5 min | 49 |
| ViT | 0.912 | 0.821 | 2.68 M | 1.2 min | 21 |
| U-Net (ours) | **0.938** | 0.878 | 2.40 M | 1.1 min | 20 |

## Run

From the repo root:

```bash
uv run python projects/pneumoniamnist/train.py                # all 4 models, seed 0
uv run python projects/pneumoniamnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
