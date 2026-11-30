# OCTMNIST

The OCTMNIST is based on a prior dataset of 109,309 valid optical coherence tomography (OCT) images for retinal diseases. The dataset is comprised of 4 diagnosis categories, leading to a multi-class classification task. We split the source training set with a ratio of 9:1 into training and validation set, and use its source validation set as the test set. The source images are gray-scale, and their sizes are (384−1,536)×(277−512). We center-crop the images and resize them into 1×28×28.

| | |
|---|---|
| Modality | Retinal OCT |
| Task | multi-class (4 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 97,477 / 10,832 / 1,000 |
| Epochs | 30 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.957** | 0.766 | 11.17 M | 10.2 min | 18 |
| EfficientNet-B0 | 0.947 | 0.704 | 4.01 M | 23.0 min | 30 |
| ViT | 0.904 | 0.632 | 2.68 M | 7.3 min | 23 |
| U-Net (ours) | 0.948 | 0.755 | 2.40 M | 7.9 min | 18 |

## Run

From the repo root:

```bash
uv run python projects/octmnist/train.py                # all 4 models, seed 0
uv run python projects/octmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
