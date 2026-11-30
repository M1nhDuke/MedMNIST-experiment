# TissueMNIST

We use the BBBC051, available from the Broad Bioimage Benchmark Collection. The dataset contains 236,386 human kidney cortex cells, segmented from 3 reference tissue specimens and organized into 8 categories. We split the source dataset with a ratio of 7:1:2 into training, validation and test set. Each gray-scale image is 32×32×7 pixels, where 7 denotes 7 slices. We take maximum values across the slices and resize them into 28×28 gray-scale images.

| | |
|---|---|
| Modality | Kidney cortex microscope |
| Task | multi-class (8 classes) |
| Input | 28×28, 1 channel |
| Train / val / test | 165,466 / 23,640 / 47,280 |
| Epochs | 30 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.926** | 0.673 | 11.17 M | 17.0 min | 7 |
| EfficientNet-B0 | 0.886 | 0.593 | 4.02 M | 26.1 min | 30 |
| ViT | 0.895 | 0.615 | 2.68 M | 11.4 min | 17 |
| U-Net (ours) | 0.918 | 0.643 | 2.40 M | 11.3 min | 4 |

## Run

From the repo root:

```bash
uv run python projects/tissuemnist/train.py                # all 4 models, seed 0
uv run python projects/tissuemnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
