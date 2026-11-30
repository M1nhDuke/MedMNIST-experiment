# DermaMNIST

The DermaMNIST is based on the HAM10000, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. The dataset consists of 10,015 dermatoscopic images categorized as 7 different diseases, formulized as a multi-class classification task. We split the images into training, validation and test set with a ratio of 7:1:2. The source images of 3×600×450 are resized into 3×28×28.

| | |
|---|---|
| Modality | Dermatoscope |
| Task | multi-class (7 classes) |
| Input | 28×28, 3 channels |
| Train / val / test | 7,007 / 1,003 / 2,005 |
| Epochs | 100 |
| License | CC BY-NC 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.921** | 0.764 | 11.17 M | 2.6 min | 9 |
| EfficientNet-B0 | 0.862 | 0.706 | 4.02 M | 4.2 min | 17 |
| ViT | 0.908 | 0.741 | 2.69 M | 2.1 min | 25 |
| U-Net (ours) | 0.905 | 0.728 | 2.40 M | 1.8 min | 12 |

## Run

From the repo root:

```bash
uv run python projects/dermamnist/train.py                # all 4 models, seed 0
uv run python projects/dermamnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
