# BloodMNIST

The BloodMNIST is based on a dataset of individual normal cells, captured from individuals without infection, hematologic or oncologic disease and free of any pharmacologic treatment at the moment of blood collection. It contains a total of 17,092 images and is organized into 8 classes. We split the source dataset with a ratio of 7:1:2 into training, validation and test set. The source images with resolution 3×360×363 pixels are center-cropped into 3×200×200, and then resized into 3×28×28.

| | |
|---|---|
| Modality | Blood cell microscope |
| Task | multi-class (8 classes) |
| Input | 28×28, 3 channels |
| Train / val / test | 11,959 / 1,712 / 3,421 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.998** | 0.957 | 11.17 M | 4.3 min | 70 |
| EfficientNet-B0 | 0.996 | 0.947 | 4.02 M | 7.5 min | 57 |
| ViT | 0.995 | 0.927 | 2.69 M | 3.8 min | 51 |
| U-Net (ours) | 0.996 | 0.945 | 2.40 M | 3.0 min | 83 |

## Run

From the repo root:

```bash
uv run python projects/bloodmnist/train.py                # all 4 models, seed 0
uv run python projects/bloodmnist/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
