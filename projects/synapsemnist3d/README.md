# SynapseMNIST3D

The SynapseMNIST3D is a new 3D volume dataset to classify whether a synapse is excitatory or inhibitory. It uses a 3D image volume of an adult rat acquired by a multi-beam scanning electron microscope. The original data is of the size 100×100×100um^3 and the resolution 8×8×30nm^3, where a (30um)^3 sub-volume was used in the MitoEM dataset with dense 3D mitochondria instance segmentation labels. Three neuroscience experts segment a pyramidal neuron within the whole volume and proofread all the synapses on this neuron with excitatory/inhibitory labels. For each labeled synaptic location, we crop a 3D volume of 1024×1024×1024nm^3 and resize it into 28×28×28 voxels. Finally, the dataset is randomly split with a ratio of 7:1:2 into training, validation and test set.

| | |
|---|---|
| Modality | Electron microscope |
| Task | binary-class (2 classes) |
| Input | 28×28×28, 1 channel |
| Train / val / test | 1,230 / 177 / 352 |
| Epochs | 100 |
| License | CC BY 4.0 |

## Results (test set, seed 0)

| Model | AUC | ACC | Params | Train time / run | Best epoch |
|---|---|---|---|---|---|
| ResNet18 | **0.763** | 0.673 | 33.14 M | 10.6 min | 36 |
| EfficientNet-B0 | 0.726 | 0.761 | 4.69 M | 15.5 min | 85 |
| ViT | 0.676 | 0.730 | 2.75 M | 2.7 min | 6 |
| U-Net (ours) | 0.721 | 0.588 | 7.07 M | 6.7 min | 9 |

## Run

From the repo root:

```bash
uv run python projects/synapsemnist3d/train.py                # all 4 models, seed 0
uv run python projects/synapsemnist3d/train.py --models vit
```

Each run writes `results/<model>_seed<k>/metrics.json` and `curves.csv` (per-epoch loss and validation AUC/ACC). Finished runs are skipped on re-run. Shared code lives in [`medmnist_core`](../../medmnist_core); the cross-dataset comparison is in the [report](../../report/report.pdf).
