"""AdrenalMNIST3D: train the 5 MONAI models on adrenalmnist3d with 3 seeds.

    uv run python projects/adrenalmnist3d/train.py                # everything
    uv run python projects/adrenalmnist3d/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "adrenalmnist3d"
EPOCHS = 100  # 1,188 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
