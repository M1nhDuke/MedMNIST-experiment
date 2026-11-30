"""OrganMNIST3D: train the 4 MONAI models on organmnist3d (seed 0).

    uv run python projects/organmnist3d/train.py                # everything
    uv run python projects/organmnist3d/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "organmnist3d"
EPOCHS = 100  # 971 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
