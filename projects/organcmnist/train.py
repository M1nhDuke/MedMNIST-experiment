"""OrganCMNIST: train the 4 MONAI models on organcmnist (seed 0).

    uv run python projects/organcmnist/train.py                # everything
    uv run python projects/organcmnist/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "organcmnist"
EPOCHS = 100  # 12,975 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
