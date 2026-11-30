"""BreastMNIST: train the 4 MONAI models on breastmnist (seed 0).

    uv run python projects/breastmnist/train.py                # everything
    uv run python projects/breastmnist/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "breastmnist"
EPOCHS = 100  # 546 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
