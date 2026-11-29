"""OrganAMNIST: train the 4 MONAI models on organamnist with 3 seeds.

    uv run python projects/organamnist/train.py                # everything
    uv run python projects/organamnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "organamnist"
EPOCHS = 100  # 34,561 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
