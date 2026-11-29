"""DermaMNIST: train the 4 MONAI models on dermamnist with 3 seeds.

    uv run python projects/dermamnist/train.py                # everything
    uv run python projects/dermamnist/train.py --models unet --seeds 0
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "dermamnist"
EPOCHS = 100  # 7,007 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
