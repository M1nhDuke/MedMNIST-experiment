"""PneumoniaMNIST: train the 4 MONAI models on pneumoniamnist (seed 0).

    uv run python projects/pneumoniamnist/train.py                # everything
    uv run python projects/pneumoniamnist/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "pneumoniamnist"
EPOCHS = 100  # 4,708 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
