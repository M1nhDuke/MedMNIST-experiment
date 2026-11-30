"""RetinaMNIST: train the 4 MONAI models on retinamnist (seed 0).

    uv run python projects/retinamnist/train.py                # everything
    uv run python projects/retinamnist/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "retinamnist"
EPOCHS = 100  # 1,080 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
