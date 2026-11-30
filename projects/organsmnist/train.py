"""OrganSMNIST: train the 4 MONAI models on organsmnist (seed 0).

    uv run python projects/organsmnist/train.py                # everything
    uv run python projects/organsmnist/train.py --models unet
"""
from pathlib import Path

from medmnist_core.train import main

FLAG = "organsmnist"
EPOCHS = 100  # 13,932 training images

if __name__ == "__main__":
    main(FLAG, EPOCHS, Path(__file__).parent)
