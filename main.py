import numpy as np
import torch

from dataset import generate_dataset
from model import ArtModel, train_model


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    images, features = generate_dataset(
        folder_path="dataset",
        size=64
    )

    print("Images:", images.shape)
    print("Features:", features.shape)

    model = ArtModel()

    model = train_model(
        model, images, features, epochs=800
    )

    torch.save(model.state_dict(), "models/full_800_rotation.pth")


if __name__ == "__main__":
    main()