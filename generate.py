import numpy as np
import torch
import matplotlib.pyplot as plt
import os

from model import ArtModel
from dataset import CLASSES, ROTATIONS, angle_features
from quantum import quantum_circuit, N_QUBITS, N_LAYERS


def generate_images():
    model = ArtModel()

    model.load_state_dict(
        torch.load(
            "models/full_800_rotation.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    print("Available fruits:", ", ".join(CLASSES))

    prompt = input("Ce fruct doresti? ").strip().lower()

    if prompt not in CLASSES:
        print("Fruct necunoscut!")
        return

    num_images = int(input("Cate imagini? "))

    degrees = float(input("Unghiul dorit (0-360): "))
    angle = np.deg2rad(degrees % 360)

    max_rotation = len(ROTATIONS[prompt]) - 1

    rotation = int(input(
        f"Seria de rotatie (0-{max_rotation}): "
    ))

    if not 0 <= rotation <= max_rotation:
        print("Serie invalida!")
        return

    label = np.zeros(len(CLASSES))
    label[CLASSES.index(prompt)] = 1

    folder = os.path.join("generated", prompt)
    os.makedirs(folder, exist_ok=True)

    with torch.no_grad():
        for i in range(num_images):

            params = np.random.uniform(
                0, np.pi, (N_LAYERS, N_QUBITS, 2)
            )

            features = np.array(quantum_circuit(params))

            features = np.concatenate([
                features,
                label,
                angle_features(angle, rotation)
            ])

            inputs = torch.tensor(
                features, dtype=torch.float32
            ).unsqueeze(0)

            image = model(inputs)
            image = image[0].permute(1, 2, 0).numpy()

            plt.imsave(
                f"{folder}/image_{degrees}_{rotation}_{i}.png",
                image
            )


if __name__ == "__main__":
    generate_images()