import numpy as np
import torch
import matplotlib.pyplot as plt
import os

from model import ArtModel
from dataset import CLASSES
from quantum import quantum_circuit, N_QUBITS, N_LAYERS


def generate_images():
    model = ArtModel()

    model.load_state_dict(
        torch.load("models/full_800.pth", map_location="cpu",
                   weights_only=True)
    )

    model.eval()

    print("Available fruits:", ", ".join(CLASSES))

    prompt = input("Ce fruct doresti? ").strip().lower()

    if prompt not in CLASSES:
        print("Fruct necunoscut!")
        return

    num_images = int(input("Cate imagini doresti? "))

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

            features = np.concatenate([features, label])

            inputs = torch.tensor(
                features, dtype=torch.float32
            ).unsqueeze(0)

            image = model(inputs)
            image = image[0].permute(1, 2, 0).numpy()

            plt.imsave(f"{folder}/image_{i}.png", image)

            print(f"Generated {prompt} {i + 1}/{num_images}")


if __name__ == "__main__":
    generate_images()