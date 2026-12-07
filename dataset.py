import numpy as np
import matplotlib.pyplot as plt
from quantum import quantum_circuit
import os
from PIL import Image

from quantum import quantum_circuit, N_QUBITS, N_LAYERS

CLASSES = ["orange", "apple", "cactus_fruit", "strawberry"]


def generate_dataset(folder_path="dataset", size=64):
    images = []
    features_list = []

    for idx, fruit in enumerate(CLASSES):

        path = os.path.join(folder_path, fruit)

        # One-hot encoding
        label = np.zeros(len(CLASSES))
        label[idx] = 1

        count = 0

        for filename in sorted(os.listdir(path)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):

                image_path = os.path.join(path, filename)

                with Image.open(image_path) as img:
                    image = img.convert('RGB')
                    image = image.resize((size, size))
                    image = np.array(image, dtype=np.float32) / 255.0

                params = np.random.uniform(
                    0, np.pi, (N_LAYERS, N_QUBITS, 2)
                )

                features = np.array(quantum_circuit(params))

                # 16 quantum features + 4 class features
                features = np.concatenate([features, label])

                images.append(image)
                features_list.append(features)

                count += 1

        print(f"{fruit}: {count} imagini")

    return np.array(images), np.array(features_list)
if __name__ == "__main__":
    images, features = generate_dataset()

    print(images.shape)
    print(features.shape)

    plt.imshow(images[0])
    plt.axis("off")
    plt.show()