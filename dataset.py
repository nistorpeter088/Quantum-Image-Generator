import numpy as np
import os
from PIL import Image
from quantum import quantum_circuit, N_QUBITS, N_LAYERS

CLASSES = ["orange", "apple", "cactus_fruit", "strawberry"]

ROTATIONS = {
    "apple": {
        "normal": (0, 3, 328),
        "r": (1, 3, 328)
    },
    "orange": {
        "normal": (0, 3, 311),
        "r": (1, 3, 328)
    },
    "strawberry": {
        "normal": (0, 3, 328),
        "r": (1, 3, 328)
    },
    "cactus_fruit": {
        "r0": (0, 3, 308),
        "r1": (1, 3, 308),
        "r2": (2, 3, 308)
    }
}


def angle_features(angle, rotation):
    rotation_label = np.zeros(3)
    rotation_label[rotation] = 1

    return np.concatenate([
        [np.sin(angle), np.cos(angle)],
        rotation_label
    ])


def rotation_features(filename, fruit):
    parts = filename.split("_")

    if parts[0].startswith("r"):
        series = parts[0]
        frame = int(parts[1])
    else:
        series = "normal"
        frame = int(parts[0])

    rotation, start, period = ROTATIONS[fruit][series]

    angle = 2 * np.pi * (frame - start) / period

    return angle_features(angle, rotation)


def generate_dataset(folder_path="dataset", size=64):
    images = []
    features_list = []

    for idx, fruit in enumerate(CLASSES):

        path = os.path.join(folder_path, fruit)

        label = np.zeros(len(CLASSES))
        label[idx] = 1

        count = 0

        for filename in sorted(os.listdir(path)):
            if not filename.lower().endswith(
                ('.jpg', '.jpeg', '.png', '.bmp')
            ):
                continue

            image_path = os.path.join(path, filename)

            with Image.open(image_path) as img:
                image = img.convert("RGB")
                image = image.resize((size, size))
                image = np.array(
                    image, dtype=np.float32
                ) / 255.0

            params = np.random.uniform(
                0, np.pi, (N_LAYERS, N_QUBITS, 2)
            )

            features = np.array(quantum_circuit(params))

            features = np.concatenate([
                features,
                label,
                rotation_features(filename, fruit)
            ])

            images.append(image)
            features_list.append(features)

            count += 1

        print(f"{fruit}: {count} imagini")

    return np.array(images), np.array(features_list)