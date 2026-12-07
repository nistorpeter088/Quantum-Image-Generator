import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from quantum import N_QUBITS
from dataset import CLASSES


class ArtModel(nn.Module):
    def __init__(self):
        super().__init__()

        input_dim = 2 ** N_QUBITS + len(CLASSES) + 5

        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256 * 4 * 4),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(256, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            # 8x8 -> 16x16
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            # 16x16 -> 32x32
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            # 32x32 -> 64x64
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2),

            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.reshape(-1, 256, 4, 4)
        return self.decoder(x)


def edge_loss(pred, target):
    dx_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_target = target[:, :, :, 1:] - target[:, :, :, :-1]

    dy_pred = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_target = target[:, :, 1:, :] - target[:, :, :-1, :]

    return (
        torch.abs(dx_pred - dx_target).mean() +
        torch.abs(dy_pred - dy_target).mean()
    )


def train_model(model, images, features, epochs=100):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    model = model.to(device)

    features = torch.tensor(
        features, dtype=torch.float32
    )

    images = torch.tensor(
        images, dtype=torch.float32
    )

    # NHWC -> NCHW
    images = images.permute(0, 3, 1, 2)

    dataset = TensorDataset(features, images)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=1e-5
    )

    criterion_l1 = nn.L1Loss()
    criterion_mse = nn.MSELoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=20,
        threshold=1e-4,
        min_lr=1e-6
    )

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            predictions = model(x)

            loss = (
                0.7 * criterion_l1(predictions, y) +
                0.3 * criterion_mse(predictions, y) +
                0.2 * edge_loss(predictions, y)
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(x)

        avg_loss = total_loss / len(dataset)

        scheduler.step(avg_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {avg_loss:.6f}"
        )

    return model