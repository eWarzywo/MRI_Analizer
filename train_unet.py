import os
import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

DATA_DIR = "data"
BATCH_SIZE = 32
EPOCHS = 12
LR = 1e-3

# Wybór urządzenia (Apple Silicon M4 MPS -> CUDA -> CPU)
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
print(f"Używane urządzenie do treningu: {device}")


# 1. Dataset wczytujący przekroje MRI (kanał 3 = FLAIR)
class BraTSDataset(Dataset):
    def __init__(self, df_subset, data_dir):
        self.paths = [
            os.path.join(data_dir, f"volume_{row.volume}_slice_{row.slice}.h5")
            for row in df_subset.itertuples()
        ]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with h5py.File(self.paths[idx], "r") as f:
            # Kanał 3 = FLAIR -> kształt (1, 240, 240)
            img = f["image"][:, :, 3].astype(np.float32)
            # Binarna maska całego guza -> kształt (1, 240, 240)
            mask = (np.sum(f["mask"][:], axis=-1) > 0).astype(np.float32)

        return torch.from_numpy(img).unsqueeze(0), torch.from_numpy(mask).unsqueeze(0)


# 2. Lekka architektura 2D U-Net (zoptymalizowana pod szybką inferencję CPU/ONNX)
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class LightUNet(nn.Module):
    def __init__(self, base_c=32):
        super().__init__()
        self.enc1 = DoubleConv(1, base_c)
        self.enc2 = DoubleConv(base_c, base_c * 2)
        self.enc3 = DoubleConv(base_c * 2, base_c * 4)
        self.bottleneck = DoubleConv(base_c * 4, base_c * 8)

        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base_c * 8, base_c * 4, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(base_c * 8, base_c * 4)

        self.up2 = nn.ConvTranspose2d(base_c * 4, base_c * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base_c * 4, base_c * 2)

        self.up1 = nn.ConvTranspose2d(base_c * 2, base_c, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base_c * 2, base_c)

        self.out_conv = nn.Conv2d(base_c, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1)


# 3. Funkcja straty BCE + Dice Loss oraz metryka Dice Score
def dice_coeff(logits, targets, eps=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return ((2.0 * inter + eps) / (union + eps)).mean()


def bce_dice_loss(logits, targets, eps=1e-6):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice_loss = 1.0 - ((2.0 * inter + eps) / (union + eps)).mean()
    return 0.5 * bce + 0.5 * dice_loss


if __name__ == "__main__":
    df = pd.read_csv(os.path.join(DATA_DIR, "meta_data.csv"))

    # Bierzemy wszystkie klatki z guzem + 20% losowych klatek bez guza (żeby nie uczyć na pustych czarnych ramkach)
    pos_df = df[df["target"] == 1]
    neg_df = df[df["target"] == 0].sample(frac=0.15, random_state=42)
    balanced_df = pd.concat([pos_df, neg_df]).reset_index(drop=True)

    # Podział po pacjentach (volume):
    # volume == 1 zostawiamy jako czysty zbiór testowy do C++!
    # volume 2..310 -> trening, volume 311..369 -> walidacja
    train_df = balanced_df[(balanced_df["volume"] >= 2) & (balanced_df["volume"] <= 310)]
    val_df = balanced_df[balanced_df["volume"] > 310]

    print(f"Klatki treningowe: {len(train_df)}, Klatki walidacyjne: {len(val_df)}")

    train_loader = DataLoader(BraTSDataset(train_df, DATA_DIR), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(BraTSDataset(val_df, DATA_DIR), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = LightUNet(base_c=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_dice = 0.0
    os.makedirs("models", exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for imgs, masks in tqdm(train_loader, desc=f"Epoka {epoch}/{EPOCHS} [Train]"):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = bce_dice_loss(out, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                out = model(imgs)
                val_dice += dice_coeff(out, masks).item()

        train_loss /= len(train_loader)
        val_dice /= len(val_loader)
        scheduler.step()
        print(f"--> Epoka {epoch}: Loss = {train_loss:.4f} | Val Dice Score = {val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), "models/best_unet.pth")

    # 4. Eksport najlepszego modelu do ONNX (na CPU, z dynamicznym batchem)
    print(f"\nNajlepszy Val Dice Score: {best_dice:.4f}. Eksportowanie do ONNX...")
    model.load_state_dict(torch.load("models/best_unet.pth", map_location="cpu"))
    model.to("cpu").eval()

    dummy_input = torch.randn(1, 1, 240, 240, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        "models/unet_mri.onnx",
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    print("Gotowe! Zapisano models/unet_mri.onnx")