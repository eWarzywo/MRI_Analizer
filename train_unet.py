import os
import re
import csv
import glob
import random
import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


def get_device():
    if torch.cuda.is_available():
        print(f"Używam CUDA: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    try:
        import torch_directml
        dml = torch_directml.device()
        print(f"Używam DirectML: {torch_directml.device_name(0)}")
        return dml
    except ImportError:
        pass
    if torch.backends.mps.is_available():
        print("Używam Apple Silicon MPS")
        return torch.device("mps")
    print("Używam CPU")
    return torch.device("cpu")


def normalize_channel(slice_2d):
    mask = slice_2d > 0
    if np.any(mask):
        vals = slice_2d[mask]
        mean = vals.mean()
        std = vals.std() + 1e-6
        out = np.zeros_like(slice_2d, dtype=np.float32)
        out[mask] = (vals - mean) / std
        return out
    return np.zeros_like(slice_2d, dtype=np.float32)


class BraTS25DDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment

    def __len__(self):
        return len(self.samples)

    def _load_4ch(self, path):
        with h5py.File(path, "r") as f:
            img = f["image"][:].astype(np.float32)  # (240, 240, 4)
        chans = [normalize_channel(img[:, :, c]) for c in range(4)]
        return np.stack(chans, axis=0)  # (4, 240, 240)

    def __getitem__(self, idx):
        p_prev, p_curr, p_next = self.samples[idx]

        x_prev = self._load_4ch(p_prev)
        x_curr = self._load_4ch(p_curr)
        x_next = self._load_4ch(p_next)

        # Łączymy 3 warstwy po 4 modalności -> tensor (12, 240, 240)
        x = np.concatenate([x_prev, x_curr, x_next], axis=0)

        with h5py.File(p_curr, "r") as f:
            m = f["mask"][:].astype(np.float32)  # (240, 240, 3)

        # 3 hierarchiczne klasy kliniczne: ET, TC, WT
        et = (m[:, :, 2] > 0).astype(np.float32)
        tc = ((m[:, :, 0] > 0) | (m[:, :, 2] > 0)).astype(np.float32)
        wt = ((m[:, :, 0] > 0) | (m[:, :, 1] > 0) | (m[:, :, 2] > 0)).astype(np.float32)
        y = np.stack([et, tc, wt], axis=0)  # (3, 240, 240)

        if self.augment:
            if random.random() < 0.5:
                x = np.flip(x, axis=2).copy()
                y = np.flip(y, axis=2).copy()
            if random.random() < 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=1).copy()
            k = random.randint(0, 3)
            if k > 0:
                x = np.rot90(x, k, axes=(1, 2)).copy()
                y = np.rot90(y, k, axes=(1, 2)).copy()

        return torch.from_numpy(x), torch.from_numpy(y)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm2d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.conv(x) + self.shortcut(x))

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(F_g, F_int, kernel_size=1, bias=False), nn.BatchNorm2d(F_int))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, F_int, kernel_size=1, bias=False), nn.BatchNorm2d(F_int))
        self.psi = nn.Sequential(nn.Conv2d(F_int, 1, kernel_size=1, bias=True), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        psi = self.relu(self.W_g(g) + self.W_x(x))
        psi = self.psi(psi)
        return x * psi

class ResAttUNet25D(nn.Module):
    def __init__(self, in_channels=12, out_channels=3, base_ch=32):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)

        self.enc1 = ResConvBlock(in_channels, base_ch)
        self.enc2 = ResConvBlock(base_ch, base_ch * 2)
        self.enc3 = ResConvBlock(base_ch * 2, base_ch * 4)
        self.enc4 = ResConvBlock(base_ch * 4, base_ch * 8)

        self.bottleneck = ResConvBlock(base_ch * 8, base_ch * 16)

        self.up4 = nn.ConvTranspose2d(base_ch * 16, base_ch * 8, kernel_size=2, stride=2)
        self.att4 = AttentionGate(base_ch * 8, base_ch * 8, base_ch * 4)
        self.dec4 = ResConvBlock(base_ch * 16, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.att3 = AttentionGate(base_ch * 4, base_ch * 4, base_ch * 2)
        self.dec3 = ResConvBlock(base_ch * 8, base_ch * 4)

        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(base_ch * 2, base_ch * 2, base_ch)
        self.dec2 = ResConvBlock(base_ch * 4, base_ch * 2)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.att1 = AttentionGate(base_ch, base_ch, base_ch // 2)
        self.dec1 = ResConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        e4_att = self.att4(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4_att], dim=1))

        d3 = self.up3(d4)
        e3_att = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3_att], dim=1))

        d2 = self.up2(d3)
        e2_att = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2_att], dim=1))

        d1 = self.up1(d2)
        e1_att = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1_att], dim=1))

        return self.head(d1)


class MultiClassDiceBCELoss(nn.Module):
    def __init__(self, weights=(1.3, 1.1, 1.0)):
        super().__init__()
        self.weights = weights

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs_clamped = torch.clamp(probs, 1e-6, 1.0 - 1e-6)
        bce_loss = -(targets * torch.log(probs_clamped) + (1.0 - targets) * torch.log(1.0 - probs_clamped)).mean()

        dice_loss = 0.0
        for c in range(3):
            p = probs[:, c]
            t = targets[:, c]
            inter = (p * t).sum(dim=(1, 2))
            union = p.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
            dice = (2.0 * inter + 1e-5) / (union + 1e-5)
            dice_loss += self.weights[c] * (1.0 - dice.mean())
        return bce_loss + (dice_loss / sum(self.weights))

def build_25d_samples(data_dir="data", empty_keep_ratio=0.15):
    h5_files = glob.glob(os.path.join(data_dir, "**", "*.h5"), recursive=True)
    volumes = {}
    pattern = re.compile(r"volume_(\d+)_slice_(\d+)\.h5$")
    for path in h5_files:
        m = pattern.search(os.path.basename(path))
        if m:
            volumes.setdefault(int(m.group(1)), []).append((int(m.group(2)), path))

    tumor_map = {}
    csv_files = glob.glob(os.path.join(data_dir, "**", "meta_data.csv"), recursive=True)
    if csv_files:
        with open(csv_files[0], "r", encoding="utf-8") as cf:
            reader = csv.DictReader(cf)
            for row in reader:
                fname = os.path.basename(row.get("slice_path", ""))
                if fname:
                    tumor_map[fname] = int(float(row.get("target", 1))) > 0

    sorted_vols = sorted(volumes.keys())
    split_idx = int(len(sorted_vols) * 0.9)
    train_vols = sorted_vols[:split_idx]
    val_vols = sorted_vols[split_idx:]

    def collect(vol_ids, is_train):
        triplets = []
        for vid in vol_ids:
            sl = sorted(volumes[vid], key=lambda x: x[0])
            n = len(sl)
            for i in range(n):
                p_prev = sl[max(0, i - 1)][1]
                p_curr = sl[i][1]
                p_next = sl[min(n - 1, i + 1)][1]
                fname = os.path.basename(p_curr)

                if tumor_map:
                    has_tumor = tumor_map.get(fname, True)
                    if has_tumor or (not is_train and random.random() < 0.25) or (is_train and random.random() < empty_keep_ratio):
                        triplets.append((p_prev, p_curr, p_next))
                else:
                    if 15 <= i <= n - 20:
                        triplets.append((p_prev, p_curr, p_next))
        return triplets

    print("Szybkie indeksowanie trójek 2.5D...")
    train_samples = collect(train_vols, is_train=True)
    val_samples = collect(val_vols, is_train=False)
    return train_samples, val_samples


def main():
    os.makedirs("models", exist_ok=True)
    device = get_device()

    train_samples, val_samples = build_25d_samples("data")
    print(f"Próbki treningowe 2.5D: {len(train_samples)} | Walidacyjne: {len(val_samples)}")

    train_loader = DataLoader(BraTS25DDataset(train_samples, augment=True), batch_size=24, shuffle=True, num_workers=0)
    val_loader = DataLoader(BraTS25DDataset(val_samples, augment=False), batch_size=24, shuffle=False, num_workers=0)

    model = ResAttUNet25D(in_channels=12, out_channels=3, base_ch=32).to(device)
    criterion = MultiClassDiceBCELoss(weights=(1.3, 1.1, 1.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)

    best_val_dice = 0.0
    epochs = 20

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

            if step % 10 == 0 or step == len(train_loader):
                print(f"Epoka [{epoch}/{epochs}] Krok [{step}/{len(train_loader)}] Loss: {loss.item():.4f}", flush=True)

        scheduler.step()

        model.eval()
        dices = np.zeros(3)
        count = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                probs = torch.sigmoid(model(x))
                preds = (probs > 0.5).float()
                for c in range(3):
                    inter = (preds[:, c] * y[:, c]).sum(dim=(1, 2))
                    union = preds[:, c].sum(dim=(1, 2)) + y[:, c].sum(dim=(1, 2))
                    valid = union > 0
                    if valid.any():
                        dices[c] += ((2.0 * inter[valid]) / union[valid]).mean().item()
                count += 1

        dices /= max(1, count)
        mean_dice = dices.mean()
        print(
            f"\nEpoka {epoch:02d}/{epochs} | Train Loss: {train_loss / len(train_loader):.4f} | "
            f"Val Dice -> ET: {dices[0]:.4f}, TC: {dices[1]:.4f}, WT: {dices[2]:.4f} (Średnia: {mean_dice:.4f})"
        )

        if mean_dice > best_val_dice:
            best_val_dice = mean_dice
            torch.save(model.state_dict(), "models/res_att_unet_25d.pth")
            print(f"  --> Zapisano nowy najlepszy model! (Średni Dice: {best_val_dice:.4f})")


if __name__ == "__main__":
    main()