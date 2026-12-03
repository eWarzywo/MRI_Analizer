import os
import h5py
import numpy as np
import pandas as pd
import nibabel as nib

DATA_DIR = os.path.expanduser("data")  # <-- dopasuj ścieżkę do swojego folderu data

# 1. Sprawdzenie struktury pliku .h5 i meta_data.csv
df = pd.read_csv(os.path.join(DATA_DIR, "meta_data.csv"))
print("Kolumny w meta_data.csv:", df.columns.tolist())
print(f"Liczba przekrojów z guzem (target==1): {df['target'].sum()} / {len(df)}")

sample_path = os.path.join(DATA_DIR, "volume_1_slice_75.h5")
with h5py.File(sample_path, "r") as f:
    print("Klucze w pliku .h5:", list(f.keys()))
    img = f["image"][:]
    mask = f["mask"][:]
    print(f"Kształt image: {img.shape}, dtype: {img.dtype}, min/max: {img.min():.2f}/{img.max():.2f}")
    print(f"Kształt mask:  {mask.shape}, dtype: {mask.dtype}, unikalne wartości: {np.unique(mask)}")

# 2. Sklejenie pacjenta nr 1 (155 przekrojów) do pliku 3D NIfTI (.nii.gz) dla aplikacji C++
os.makedirs("sample_scans", exist_ok=True)
vol_flair = np.zeros((240, 240, 155), dtype=np.float32)
vol_mask = np.zeros((240, 240, 155), dtype=np.uint8)

for z in range(155):
    p = os.path.join(DATA_DIR, f"volume_1_slice_{z}.h5")
    if os.path.exists(p):
        with h5py.File(p, "r") as f:
            # Kanał 3 w BraTS H5 to FLAIR (najlepszy kontrast dla guza i obrzęku)
            vol_flair[:, :, z] = f["image"][:, :, 3]
            # Łączymy 3 klasy maski w jedną binarną maskę całego guza (Whole Tumor)
            vol_mask[:, :, z] = (np.sum(f["mask"][:], axis=-1) > 0).astype(np.uint8)

# BraTS ma standardowy rozmiar woksela 1.0 x 1.0 x 1.0 mm
affine = np.eye(4)
nib.save(nib.Nifti1Image(vol_flair, affine), "sample_scans/patient_1_flair.nii.gz")
nib.save(nib.Nifti1Image(vol_mask, affine), "sample_scans/patient_1_gt_mask.nii.gz")
print("Zapisano gotowy wolumen 3D do sample_scans/patient_1_flair.nii.gz!")