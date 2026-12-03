import os
import re
import glob
import h5py
import numpy as np
import nibabel as nib


def find_h5_files(data_dir="data"):
    files = glob.glob(os.path.join(data_dir, "**", "*.h5"), recursive=True)
    if not files:
        raise FileNotFoundError(f"Nie znaleziono żadnych plików .h5 w katalogu '{data_dir}'!")
    return files


def group_by_volume(h5_files):
    volumes = {}
    pattern = re.compile(r"volume_(\d+)_slice_(\d+)\.h5$")
    for path in h5_files:
        m = pattern.search(os.path.basename(path))
        if m:
            vol_id = int(m.group(1))
            slice_id = int(m.group(2))
            volumes.setdefault(vol_id, []).append((slice_id, path))
    for vol_id in volumes:
        volumes[vol_id].sort(key=lambda x: x[0])
    return volumes


def export_patient_volume(vol_id, slices_list, out_dir="sample_scans", prefix="patient_1"):
    os.makedirs(out_dir, exist_ok=True)
    num_slices = len(slices_list)

    # Wczytujemy pierwszy wycinek, aby poznać wymiary H x W
    with h5py.File(slices_list[0][1], "r") as f:
        H, W, _ = f["image"].shape

    # 4 modalności: [T1, T1ce, T2, FLAIR]
    vols = {
        "t1": np.zeros((H, W, num_slices), dtype=np.float32),
        "t1ce": np.zeros((H, W, num_slices), dtype=np.float32),
        "t2": np.zeros((H, W, num_slices), dtype=np.float32),
        "flair": np.zeros((H, W, num_slices), dtype=np.float32),
    }
    # Maska kliniczna: 0=tło, 1=WT (obrzęk), 2=TC (rdzeń), 3=ET (aktywny rdzeń)
    gt_combined = np.zeros((H, W, num_slices), dtype=np.uint8)

    for z_idx, (_, path) in enumerate(slices_list):
        with h5py.File(path, "r") as f:
            img = f["image"][:]  # (240, 240, 4) -> [T1, T1ce, T2, FLAIR]
            vols["t1"][:, :, z_idx] = img[:, :, 0]
            vols["t1ce"][:, :, z_idx] = img[:, :, 1]
            vols["t2"][:, :, z_idx] = img[:, :, 2]
            vols["flair"][:, :, z_idx] = img[:, :, 3]

            if "mask" in f:
                m = f["mask"][:]  # (240, 240, 3) -> [Necrotic/Core, Edema, Enhancing]
                # Mapowanie BraTS2020 .h5 na regiony kliniczne:
                # WT (Whole Tumor) = suma wszystkich 3 kanałów maski
                # TC (Tumor Core)  = kanał 0 (NCR/NET) + kanał 2 (ET)
                # ET (Enhancing)   = kanał 2 (ET)
                wt = (m[:, :, 0] > 0) | (m[:, :, 1] > 0) | (m[:, :, 2] > 0)
                tc = (m[:, :, 0] > 0) | (m[:, :, 2] > 0)
                et = (m[:, :, 2] > 0)

                slice_label = np.zeros((H, W), dtype=np.uint8)
                slice_label[wt] = 1
                slice_label[tc] = 2
                slice_label[et] = 3
                gt_combined[:, :, z_idx] = slice_label

    affine = np.eye(4)
    for mod_name, data in vols.items():
        out_path = os.path.join(out_dir, f"{prefix}_{mod_name}.nii.gz")
        nib.save(nib.Nifti1Image(data, affine), out_path)
        print(f"Zapisano: {out_path}")

    gt_path = os.path.join(out_dir, f"{prefix}_gt_mask.nii.gz")
    nib.save(nib.Nifti1Image(gt_combined, affine), gt_path)
    print(f"Zapisano maskę GT (1=WT, 2=TC, 3=ET): {gt_path}")


if __name__ == "__main__":
    files = find_h5_files("data")
    volumes = group_by_volume(files)
    sorted_ids = sorted(volumes.keys())
    print(f"Znaleziono {len(sorted_ids)} wolumenów pacjentów w folderze data/.")

    # Wybieramy pacjenta z końcówki zbioru (zbiór walidacyjny/testowy, niewidziany w treningu)
    test_vol_id = sorted_ids[-1]
    print(f"Eksportuję wolumen testowy volume_{test_vol_id} ({len(volumes[test_vol_id])} warstw)...")
    export_patient_volume(test_vol_id, volumes[test_vol_id], out_dir="sample_scans", prefix="patient_1")