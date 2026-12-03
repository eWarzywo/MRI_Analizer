import os
import sys
import shutil
import subprocess
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage


def convert_dicom_to_nifti(dicom_input: str, out_nifti_path: str) -> str:
    """Konwertuje pojedynczy wieloklatkowy plik DICOM lub katalog z plikami .dcm do wolumenu 3D NIfTI."""
    if os.path.isfile(dicom_input):
        print(f"[1/3] Wczytywanie wieloklatkowego pliku DICOM: {dicom_input}")
        img = sitk.ReadImage(dicom_input)
        sitk.WriteImage(img, out_nifti_path)
        print(f"      Zapisano surowy wolumen NIfTI (wymiary: {img.GetSize()}): {out_nifti_path}")
        return out_nifti_path

    print(f"[1/3] Wczytywanie serii DICOM z katalogu: {dicom_input}")
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_input)
    if not series_ids:
        raise RuntimeError(f"Nie znaleziono zadnej serii DICOM w katalogu: {dicom_input}")

    best_series = max(
        series_ids,
        key=lambda sid: len(reader.GetGDCMSeriesFileNames(dicom_input, sid))
    )
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_input, best_series)
    print(f"      Wybrano serie {best_series} ({len(dicom_files)} warstw DICOM)")

    reader.SetFileNames(dicom_files)
    img = reader.Execute()
    sitk.WriteImage(img, out_nifti_path)
    return out_nifti_path

def reorient_and_resample_to_brats(nifti_path: str, out_path: str) -> str:
    """Reorientuje osie do standardu kanonicznego RAS/LPS oraz wyrównuje rozdzielczość izotropową 1x1x1 mm."""
    print(f"[2/3] Reorientacja osi i resampling izotropowy 1.0 mm...")
    img = sitk.ReadImage(nifti_path, sitk.sitkFloat32)

    # Reorientacja do układu LPS (identyczny z BraTS)
    oriented = sitk.DICOMOrient(img, "LPS")

    # Resampling do izotropowego woksela 1x1x1 mm (zachowując fizyczne wymiary mózgu)
    orig_spacing = oriented.GetSpacing()
    orig_size = oriented.GetSize()
    new_spacing = (1.0, 1.0, 1.0)
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(orig_size, orig_spacing, new_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(oriented.GetDirection())
    resampler.SetOutputOrigin(oriented.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0.0)
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled = resampler.Execute(oriented)
    sitk.WriteImage(resampled, out_path)
    return out_path


def skull_strip_volume(nifti_path: str, out_clean_path: str) -> str:
    """Usuwa czaszkę, skórę i oczodoły (używa HD-BET jeśli dostępny, w przeciwnym razie algorytmu 3D Otsu + morfologia)."""
    print(f"[3/3] Wykonywanie Skull-Stripping (ekstrakcja mózgowia)...")

    # 1. Próba użycia HD-BET (najdokładniejszy model DL do skull-stripping)
    if shutil.which("hd-bet") is not None:
        try:
            subprocess.run(
                ["hd-bet", "-i", nifti_path, "-o", out_clean_path, "-device", "cpu", "-mode", "fast", "-tta", "0"],
                check=True
            )
            print(f"      [OK] Skull-stripping zakonczony przez HD-BET: {out_clean_path}")
            return out_clean_path
        except Exception as ex:
            print(f"      Ostrzezenie HD-BET ({ex}), przełączam na algorytm morfologiczny 3D...")

    # 2. Fallback: klasyczny kliniczny algorytm 3D Brain Extraction (Otsu + Erosion + Largest CC + Dilation + Hole Filling)
    img = sitk.ReadImage(nifti_path, sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)  # [Z, Y, X]

    # Progowanie Otsu w SimpleITK oddziela tkanki miękkie od tła powietrza
    otsu_filter = sitk.OtsuThresholdImageFilter()
    otsu_filter.SetInsideValue(0)
    otsu_filter.SetOutsideValue(1)
    head_mask_sitk = otsu_filter.Execute(img)
    head_mask = sitk.GetArrayFromImage(head_mask_sitk) > 0

    # Erozja 3D (promień ~7 mm) przerywa wąskie połączenia (nerwy wzrokowe, opona twarda) między mózgiem a czaszką/skórą
    struct_erode = ndimage.generate_binary_structure(3, 1)
    eroded = ndimage.binary_erosion(head_mask, structure=struct_erode, iterations=7)

    # Wybieramy największą spójną bryłę 3D (mózgowie)
    labeled, num_features = ndimage.label(eroded)
    if num_features > 0:
        sizes = ndimage.sum(eroded, labeled, range(1, num_features + 1))
        brain_label = int(np.argmax(sizes)) + 1
        brain_core = (labeled == brain_label)

        brain_mask = ndimage.binary_dilation(brain_core, structure=struct_erode, iterations=8)
        brain_mask = ndimage.binary_fill_holes(brain_mask)
        # Wygładzenie powierzchni 3D maski mózgu (usuwa schodki na krawędziach)
        smooth_mask = ndimage.gaussian_filter(brain_mask.astype(np.float32), sigma=1.5) > 0.45
        brain_mask = ndimage.binary_fill_holes(smooth_mask)
    else:
        brain_mask = head_mask

    clean_arr = np.where(brain_mask, arr, 0.0).astype(np.float32)
    out_img = sitk.GetImageFromArray(clean_arr)
    out_img.CopyInformation(img)
    sitk.WriteImage(out_img, out_clean_path)
    print(f"      [OK] Zapisano oczyszczony skan bez czaszki: {out_clean_path}")
    return out_clean_path


def process_input(input_path: str, out_dir: str = "sample_scans") -> str:
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = os.path.join(out_dir, "_tmp_preproc")
    os.makedirs(tmp_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(os.path.normpath(input_path)))[0]
    if base_name.endswith(".nii"):
        base_name = base_name[:-4]

    lower_path = input_path.lower()
    if os.path.isdir(input_path) or not (lower_path.endswith(".nii") or lower_path.endswith(".nii.gz")):
        raw_nii = os.path.join(tmp_dir, f"{base_name}_raw.nii.gz")
        convert_dicom_to_nifti(input_path, raw_nii)
    elif os.path.isfile(input_path):
        raw_nii = input_path
    else:
        raise FileNotFoundError(f"Nie znaleziono pliku ani katalogu: {input_path}")

    oriented_nii = os.path.join(tmp_dir, f"{base_name}_oriented.nii.gz")
    reorient_and_resample_to_brats(raw_nii, oriented_nii)

    final_clean_nii = os.path.join(out_dir, f"custom_{base_name}_clean.nii.gz")
    skull_strip_volume(oriented_nii, final_clean_nii)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nGOTOWE! Plik gotowy do analizy AI: {final_clean_nii}")
    return final_clean_nii

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uzycie: python preprocess_clinical.py <sciezka_do_folderu_DICOM_lub_pliku.nii.gz> [out_dir]")
        sys.exit(1)
    target_out_dir = sys.argv[2] if len(sys.argv) >= 3 else "sample_scans"
    process_input(sys.argv[1], out_dir=target_out_dir)