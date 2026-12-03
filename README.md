# 🧠 MRI Brain Tumor Analyzer

Natywna, wieloplatformowa aplikacja desktopowa napisana w **C++20** do przeglądania trójwymiarowych badań rezonansu magnetycznego (MRI) w formacie **NIfTI** (`.nii` / `.nii.gz`) oraz autonomicznej segmentacji guzów mózgu przy użyciu głębokich sieci neuronowych (**ONNX Runtime**).

---

## ✨ Główne funkcjonalności

* **Przeglądarka wielopłaszczyznowa (MPR):** Zsynchronizowane przekroje **Axial** (poprzeczny), **Sagittal** (strzałkowy) oraz **Coronal** (czołowy) z interaktywnym celownikiem 3D.
* **Diagnostyczny Windowing:** Płynna regulacja jasności (*Window Level*) i kontrastu (*Window Width*) w czasie rzeczywistym bezpośrednio na teksturach OpenGL.
* **Asynchroniczna segmentacja AI (ONNX Runtime):** Wykrywanie zmian nowotworowych w osobnym wątku roboczym bez blokowania interfejsu użytkownika.
* **Post-processing 3D:** Filtracja spójnych składowych przestrzennych (BFS 3D) eliminująca drobne artefakty oraz dynamiczna regulacja progu pewności sieci (*Confidence Threshold*).
* **Wolumetria i walidacja:** Automatyczne obliczanie liczby wokseli, objętości zmiany w $\text{cm}^3$, czasu inferencji na warstwę oraz **3D Dice Similarity Coefficient** względem maski referencyjnej.
* **Eksport raportu diagnostycznego:** Zapis wyników wolumetrycznych, metadanych badania i parametrów analizy do pliku `.json`.

---

## 📸 Podgląd przekrojów (MPR)

| Przekrój poprzeczny (Axial) | Przekrój strzałkowy (Sagittal) | Przekrój czołowy (Coronal) |
| :---: | :---: | :---: |
| ![Axial](test_axial.png) | ![Sagittal](test_sagittal.png) | ![Coronal](test_coronal.png) |

---

## 🛠️ Stos technologiczny

* **Silnik aplikacji i UI:** C++20, OpenGL 3.3 Core Profile, GLFW, Dear ImGui
* **Przetwarzanie obrazów medycznych:** `nifti_clib` (obsługa NIfTI + ZLIB), OpenCV
* **Wnioskowanie (Inference):** Microsoft ONNX Runtime (C++ API)
* **Trening modeli (Python):** PyTorch (Residual Attention U-Net 2.5D), `h5py`, `nibabel`, `onnx`
* **System budowania:** CMake 3.20+ (z automatycznym pobieraniem zależności przez `FetchContent`)

---

## 📂 Struktura repozytorium

```text
MRI_Analizer/
├── include/                # Pliki nagłówkowe (Volume3D, NiftiLoader, InferenceEngine, AppViewer)
├── src/                    # Implementacja silnika 3D, loaderów, inferencji oraz interfejsu ImGui
├── models/                 # Wyeksportowany model sieci neuronowej (.onnx)
├── sample_scans/           # Przykładowe wolumeny MRI (.nii.gz) oraz maski referencyjne
├── prepare_test_volume.py  # Konwersja wycinków BraTS (.h5) do wolumenów 3D NIfTI (.nii.gz)
├── train_unet.py           # Trening modelu segmentacji w PyTorch (MPS / DirectML / CUDA)
├── export_onnx.py          # Eksport wag wytrenowanego modelu (.pth) do formatu ONNX
└── CMakeLists.txt          # Konfiguracja kompilacji dla macOS oraz Windows
```

---

## 🚀 Kompilacja i uruchomienie

Projekt jest w pełni wieloplatformowy. CMake automatycznie pobiera `Dear ImGui`, `nifti_clib` oraz (na Windowsie) `zlib`, `GLFW`, `OpenCV` i `ONNX Runtime`.

### 1. macOS (Apple Silicon / Intel)

Wymagane zależności z menedżera Homebrew:
```bash
brew install cmake opencv glfw onnxruntime
```

Budowanie i uruchomienie:
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/mri_analyzer
```

### 2. Windows (MinGW / CLion)

Wystarczy otworzyć folder projektu w **CLion** (lub wywołać CMake z linii poleceń) — brakujące biblioteki oraz pliki `.dll` zostaną pobrane i skopiowane do katalogu wynikowego automatycznie:

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
.\build\mri_analyzer.exe
```

---

## 🧪 Trening własnego modelu (opcjonalnie)

1. Utwórz środowisko wirtualne Python i zainstaluj zależności:
   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS / Linux
   # .\venv\Scripts\Activate.ps1   # Windows PowerShell
   pip install torch torchvision h5py nibabel onnx numpy
   ```
2. Przygotuj skany testowe z danych BraTS2020 (`.h5`):
   ```bash
   python prepare_test_volume.py
   ```
3. Wytrenuj sieć i wyeksportuj model do folderu `models/`:
   ```bash
   python train_unet.py
   python export_onnx.py
   ```

---

## 📄 Licencja

Projekt udostępniony do celów edukacyjnych i badawczych.