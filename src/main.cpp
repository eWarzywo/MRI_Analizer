#include "AppViewer.hpp"
#include <iostream>
#include <filesystem>

namespace fs = std::filesystem;

int main() {
    try {
        // Automatyczne wykrycie katalogu z zasobami (bieżący folder lub poziom wyżej)
        fs::path baseDir = ".";
        if (!fs::exists(baseDir / "models") && fs::exists("../models")) {
            baseDir = "..";
        }

        AppViewer app("MRI Brain Tumor Analyzer — C++20 & ONNX Runtime", 1120, 780);
        app.loadPatientData(
            (baseDir / "sample_scans/patient_1_flair.nii.gz").string(),
            (baseDir / "sample_scans/patient_1_gt_mask.nii.gz").string(),
            (baseDir / "models/unet_mri.onnx").string()
        );
        app.run();
    } catch (const std::exception& ex) {
        std::cerr << "Błąd krytyczny aplikacji: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}