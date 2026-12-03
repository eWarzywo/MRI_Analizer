#include "AppViewer.hpp"
#include <iostream>
#include <filesystem>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

int main(int argc, char* argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif

    try {
        fs::path baseDir = ".";
        if (!fs::exists(baseDir / "models" / "unet_mri_25d.onnx") &&
            fs::exists(fs::path("..") / "models" / "unet_mri_25d.onnx")) {
            baseDir = "..";
            }

        const std::string baseDirStr = baseDir.generic_string();
        const std::string scansDir = (baseDir / "sample_scans").generic_string();
        const std::string modelPath = (baseDir / "models" / "unet_mri_25d.onnx").generic_string();

        AppViewer app("MRI Brain Tumor 2.5D Multimodal Analyzer — C++20 & ONNX Runtime", 1160, 800);
        app.initWithDirectory(baseDirStr, scansDir, modelPath);

        if (argc > 1 && fs::exists(argv[1])) {
            app.loadCustomNiftiFile(argv[1]);
        }

        app.run();
    } catch (const std::exception& ex) {
        std::cerr << "Błąd krytyczny aplikacji: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}