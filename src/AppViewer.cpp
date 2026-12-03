#include "AppViewer.hpp"
#include "NiftiLoader.hpp"
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <commdlg.h>
#endif

#ifndef GL_CLAMP_TO_EDGE
#define GL_CLAMP_TO_EDGE 0x812F
#endif

#include <opencv2/imgproc.hpp>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace fs = std::filesystem;

AppViewer::AppViewer(const std::string& title, int width, int height) {
    if (!glfwInit()) {
        throw std::runtime_error("Nie udało się zainicjalizować GLFW!");
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
#endif

    window_ = glfwCreateWindow(width, height, title.c_str(), nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Nie udało się utworzyć okna GLFW!");
    }

    glfwMakeContextCurrent(window_);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    const std::array<const char*, 4> fontCandidates = {
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf"
    };
    static const ImWchar polishRanges[] = {
        0x0020, 0x00FF,
        0x0100, 0x017F,
        0,
    };

    bool fontLoaded = false;
    for (const char* fontPath : fontCandidates) {
        if (fs::exists(fontPath)) {
            io.Fonts->AddFontFromFileTTF(fontPath, 16.0f, nullptr, polishRanges);
            fontLoaded = true;
            break;
        }
    }
    if (!fontLoaded) {
        io.Fonts->AddFontDefault();
    }

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;

    ImGui_ImplGlfw_InitForOpenGL(window_, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    glGenTextures(3, sliceTextures_.data());
    for (GLuint tex : sliceTextures_) {
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    viewport3D_ = std::make_unique<Viewport3D>(460, 460);
}

AppViewer::~AppViewer() {
    if (preprocThread_.joinable()) {
        preprocThread_.join();
    }
    viewport3D_.reset();
    glDeleteTextures(3, sliceTextures_.data());
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
}

void AppViewer::scanAvailablePatients(const std::string& scansDir) {
    availablePatientPrefixes_.clear();
    availablePatientLabels_.clear();

    if (!fs::exists(scansDir)) return;

    const std::string suffix = "_t1.nii.gz";
    for (const auto& entry : fs::directory_iterator(scansDir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.size() > suffix.size() &&
            fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
            const std::string baseName = fname.substr(0, fname.size() - suffix.size());
            const std::string fullPrefix = (fs::path(scansDir) / baseName).generic_string();
            availablePatientPrefixes_.push_back(fullPrefix);
            availablePatientLabels_.push_back(baseName);
        }
    }

    std::vector<size_t> order(availablePatientLabels_.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return availablePatientLabels_[a] < availablePatientLabels_[b];
    });

    std::vector<std::string> sortedPrefixes, sortedLabels;
    for (size_t idx : order) {
        sortedPrefixes.push_back(std::move(availablePatientPrefixes_[idx]));
        sortedLabels.push_back(std::move(availablePatientLabels_[idx]));
    }
    availablePatientPrefixes_ = std::move(sortedPrefixes);
    availablePatientLabels_ = std::move(sortedLabels);
}

void AppViewer::initWithDirectory(const std::string& baseDir, const std::string& scansDir, const std::string& modelPath) {
    baseDir_ = baseDir;
    scansDir_ = scansDir;
    engine_ = std::make_unique<InferenceEngine>(modelPath, 4);
    scanAvailablePatients(scansDir_);
    if (!availablePatientPrefixes_.empty()) {
        selectedPatientIdx_ = 0;
        loadPatientMultimodal(availablePatientPrefixes_[0]);
    }
}

void AppViewer::loadPatientMultimodal(const std::string& patientPrefix) {
    patientPrefix_ = patientPrefix;
    hasPrediction_ = false;
    hasGtMask_ = false;
    isSingleModalityFallback_ = false;
    dice3D_ = DiceScores3D{};

    const std::array<const char*, 4> suffixes = {"_t1.nii.gz", "_t1ce.nii.gz", "_t2.nii.gz", "_flair.nii.gz"};
    for (size_t i = 0; i < 4; ++i) {
        scans_[i] = NiftiLoader::load(patientPrefix + suffixes[i]);
    }

    sliceX_ = static_cast<int>(scans_[0].width() / 2);
    sliceY_ = static_cast<int>(scans_[0].height() / 2);
    sliceZ_ = static_cast<int>(scans_[0].depth() / 2);

    windowCenter_ = 1.2f;
    windowWidth_ = 4.0f;

    const std::string gtPath = patientPrefix + "_gt_mask.nii.gz";
    const std::string segPath = patientPrefix + "_seg.nii.gz";
    if (fs::exists(gtPath)) {
        gtMask_ = NiftiLoader::load(gtPath);
        hasGtMask_ = true;
    } else if (fs::exists(segPath)) {
        gtMask_ = NiftiLoader::load(segPath);
        hasGtMask_ = true;
    }

    for (auto& m : predMasks_) m = Volume3D();
    viewport3D_->buildTumorMeshes(predMasks_, nullptr);
    viewport3D_->buildBrainMesh(scans_[0]);
    viewport3D_->resetCamera();

    loadStatusMsg_ = "Tryb 4-kanalowy (T1, T1ce, T2, FLAIR)";
    texturesDirty_ = true;
}

void AppViewer::loadCustomNiftiFile(const std::string& filePath) {
    fs::path p(filePath);
    if (!fs::exists(p)) {
        loadStatusMsg_ = "Blad: plik nie istnieje!";
        return;
    }

    const std::string dir = p.parent_path().generic_string();
    const std::string fname = p.filename().string();

    const std::array<std::string, 8> knownEndings = {
        "_t1ce.nii.gz", "_t1.nii.gz", "_t2.nii.gz", "_flair.nii.gz",
        "_t1ce.nii",    "_t1.nii",    "_t2.nii",    "_flair.nii"
    };

    std::string detectedPrefix;
    for (const auto& ending : knownEndings) {
        if (fname.size() > ending.size() &&
            fname.compare(fname.size() - ending.size(), ending.size(), ending) == 0) {
            detectedPrefix = (fs::path(dir) / fname.substr(0, fname.size() - ending.size())).generic_string();
            break;
        }
    }

    if (!detectedPrefix.empty() &&
        fs::exists(detectedPrefix + "_t1.nii.gz") &&
        fs::exists(detectedPrefix + "_t1ce.nii.gz") &&
        fs::exists(detectedPrefix + "_t2.nii.gz") &&
        fs::exists(detectedPrefix + "_flair.nii.gz")) {
        loadPatientMultimodal(detectedPrefix);
        return;
    }

    Volume3D singleVol = NiftiLoader::load(p.generic_string());
    for (size_t i = 0; i < 4; ++i) {
        scans_[i] = singleVol;
    }

    patientPrefix_ = p.generic_string();
    hasPrediction_ = false;
    hasGtMask_ = false;
    isSingleModalityFallback_ = true;
    dice3D_ = DiceScores3D{};

    sliceX_ = static_cast<int>(singleVol.width() / 2);
    sliceY_ = static_cast<int>(singleVol.height() / 2);
    sliceZ_ = static_cast<int>(singleVol.depth() / 2);

    float maxVal = 0.0f;
    for (float v : singleVol.rawData()) {
        if (v > maxVal) maxVal = v;
    }
    if (maxVal > 10.0f) {
        windowCenter_ = maxVal * 0.25f;
        windowWidth_ = maxVal * 0.55f;
    } else {
        windowCenter_ = 1.2f;
        windowWidth_ = 4.0f;
    }

    for (auto& m : predMasks_) m = Volume3D();
    viewport3D_->buildTumorMeshes(predMasks_, nullptr);
    viewport3D_->buildBrainMesh(scans_[0]);
    viewport3D_->resetCamera();

    loadStatusMsg_ = "Zaladowano: " + fname;
    texturesDirty_ = true;
}

void AppViewer::startClinicalPreprocessingAsync(const std::string& inputTarget) {
    if (preprocessing_.load() || engine_->isRunning()) return;

    if (preprocThread_.joinable()) {
        preprocThread_.join();
    }

    {
        std::lock_guard<std::mutex> lock(preprocMutex_);
        preprocResultPath_.clear();
        preprocErrorMsg_.clear();
    }

    preprocessing_.store(true);
    loadStatusMsg_ = "Przetwarzanie DICOM / Skull-Stripping (Python)...";

    preprocThread_ = std::thread([this, inputTarget]() {
        try {
            fs::path root = fs::weakly_canonical(fs::path(baseDir_));
            fs::path scriptPath = root / "preprocess_clinical.py";
            fs::path outDir = fs::weakly_canonical(fs::path(scansDir_));

            if (!fs::exists(scriptPath)) {
                throw std::runtime_error("Brak skryptu preprocess_clinical.py w katalogu glownym!");
            }

            // Wykrywamy Pythona z venv (Windows lub macOS/Linux)
            fs::path pyExe = root / "venv" / "Scripts" / "python.exe";
            if (!fs::exists(pyExe)) {
                pyExe = root / "venv" / "bin" / "python";
            }
            const std::string pythonCmd = fs::exists(pyExe) ? pyExe.string() : "python";

            // Ustalamy nazwe pliku wyjsciowego identycznie jak w preprocess_clinical.py
            fs::path targetPath(inputTarget);
            std::string baseName = targetPath.filename().string();
            if (!fs::is_directory(targetPath)) {
                baseName = targetPath.stem().string();
                if (baseName.size() > 4 && baseName.substr(baseName.size() - 4) == ".nii") {
                    baseName = baseName.substr(0, baseName.size() - 4);
                }
            }
            fs::path expectedOutFile = outDir / ("custom_" + baseName + "_clean.nii.gz");

#ifdef _WIN32
            std::string cmdLine = "\"" + pythonCmd + "\" \"" + scriptPath.string() + "\" \"" + inputTarget + "\" \"" + outDir.string() + "\"";
            STARTUPINFOA si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};

            BOOL ok = CreateProcessA(
                nullptr,
                cmdLine.data(),
                nullptr,
                nullptr,
                FALSE,
                CREATE_NO_WINDOW,
                nullptr,
                root.string().c_str(),
                &si,
                &pi
            );
            if (!ok) {
                throw std::runtime_error("Nie udalo sie uruchomic procesu Pythona!");
            }

            WaitForSingleObject(pi.hProcess, INFINITE);
            DWORD exitCode = 1;
            GetExitCodeProcess(pi.hProcess, &exitCode);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);

            if (exitCode != 0) {
                throw std::runtime_error("Skrypt preprocess_clinical.py zakonczyl sie bledem (kod " + std::to_string(exitCode) + ").");
            }
#else
            std::string cmd = "\"" + pythonCmd + "\" \"" + scriptPath.string() + "\" \"" + inputTarget + "\" \"" + outDir.string() + "\"";
            int rc = std::system(cmd.c_str());
            if (rc != 0) {
                throw std::runtime_error("Skrypt preprocess_clinical.py zakonczyl sie bledem.");
            }
#endif

            if (!fs::exists(expectedOutFile)) {
                throw std::runtime_error("Nie znaleziono pliku wynikowego: " + expectedOutFile.string());
            }

            std::lock_guard<std::mutex> lock(preprocMutex_);
            preprocResultPath_ = expectedOutFile.generic_string();
        } catch (const std::exception& ex) {
            std::lock_guard<std::mutex> lock(preprocMutex_);
            preprocErrorMsg_ = ex.what();
        }
        preprocessing_.store(false);
    });
}

void AppViewer::openDicomImportDialog() {
#ifdef _WIN32
    char fileBuffer[1024] = {0};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;
    ofn.lpstrFilter = "Pliki DICOM lub surowe MRI (*.dcm;*.ima;*.nii;*.nii.gz)\0*.dcm;*.ima;*.nii;*.nii.gz\0Wszystkie pliki (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuffer;
    ofn.nMaxFile = sizeof(fileBuffer);
    ofn.lpstrTitle = "Wybierz dowolny plik .dcm z folderu pacjenta (lub surowy skan z czaszka)";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameA(&ofn)) {
        fs::path chosen(fileBuffer);
        startClinicalPreprocessingAsync(chosen.string());
    }
#else
    loadStatusMsg_ = "Okno wyboru pliku dostepne na Windows.";
#endif
}

void AppViewer::openCustomFileDialog() {
#ifdef _WIN32
    char fileBuffer[1024] = {0};
    OPENFILENAMEA ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = nullptr;
    ofn.lpstrFilter = "Gotowe pliki MRI NIfTI (*.nii;*.nii.gz)\0*.nii;*.nii.gz\0Wszystkie pliki (*.*)\0*.*\0";
    ofn.lpstrFile = fileBuffer;
    ofn.nMaxFile = sizeof(fileBuffer);
    ofn.lpstrTitle = "Wybierz gotowy skan MRI NIfTI (.nii / .nii.gz)";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameA(&ofn)) {
        try {
            loadCustomNiftiFile(fileBuffer);
            selectedPatientIdx_ = -1;
        } catch (const std::exception& ex) {
            loadStatusMsg_ = std::string("Blad wczytywania: ") + ex.what();
        }
    }
#else
    loadStatusMsg_ = "Okno wyboru pliku obslugiwane na Windows.";
#endif
}

void AppViewer::updateTextures() {
    const auto& activeScan = scans_[activeModality_];
    const std::array<SlicePlane, 3> planes = {SlicePlane::Axial, SlicePlane::Sagittal, SlicePlane::Coronal};
    const std::array<int, 3> indices = {sliceZ_, sliceX_, sliceY_};

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);

    for (size_t i = 0; i < 3; ++i) {
        cv::Mat gray = activeScan.getDisplaySlice(planes[i], static_cast<size_t>(indices[i]), windowCenter_, windowWidth_);
        cv::Mat rgb;
        cv::cvtColor(gray, rgb, cv::COLOR_GRAY2RGB);

        if (hasPrediction_ && showPredMask_) {
            cv::Mat mET = predMasks_[0].getFloatSlice(planes[i], static_cast<size_t>(indices[i]));
            cv::Mat mTC = predMasks_[1].getFloatSlice(planes[i], static_cast<size_t>(indices[i]));
            cv::Mat mWT = predMasks_[2].getFloatSlice(planes[i], static_cast<size_t>(indices[i]));

            for (int r = 0; r < rgb.rows; ++r) {
                auto* rowRgb = rgb.ptr<cv::Vec3b>(r);
                const float* rET = mET.ptr<float>(r);
                const float* rTC = mTC.ptr<float>(r);
                const float* rWT = mWT.ptr<float>(r);

                for (int c = 0; c < rgb.cols; ++c) {
                    if (rET[c] > 0.5f) {
                        rowRgb[c][0] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][0] * (1.0f - maskAlpha_) + 255.0f * maskAlpha_));
                        rowRgb[c][1] = static_cast<uint8_t>(rowRgb[c][1] * (1.0f - maskAlpha_) + 45.0f * maskAlpha_);
                        rowRgb[c][2] = static_cast<uint8_t>(rowRgb[c][2] * (1.0f - maskAlpha_) + 45.0f * maskAlpha_);
                    } else if (rTC[c] > 0.5f) {
                        rowRgb[c][0] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][0] * (1.0f - maskAlpha_) + 255.0f * maskAlpha_));
                        rowRgb[c][1] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][1] * (1.0f - maskAlpha_) + 175.0f * maskAlpha_));
                        rowRgb[c][2] = static_cast<uint8_t>(rowRgb[c][2] * (1.0f - maskAlpha_) + 30.0f * maskAlpha_);
                    } else if (rWT[c] > 0.5f) {
                        rowRgb[c][0] = static_cast<uint8_t>(rowRgb[c][0] * (1.0f - maskAlpha_) + 40.0f * maskAlpha_);
                        rowRgb[c][1] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][1] * (1.0f - maskAlpha_) + 170.0f * maskAlpha_));
                        rowRgb[c][2] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][2] * (1.0f - maskAlpha_) + 255.0f * maskAlpha_));
                    }
                }
            }
        }

        if (hasGtMask_ && showGtMask_) {
            cv::Mat gMask = gtMask_.getFloatSlice(planes[i], static_cast<size_t>(indices[i]));
            for (int r = 0; r < rgb.rows; ++r) {
                auto* rowRgb = rgb.ptr<cv::Vec3b>(r);
                const float* rowM = gMask.ptr<float>(r);
                for (int c = 0; c < rgb.cols; ++c) {
                    if (rowM[c] > 0.5f) {
                        rowRgb[c][1] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][1] * (1.0f - maskAlpha_) + 245.0f * maskAlpha_));
                    }
                }
            }
        }

        if (showCrosshair_) {
            int cx = 0, cy = 0;
            if (planes[i] == SlicePlane::Axial) {
                cx = sliceX_;
                cy = sliceY_;
            } else if (planes[i] == SlicePlane::Sagittal) {
                cx = sliceY_;
                cy = static_cast<int>(activeScan.depth()) - 1 - sliceZ_;
            } else {
                cx = sliceX_;
                cy = static_cast<int>(activeScan.depth()) - 1 - sliceZ_;
            }
            cv::line(rgb, cv::Point(cx, 0), cv::Point(cx, rgb.rows - 1), cv::Scalar(0, 210, 255), 1);
            cv::line(rgb, cv::Point(0, cy), cv::Point(rgb.cols - 1, cy), cv::Scalar(0, 210, 255), 1);
        }

        glBindTexture(GL_TEXTURE_2D, sliceTextures_[i]);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, rgb.cols, rgb.rows, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb.data);
    }

    texturesDirty_ = false;
}

void AppViewer::renderSlicePane(const char* label, SlicePlane plane, GLuint texId, int maxIdx, int& currentIdx) {
    const auto& activeScan = scans_[activeModality_];
    const int safeMax = std::max(0, maxIdx - 1);
    currentIdx = std::clamp(currentIdx, 0, safeMax);

    ImGui::BeginGroup();
    ImGui::Text("%s (%d / %d)", label, currentIdx, safeMax);

    const float viewSize = 265.0f;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Image(static_cast<ImTextureID>(texId), ImVec2(viewSize, viewSize));

    if (ImGui::IsItemHovered() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImVec2 mouse = ImGui::GetMousePos();
        float u = std::clamp((mouse.x - p0.x) / viewSize, 0.0f, 0.999f);
        float v = std::clamp((mouse.y - p0.y) / viewSize, 0.0f, 0.999f);

        if (plane == SlicePlane::Axial) {
            sliceX_ = std::clamp(static_cast<int>(u * activeScan.width()), 0, static_cast<int>(activeScan.width()) - 1);
            sliceY_ = std::clamp(static_cast<int>(v * activeScan.height()), 0, static_cast<int>(activeScan.height()) - 1);
        } else if (plane == SlicePlane::Sagittal) {
            sliceY_ = std::clamp(static_cast<int>(u * activeScan.height()), 0, static_cast<int>(activeScan.height()) - 1);
            sliceZ_ = std::clamp(static_cast<int>((1.0f - v) * activeScan.depth()), 0, static_cast<int>(activeScan.depth()) - 1);
        } else {
            sliceX_ = std::clamp(static_cast<int>(u * activeScan.width()), 0, static_cast<int>(activeScan.width()) - 1);
            sliceZ_ = std::clamp(static_cast<int>((1.0f - v) * activeScan.depth()), 0, static_cast<int>(activeScan.depth()) - 1);
        }
        texturesDirty_ = true;
    }

    if (ImGui::IsItemHovered()) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (std::abs(wheel) > 0.05f) {
            currentIdx = std::clamp(currentIdx + (wheel > 0 ? 1 : -1), 0, safeMax);
            texturesDirty_ = true;
        }
    }

    ImGui::SetNextItemWidth(viewSize);
    if (ImGui::SliderInt((std::string("##slider_") + label).c_str(), &currentIdx, 0, safeMax)) {
        texturesDirty_ = true;
    }
    ImGui::EndGroup();
}

void AppViewer::render3DPane() {
    ImGui::BeginGroup();
    ImGui::TextColored(ImVec4(0.3f, 0.9f, 0.7f, 1.0f), "REKONSTRUKCJA 3D (LPM = Obrot | Scroll = Zoom)");

    const float viewSize = 265.0f;
    ImGui::Image(
        static_cast<ImTextureID>(viewport3D_->textureId()),
        ImVec2(viewSize, viewSize),
        ImVec2(0.0f, 1.0f),
        ImVec2(1.0f, 0.0f)
    );

    if (ImGui::IsItemHovered()) {
        if (ImGui::IsMouseDragging(ImGuiMouseButton_Left)) {
            ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
            viewport3D_->onMouseDrag(delta.x, delta.y);
            ImGui::ResetMouseDragDelta(ImGuiMouseButton_Left);
        }
        float wheel = ImGui::GetIO().MouseWheel;
        if (std::abs(wheel) > 0.05f) {
            viewport3D_->onMouseScroll(wheel);
        }
        if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
            viewport3D_->resetCamera();
        }
    }

    ImGui::Checkbox("Auto-obrot", &autoRotate3D_);
    ImGui::SameLine();
    if (ImGui::SmallButton("Reset kamery")) {
        viewport3D_->resetCamera();
    }
    ImGui::EndGroup();
}

void AppViewer::exportJsonReport(const std::string& outPath) const {
    const auto stats = engine_->lastStats();
    const auto& ref = scans_[0];
    std::ofstream out(outPath);
    out << "{\n"
        << "  \"patient_prefix\": \"" << patientPrefix_ << "\",\n"
        << "  \"single_modality_fallback\": " << (isSingleModalityFallback_ ? "true" : "false") << ",\n"
        << "  \"dimensions\": [" << ref.width() << ", " << ref.height() << ", " << ref.depth() << "],\n"
        << "  \"voxel_spacing_mm\": [" << ref.spacing()[0] << ", " << ref.spacing()[1] << ", " << ref.spacing()[2] << "],\n"
        << "  \"threshold\": " << threshold_ << ",\n"
        << "  \"volumes_cm3\": {\n"
        << "    \"enhancing_tumor_ET\": " << stats.etVolumeCm3 << ",\n"
        << "    \"tumor_core_TC\": " << stats.tcVolumeCm3 << ",\n"
        << "    \"whole_tumor_WT\": " << stats.wtVolumeCm3 << "\n"
        << "  },\n"
        << "  \"inference_time_ms\": " << stats.totalInferenceMs << ",\n"
        << "  \"dice_3d\": {\n"
        << "    \"ET\": " << (hasGtMask_ ? dice3D_.et : -1.0) << ",\n"
        << "    \"TC\": " << (hasGtMask_ ? dice3D_.tc : -1.0) << ",\n"
        << "    \"WT\": " << (hasGtMask_ ? dice3D_.wt : -1.0) << ",\n"
        << "    \"mean\": " << (hasGtMask_ ? dice3D_.mean : -1.0) << "\n"
        << "  }\n"
        << "}\n";
}

void AppViewer::run() {
    bool wasRunning = false;
    bool wasPreproc = false;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();

        // 1. Sprawdzamy zakończenie preprocessingu DICOM / Skull-Stripping
        bool preprocNow = preprocessing_.load();
        if (wasPreproc && !preprocNow) {
            std::string readyFile, errMsg;
            {
                std::lock_guard<std::mutex> lock(preprocMutex_);
                readyFile = preprocResultPath_;
                errMsg = preprocErrorMsg_;
            }
            if (!readyFile.empty()) {
                try {
                    loadCustomNiftiFile(readyFile);
                    selectedPatientIdx_ = -1;
                } catch (const std::exception& ex) {
                    loadStatusMsg_ = std::string("Blad ladowania wyniku: ") + ex.what();
                }
            } else if (!errMsg.empty()) {
                loadStatusMsg_ = "Blad: " + errMsg;
            }
        }
        wasPreproc = preprocNow;

        // 2. Sprawdzamy zakończenie inferencji ONNX 2.5D
        bool runningNow = engine_->isRunning();
        if (wasRunning && !runningNow) {
            hasPrediction_ = true;
            if (hasGtMask_) {
                dice3D_ = InferenceEngine::computeDice3D(predMasks_, gtMask_);
                viewport3D_->buildTumorMeshes(predMasks_, &gtMask_);
            } else {
                viewport3D_->buildTumorMeshes(predMasks_, nullptr);
            }
            texturesDirty_ = true;
        }
        wasRunning = runningNow;

        if (texturesDirty_) {
            updateTextures();
        }

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        viewport3D_->render(
            brain3DAlpha_,
            tumor3DAlpha_,
            hasPrediction_ && showPredMask_,
            hasGtMask_ && showGtMask_,
            autoRotate3D_,
            ImGui::GetIO().DeltaTime
        );

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("MRI Brain Tumor 2.5D Multimodal Analyzer (C++20 / ONNX Runtime)", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse);

        ImGui::BeginChild("ControlPanel", ImVec2(360, 0), true);
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PACJENT I SEKWENCJE MRI");
        ImGui::Separator();

        ImGui::BeginDisabled(runningNow || preprocNow);
        if (!availablePatientLabels_.empty()) {
            const char* currentLabel = (selectedPatientIdx_ >= 0)
                ? availablePatientLabels_[selectedPatientIdx_].c_str()
                : "(Wlasny skan z dysku)";
            if (ImGui::BeginCombo("Pacjent", currentLabel)) {
                for (int i = 0; i < static_cast<int>(availablePatientLabels_.size()); ++i) {
                    const bool isSelected = (selectedPatientIdx_ == i);
                    if (ImGui::Selectable(availablePatientLabels_[i].c_str(), isSelected)) {
                        selectedPatientIdx_ = i;
                        loadPatientMultimodal(availablePatientPrefixes_[i]);
                    }
                    if (isSelected) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
        }

        if (ImGui::Button("Importuj .dcm / wytnij czaszke (Python)...", ImVec2(-1.0f, 26.0f))) {
            openDicomImportDialog();
        }
        if (ImGui::Button("Wczytaj gotowy NIfTI (.nii / .nii.gz)...", ImVec2(-1.0f, 26.0f))) {
            openCustomFileDialog();
        }
        ImGui::EndDisabled();

        if (preprocNow) {
            ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1.0f), "Konwersja DICOM + Skull-Stripping w toku...");
        } else if (!loadStatusMsg_.empty()) {
            ImGui::TextWrapped("%s", loadStatusMsg_.c_str());
        }

        ImGui::Text("Wymiary: %zu x %zu x %zu", scans_[0].width(), scans_[0].height(), scans_[0].depth());

        const char* modNames[4] = {"T1", "T1ce (Kontrast)", "T2", "FLAIR"};
        if (ImGui::Combo("Modalność MRI", &activeModality_, modNames, 4)) {
            texturesDirty_ = true;
        }

        ImGui::Spacing();
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PARAMETRY OBRAZU I WIDOKU 3D");
        ImGui::Separator();
        float maxRange = (windowWidth_ > 20.0f) ? 3000.0f : 8.0f;
        if (ImGui::SliderFloat("Jasność (Center)", &windowCenter_, -maxRange * 0.2f, maxRange)) texturesDirty_ = true;
        if (ImGui::SliderFloat("Kontrast (Width)", &windowWidth_, 0.5f, maxRange * 1.5f)) texturesDirty_ = true;
        ImGui::SliderFloat("Przezroczystość mózgu 3D", &brain3DAlpha_, 0.0f, 0.60f, "%.2f");
        if (ImGui::Checkbox("Celownik 3D (Crosshair)", &showCrosshair_)) texturesDirty_ = true;

        ImGui::Spacing();
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "RES-ATTENTION U-NET 2.5D (12 KANAŁÓW)");
        ImGui::Separator();
        ImGui::SliderFloat("Próg detekcji", &threshold_, 0.15f, 0.95f, "%.2f");

        ImGui::BeginDisabled(preprocNow);
        if (runningNow) {
            ImGui::ProgressBar(engine_->progress(), ImVec2(-1.0f, 28.0f));
        } else {
            if (ImGui::Button("URUCHOM ANALIZĘ 2.5D + 3D", ImVec2(-1.0f, 34.0f))) {
                engine_->runMultimodal25DAsync(scans_, predMasks_, threshold_);
            }
        }
        ImGui::EndDisabled();

        if (hasPrediction_) {
            if (ImGui::Checkbox("Pokaż segmentację AI", &showPredMask_)) texturesDirty_ = true;
            if (hasGtMask_) {
                if (ImGui::Checkbox("Maska Lekarza GT (Zielona)", &showGtMask_)) texturesDirty_ = true;
            }
            if (ImGui::SliderFloat("Przezroczystość 2D", &maskAlpha_, 0.1f, 0.9f)) texturesDirty_ = true;

            ImGui::TextColored(ImVec4(1.0f, 0.30f, 0.30f, 1.0f), "[ET] Aktywny rdzeń guza");
            ImGui::TextColored(ImVec4(1.0f, 0.70f, 0.15f, 1.0f), "[TC] Rdzeń / martwica");
            ImGui::TextColored(ImVec4(0.20f, 0.70f, 1.0f, 1.0f), "[WT] Obrzęk okołoguzowy");

            const auto stats = engine_->lastStats();
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "WOLUMETRIA 3D PODREGIONÓW");
            ImGui::Separator();
            ImGui::Text("ET (Aktywny):  %.2f cm^3 (%zu vox)", stats.etVolumeCm3, stats.etVoxelCount);
            ImGui::Text("TC (Rdzeń):    %.2f cm^3 (%zu vox)", stats.tcVolumeCm3, stats.tcVoxelCount);
            ImGui::Text("WT (Całość):   %.2f cm^3 (%zu vox)", stats.wtVolumeCm3, stats.wtVoxelCount);
            ImGui::Text("Czas 3D:       %.1f ms (%.2f ms/w)", stats.totalInferenceMs, stats.avgSliceMs);

            if (hasGtMask_) {
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1.0f),
                                   "3D Dice -> ET: %.3f | TC: %.3f | WT: %.3f",
                                   dice3D_.et, dice3D_.tc, dice3D_.wt);
            }

            ImGui::Spacing();
            if (ImGui::Button("Eksportuj raport kliniczny JSON", ImVec2(-1.0f, 28.0f))) {
                const std::string tag = (selectedPatientIdx_ >= 0) ? availablePatientLabels_[selectedPatientIdx_] : "custom_scan";
                exportJsonReport("report_" + tag + ".json");
            }
        }
        ImGui::EndChild();

        ImGui::SameLine();

        ImGui::BeginChild("MPRViews", ImVec2(0, 0), true);
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PRZEKROJE WIELOPŁASZCZYZNOWE (MPR) ORAZ WIDOK 3D");
        ImGui::Separator();
        ImGui::Spacing();

        const auto& ref = scans_[activeModality_];
        renderSlicePane("AXIAL (Z)", SlicePlane::Axial, sliceTextures_[0], static_cast<int>(ref.depth()), sliceZ_);
        ImGui::SameLine(0.0f, 20.0f);
        renderSlicePane("SAGITTAL (X)", SlicePlane::Sagittal, sliceTextures_[1], static_cast<int>(ref.width()), sliceX_);

        ImGui::Spacing();
        renderSlicePane("CORONAL (Y)", SlicePlane::Coronal, sliceTextures_[2], static_cast<int>(ref.height()), sliceY_);
        ImGui::SameLine(0.0f, 20.0f);
        render3DPane();

        ImGui::EndChild();

        ImGui::End();

        ImGui::Render();
        int displayW = 0, displayH = 0;
        glfwGetFramebufferSize(window_, &displayW, &displayH);
        glViewport(0, 0, displayW, displayH);
        glClearColor(0.1f, 0.1f, 0.12f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window_);
    }
}