#include "AppViewer.hpp"
#include "NiftiLoader.hpp"
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <algorithm>
#include <cstdio>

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

    // Ładowanie czcionki systemowej z polskimi znakami (macOS + Windows)
    const std::array<const char*, 4> fontCandidates = {
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
        "C:\\Windows\\Fonts\\arial.ttf"
    };
    static const ImWchar polishRanges[] = {
        0x0020, 0x00FF, // Basic Latin + Latin Supplement
        0x0100, 0x017F, // Latin Extended-A (ą, ć, ę, ł, ń, ó, ś, ź, ż)
        0,
    };

    bool fontLoaded = false;
    for (const char* fontPath : fontCandidates) {
        if (std::filesystem::exists(fontPath)) {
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
}

AppViewer::~AppViewer() {
    glDeleteTextures(3, sliceTextures_.data());
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    if (window_) glfwDestroyWindow(window_);
    glfwTerminate();
}

void AppViewer::loadPatientData(const std::string& scanPath, const std::string& gtMaskPath, const std::string& modelPath) {
    currentScanPath_ = scanPath;
    scan_ = NiftiLoader::load(scanPath);

    sliceX_ = static_cast<int>(scan_.width() / 2);
    sliceY_ = static_cast<int>(scan_.height() / 2);
    sliceZ_ = static_cast<int>(scan_.depth() / 2);

    if (!gtMaskPath.empty()) {
        gtMask_ = NiftiLoader::load(gtMaskPath);
        hasGtMask_ = true;
    }

    engine_ = std::make_unique<InferenceEngine>(modelPath, 4);
    texturesDirty_ = true;
}

void AppViewer::updateTextures() {
    const std::array<SlicePlane, 3> planes = {SlicePlane::Axial, SlicePlane::Sagittal, SlicePlane::Coronal};
    const std::array<int, 3> indices = {sliceZ_, sliceX_, sliceY_};

    for (size_t i = 0; i < 3; ++i) {
        cv::Mat gray = scan_.getDisplaySlice(planes[i], static_cast<size_t>(indices[i]), windowCenter_, windowWidth_);
        cv::Mat rgb;
        cv::cvtColor(gray, rgb, cv::COLOR_GRAY2RGB);

        if (hasPrediction_ && showPredMask_) {
            cv::Mat pMask = predMask_.getFloatSlice(planes[i], static_cast<size_t>(indices[i]));
            for (int r = 0; r < rgb.rows; ++r) {
                auto* rowRgb = rgb.ptr<cv::Vec3b>(r);
                const float* rowM = pMask.ptr<float>(r);
                for (int c = 0; c < rgb.cols; ++c) {
                    if (rowM[c] > 0.5f) {
                        rowRgb[c][0] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][0] * (1.0f - maskAlpha_) + 255.0f * maskAlpha_));
                        rowRgb[c][1] = static_cast<uint8_t>(rowRgb[c][1] * (1.0f - maskAlpha_));
                        rowRgb[c][2] = static_cast<uint8_t>(rowRgb[c][2] * (1.0f - maskAlpha_));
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
                        rowRgb[c][1] = static_cast<uint8_t>(std::min(255.0f, rowRgb[c][1] * (1.0f - maskAlpha_) + 255.0f * maskAlpha_));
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
                cy = static_cast<int>(scan_.depth()) - 1 - sliceZ_;
            } else {
                cx = sliceX_;
                cy = static_cast<int>(scan_.depth()) - 1 - sliceZ_;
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
    ImGui::BeginGroup();
    ImGui::Text("%s (%d / %d)", label, currentIdx, maxIdx - 1);

    const float viewSize = 270.0f;
    ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Image(static_cast<ImTextureID>(texId), ImVec2(viewSize, viewSize));

    if (ImGui::IsItemHovered() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
        ImVec2 mouse = ImGui::GetMousePos();
        float u = std::clamp((mouse.x - p0.x) / viewSize, 0.0f, 0.999f);
        float v = std::clamp((mouse.y - p0.y) / viewSize, 0.0f, 0.999f);

        if (plane == SlicePlane::Axial) {
            sliceX_ = static_cast<int>(u * scan_.width());
            sliceY_ = static_cast<int>(v * scan_.height());
        } else if (plane == SlicePlane::Sagittal) {
            sliceY_ = static_cast<int>(u * scan_.height());
            sliceZ_ = static_cast<int>((1.0f - v) * scan_.depth());
        } else {
            sliceX_ = static_cast<int>(u * scan_.width());
            sliceZ_ = static_cast<int>((1.0f - v) * scan_.depth());
        }
        texturesDirty_ = true;
    }

    if (ImGui::IsItemHovered()) {
        float wheel = ImGui::GetIO().MouseWheel;
        if (std::abs(wheel) > 0.1f) {
            currentIdx = std::clamp(currentIdx + (wheel > 0 ? 1 : -1), 0, maxIdx - 1);
            texturesDirty_ = true;
        }
    }

    ImGui::SetNextItemWidth(viewSize);
    if (ImGui::SliderInt((std::string("##slider_") + label).c_str(), &currentIdx, 0, maxIdx - 1)) {
        texturesDirty_ = true;
    }
    ImGui::EndGroup();
}

void AppViewer::exportJsonReport(const std::string& outPath) const {
    const auto stats = engine_->lastStats();
    std::ofstream out(outPath);
    out << "{\n"
        << "  \"scan_file\": \"" << currentScanPath_ << "\",\n"
        << "  \"dimensions\": [" << scan_.width() << ", " << scan_.height() << ", " << scan_.depth() << "],\n"
        << "  \"voxel_spacing_mm\": [" << scan_.spacing()[0] << ", " << scan_.spacing()[1] << ", " << scan_.spacing()[2] << "],\n"
        << "  \"threshold\": " << threshold_ << ",\n"
        << "  \"tumor_voxels\": " << stats.tumorVoxelCount << ",\n"
        << "  \"tumor_volume_cm3\": " << stats.volumeCm3 << ",\n"
        << "  \"inference_time_ms\": " << stats.totalInferenceMs << ",\n"
        << "  \"dice_score_3d\": " << (hasGtMask_ ? dice3D_ : -1.0) << "\n"
        << "}\n";
}

void AppViewer::run() {
    bool wasRunning = false;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();

        bool runningNow = engine_->isRunning();
        if (wasRunning && !runningNow) {
            hasPrediction_ = true;
            if (hasGtMask_) {
                dice3D_ = InferenceEngine::computeDice3D(predMask_, gtMask_);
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

        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("MRI Brain Tumor Volumetric Analyzer (C++20 / ONNX Runtime)", nullptr,
                     ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse);

        ImGui::BeginChild("ControlPanel", ImVec2(345, 0), true);
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PANEL DIAGNOSTYCZNY AI");
        ImGui::Separator();
        ImGui::Text("Plik: %s", currentScanPath_.c_str());
        ImGui::Text("Wymiary: %zu x %zu x %zu", scan_.width(), scan_.height(), scan_.depth());
        ImGui::Text("Woksel: %.1f x %.1f x %.1f mm", scan_.spacing()[0], scan_.spacing()[1], scan_.spacing()[2]);

        ImGui::Spacing();
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PARAMETRY OBRAZU (WINDOWING)");
        ImGui::Separator();
        if (ImGui::SliderFloat("Jasność (Center)", &windowCenter_, -1.0f, 4.0f)) texturesDirty_ = true;
        if (ImGui::SliderFloat("Kontrast (Width)", &windowWidth_, 0.5f, 8.0f)) texturesDirty_ = true;
        if (ImGui::Checkbox("Celownik 3D (Crosshair)", &showCrosshair_)) texturesDirty_ = true;

        ImGui::Spacing();
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "SEGMENTACJA U-NET (ONNX)");
        ImGui::Separator();
        ImGui::SliderFloat("Próg pewności", &threshold_, 0.10f, 0.99f, "%.2f");

        if (runningNow) {
            ImGui::ProgressBar(engine_->progress(), ImVec2(-1.0f, 28.0f));
        } else {
            if (ImGui::Button("URUCHOM ANALIZĘ 3D", ImVec2(-1.0f, 34.0f))) {
                engine_->runVolumeAsync(scan_, predMask_, threshold_);
            }
        }

        if (hasPrediction_) {
            if (ImGui::Checkbox("Maska AI (Czerwona)", &showPredMask_)) texturesDirty_ = true;
            if (hasGtMask_) {
                if (ImGui::Checkbox("Maska Lekarza GT (Zielona)", &showGtMask_)) texturesDirty_ = true;
            }
            if (ImGui::SliderFloat("Przezroczystość", &maskAlpha_, 0.1f, 0.9f)) texturesDirty_ = true;

            const auto stats = engine_->lastStats();
            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "WYNIKI WOLUMETRII 3D");
            ImGui::Separator();
            ImGui::Text("Woksele guza:  %zu", stats.tumorVoxelCount);
            ImGui::Text("Objętość guza: %.2f cm^3", stats.volumeCm3);
            ImGui::Text("Czas 3D:       %.1f ms", stats.totalInferenceMs);
            ImGui::Text("Śr. czas/warstwa: %.2f ms", stats.avgSliceMs);
            if (hasGtMask_) {
                ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1.0f), "Dice Score 3D: %.4f", dice3D_);
            }

            ImGui::Spacing();
            if (ImGui::Button("Eksportuj raport JSON", ImVec2(-1.0f, 28.0f))) {
                exportJsonReport("report.json");
            }
        }
        ImGui::EndChild();

        ImGui::SameLine();

        ImGui::BeginChild("MPRViews", ImVec2(0, 0), true);
        ImGui::TextColored(ImVec4(0.3f, 0.8f, 1.0f, 1.0f), "PRZEKROJE WIELOPŁASZCZYZNOWE (MPR) — Kliknij lub użyj scrolla");
        ImGui::Separator();
        ImGui::Spacing();

        renderSlicePane("AXIAL (Z)", SlicePlane::Axial, sliceTextures_[0], static_cast<int>(scan_.depth()), sliceZ_);
        ImGui::SameLine(0.0f, 20.0f);
        renderSlicePane("SAGITTAL (X)", SlicePlane::Sagittal, sliceTextures_[1], static_cast<int>(scan_.width()), sliceX_);

        ImGui::Spacing();
        renderSlicePane("CORONAL (Y)", SlicePlane::Coronal, sliceTextures_[2], static_cast<int>(scan_.height()), sliceY_);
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