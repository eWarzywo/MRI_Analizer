#pragma once

#include "Volume3D.hpp"
#include "InferenceEngine.hpp"
#include "Viewport3D.hpp"
#include <GLFW/glfw3.h>
#include <string>
#include <vector>
#include <array>
#include <memory>
#include <thread>
#include <atomic>
#include <mutex>

class AppViewer {
public:
    AppViewer(const std::string& title, int width, int height);
    ~AppViewer();

    void initWithDirectory(const std::string& baseDir, const std::string& scansDir, const std::string& modelPath);
    void loadPatientMultimodal(const std::string& patientPrefix);
    void loadCustomNiftiFile(const std::string& filePath);
    void run();

private:
    void scanAvailablePatients(const std::string& scansDir);
    void openCustomFileDialog();
    void openDicomImportDialog();
    void startClinicalPreprocessingAsync(const std::string& inputTarget);
    void updateTextures();
    void renderSlicePane(const char* label, SlicePlane plane, GLuint texId, int maxIdx, int& currentIdx);
    void render3DPane();
    void exportJsonReport(const std::string& outPath) const;

    GLFWwindow* window_ = nullptr;

    std::string baseDir_;
    std::string scansDir_;

    std::vector<std::string> availablePatientPrefixes_;
    std::vector<std::string> availablePatientLabels_;
    int selectedPatientIdx_ = 0;

    std::array<Volume3D, 4> scans_;
    int activeModality_ = 3;

    std::array<Volume3D, 3> predMasks_;
    Volume3D gtMask_;

    bool hasGtMask_ = false;
    bool hasPrediction_ = false;
    bool isSingleModalityFallback_ = false;
    DiceScores3D dice3D_{};

    std::unique_ptr<InferenceEngine> engine_;
    std::unique_ptr<Viewport3D> viewport3D_;
    std::string patientPrefix_;
    std::string loadStatusMsg_;

    // Wątek do konwersji DICOM -> NIfTI + Skull-Stripping w tle
    std::thread preprocThread_;
    std::atomic<bool> preprocessing_{false};
    std::mutex preprocMutex_;
    std::string preprocResultPath_;
    std::string preprocErrorMsg_;

    int sliceX_ = 120;
    int sliceY_ = 120;
    int sliceZ_ = 77;

    float windowCenter_ = 1.2f;
    float windowWidth_ = 4.0f;
    float threshold_ = 0.60f;
    float maskAlpha_ = 0.48f;
    bool showPredMask_ = true;
    bool showGtMask_ = false;
    bool showCrosshair_ = true;
    bool texturesDirty_ = true;

    float brain3DAlpha_ = 0.16f;
    float tumor3DAlpha_ = 0.85f;
    bool autoRotate3D_ = false;

    std::array<GLuint, 3> sliceTextures_{0, 0, 0};
};