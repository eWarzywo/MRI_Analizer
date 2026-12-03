#pragma once

#include "Volume3D.hpp"
#include "InferenceEngine.hpp"
#include <GLFW/glfw3.h>
#include <string>
#include <array>

class AppViewer {
public:
    AppViewer(const std::string& title, int width, int height);
    ~AppViewer();

    void loadPatientData(const std::string& scanPath, const std::string& gtMaskPath, const std::string& modelPath);
    void run();

private:
    void updateTextures();
    void renderSlicePane(const char* label, SlicePlane plane, GLuint texId, int maxIdx, int& currentIdx);
    void exportJsonReport(const std::string& outPath) const;

    GLFWwindow* window_ = nullptr;

    Volume3D scan_;
    Volume3D predMask_;
    Volume3D gtMask_;
    bool hasGtMask_ = false;
    bool hasPrediction_ = false;
    double dice3D_ = 0.0;

    std::unique_ptr<InferenceEngine> engine_;
    std::string currentScanPath_;

    // Indeksy aktualnie przeglądanych warstw (X=Sagittal, Y=Coronal, Z=Axial)
    int sliceX_ = 120;
    int sliceY_ = 120;
    int sliceZ_ = 77;

    // Parametry wyświetlania i modelu
    float windowCenter_ = 1.5f;
    float windowWidth_ = 4.5f;
    float threshold_ = 0.50f;
    float maskAlpha_ = 0.45f;
    bool showPredMask_ = true;
    bool showGtMask_ = false;
    bool showCrosshair_ = true;
    bool texturesDirty_ = true;

    // Trzy tekstury OpenGL dla widoków MPR (0=Axial, 1=Sagittal, 2=Coronal)
    std::array<GLuint, 3> sliceTextures_{0, 0, 0};
};