#pragma once

#include "Volume3D.hpp"
#include <array>
#include <vector>
#include <cstdint>

class Viewport3D {
public:
    Viewport3D(int width = 460, int height = 460);
    ~Viewport3D();

    void buildBrainMesh(const Volume3D& brainVol);
    void buildTumorMeshes(const std::array<Volume3D, 3>& predMasks, const Volume3D* gtMask = nullptr);

    void render(
        float brainAlpha = 0.16f,
        float tumorAlpha = 0.85f,
        bool showPred = true,
        bool showGt = false,
        bool autoRotate = false,
        float deltaTime = 0.016f
    );

    void onMouseDrag(float dx, float dy);
    void onMouseScroll(float wheelDelta);
    void resetCamera();

    [[nodiscard]] unsigned int textureId() const noexcept { return colorTex_; }
    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] bool hasTumorMesh() const noexcept { return !tumorVertices_.empty(); }

private:
    struct Vertex3D {
        float px, py, pz;
        float nx, ny, nz;
        float r, g, b, a;
    };

    void initGL();
    void extractSurfaceMesh(
        const Volume3D& vol,
        float threshold,
        int step,
        float r, float g, float b, float a,
        std::vector<Vertex3D>& outVerts,
        const Volume3D* excludeMask = nullptr
    );

    int width_ = 460;
    int height_ = 460;

    unsigned int fbo_ = 0;
    unsigned int colorTex_ = 0;
    unsigned int depthRbo_ = 0;
    unsigned int shaderProgram_ = 0;

    unsigned int brainVao_ = 0, brainVbo_ = 0;
    unsigned int tumorVao_ = 0, tumorVbo_ = 0;
    unsigned int gtVao_ = 0, gtVbo_ = 0;

    std::vector<Vertex3D> brainVertices_;
    std::vector<Vertex3D> tumorVertices_;
    std::vector<Vertex3D> gtVertices_;

    float yawDeg_ = 38.0f;
    float pitchDeg_ = 22.0f;
    float distance_ = 2.35f;
};