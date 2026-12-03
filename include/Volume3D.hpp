#pragma once

#include <vector>
#include <array>
#include <cstddef>
#include <opencv2/core.hpp>

enum class SlicePlane {
    Axial,      // Z stałe (widok z góry)
    Sagittal,   // X stałe (widok z boku)
    Coronal     // Y stałe (widok z przodu)
};

class Volume3D {
public:
    Volume3D() = default;
    Volume3D(size_t width, size_t height, size_t depth, std::array<float, 3> spacing = {1.0f, 1.0f, 1.0f});

    // Dostęp do pojedynczego woksela (układ pamięci: z * H * W + y * W + x)
    [[nodiscard]] float at(size_t x, size_t y, size_t z) const;
    float& at(size_t x, size_t y, size_t z);

    [[nodiscard]] size_t width() const noexcept { return width_; }
    [[nodiscard]] size_t height() const noexcept { return height_; }
    [[nodiscard]] size_t depth() const noexcept { return depth_; }
    [[nodiscard]] std::array<float, 3> spacing() const noexcept { return spacing_; }

    std::vector<float>& rawData() noexcept { return data_; }
    [[nodiscard]] const std::vector<float>& rawData() const noexcept { return data_; }

    // Pobranie surowego przekroju 2D (float) do inferencji ML
    [[nodiscard]] cv::Mat getFloatSlice(SlicePlane plane, size_t index) const;

    // Pobranie przekroju 8-bit (0-255) z nałożonym windowingiem do wyświetlenia w GUI
    [[nodiscard]] cv::Mat getDisplaySlice(SlicePlane plane, size_t index, float windowCenter, float windowWidth) const;

    // Normalizacja Z-score dla niezerowych wokseli (zgodna z treningiem BraTS)
    void normalizeZScore();

private:
    size_t width_ = 0;
    size_t height_ = 0;
    size_t depth_ = 0;
    std::array<float, 3> spacing_{1.0f, 1.0f, 1.0f}; // dx, dy, dz w mm
    std::vector<float> data_;
};