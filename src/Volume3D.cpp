#include "Volume3D.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

Volume3D::Volume3D(size_t width, size_t height, size_t depth, std::array<float, 3> spacing)
    : width_(width), height_(height), depth_(depth), spacing_(spacing), data_(width * height * depth, 0.0f) {}

float Volume3D::at(size_t x, size_t y, size_t z) const {
    return data_[z * (width_ * height_) + y * width_ + x];
}

float& Volume3D::at(size_t x, size_t y, size_t z) {
    return data_[z * (width_ * height_) + y * width_ + x];
}

cv::Mat Volume3D::getFloatSlice(SlicePlane plane, size_t index) const {
    if (plane == SlicePlane::Axial) {
        if (index >= depth_) throw std::out_of_range("Indeks Axial poza zakresem");
        cv::Mat slice(static_cast<int>(height_), static_cast<int>(width_), CV_32F);
        for (size_t y = 0; y < height_; ++y) {
            for (size_t x = 0; x < width_; ++x) {
                slice.at<float>(static_cast<int>(y), static_cast<int>(x)) = at(x, y, index);
            }
        }
        return slice;
    }
    if (plane == SlicePlane::Sagittal) {
        if (index >= width_) throw std::out_of_range("Indeks Sagittal poza zakresem");
        cv::Mat slice(static_cast<int>(depth_), static_cast<int>(height_), CV_32F);
        for (size_t z = 0; z < depth_; ++z) {
            for (size_t y = 0; y < height_; ++y) {
                // Odwracamy oś Z, aby góra głowy była na górze ekranu
                slice.at<float>(static_cast<int>(depth_ - 1 - z), static_cast<int>(y)) = at(index, y, z);
            }
        }
        return slice;
    }
    // Coronal
    if (index >= height_) throw std::out_of_range("Indeks Coronal poza zakresem");
    cv::Mat slice(static_cast<int>(depth_), static_cast<int>(width_), CV_32F);
    for (size_t z = 0; z < depth_; ++z) {
        for (size_t x = 0; x < width_; ++x) {
            slice.at<float>(static_cast<int>(depth_ - 1 - z), static_cast<int>(x)) = at(x, index, z);
        }
    }
    return slice;
}

cv::Mat Volume3D::getDisplaySlice(SlicePlane plane, size_t index, float windowCenter, float windowWidth) const {
    cv::Mat fSlice = getFloatSlice(plane, index);
    cv::Mat out(fSlice.rows, fSlice.cols, CV_8U);

    const float low = windowCenter - windowWidth * 0.5f;
    const float invWidth = (windowWidth > 1e-5f) ? (255.0f / windowWidth) : 1.0f;

    for (int r = 0; r < fSlice.rows; ++r) {
        const float* srcRow = fSlice.ptr<float>(r);
        uint8_t* dstRow = out.ptr<uint8_t>(r);
        for (int c = 0; c < fSlice.cols; ++c) {
            float val = (srcRow[c] - low) * invWidth;
            dstRow[c] = static_cast<uint8_t>(std::clamp(val, 0.0f, 255.0f));
        }
    }
    return out;
}

void Volume3D::normalizeZScore() {
    double sum = 0.0;
    size_t count = 0;
    for (float v : data_) {
        if (std::abs(v) > 1e-6f) {
            sum += v;
            ++count;
        }
    }
    if (count == 0) return;

    const double mean = sum / static_cast<double>(count);
    double sqSum = 0.0;
    for (float v : data_) {
        if (std::abs(v) > 1e-6f) {
            double diff = v - mean;
            sqSum += diff * diff;
        }
    }
    const double stdDev = std::sqrt(sqSum / static_cast<double>(count));
    if (stdDev < 1e-6) return;

    for (float& v : data_) {
        if (std::abs(v) > 1e-6f) {
            v = static_cast<float>((v - mean) / stdDev);
        }
    }
}