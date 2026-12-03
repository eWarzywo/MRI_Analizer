#pragma once

#include "Volume3D.hpp"
#include <onnxruntime_cxx_api.h>
#include <string>
#include <atomic>
#include <thread>
#include <functional>

struct SegmentationStats {
    size_t tumorVoxelCount = 0;
    double volumeCm3 = 0.0;
    double totalInferenceMs = 0.0;
    double avgSliceMs = 0.0;
};

class InferenceEngine {
public:
    explicit InferenceEngine(const std::string& modelPath, int numThreads = 4);
    ~InferenceEngine();

    [[nodiscard]] cv::Mat predictSlice(const cv::Mat& floatSlice, float threshold = 0.5f) const;

    void runVolumeAsync(
        const Volume3D& inputVolume,
        Volume3D& outputMask,
        float threshold = 0.5f,
        std::function<void(const SegmentationStats&)> onComplete = nullptr
    );

    [[nodiscard]] bool isRunning() const noexcept { return running_.load(); }
    [[nodiscard]] float progress() const noexcept { return progress_.load(); }
    [[nodiscard]] SegmentationStats lastStats() const noexcept { return stats_; }

    [[nodiscard]] static double computeDice3D(const Volume3D& pred, const Volume3D& gt);

private:
    Ort::Env env_;
    Ort::SessionOptions sessionOptions_;
    mutable Ort::Session session_;

    std::string inputName_;
    std::string outputName_;

    std::atomic<bool> running_{false};
    std::atomic<bool> stopRequested_{false};
    std::atomic<float> progress_{0.0f};
    SegmentationStats stats_{};
    std::thread workerThread_;
};