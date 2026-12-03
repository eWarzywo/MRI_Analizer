#pragma once

#include "Volume3D.hpp"
#include <onnxruntime_cxx_api.h>
#include <string>
#include <array>
#include <atomic>
#include <thread>
#include <functional>

struct SegmentationStats {
    size_t etVoxelCount = 0;
    size_t tcVoxelCount = 0;
    size_t wtVoxelCount = 0;

    double etVolumeCm3 = 0.0;
    double tcVolumeCm3 = 0.0;
    double wtVolumeCm3 = 0.0;

    double totalInferenceMs = 0.0;
    double avgSliceMs = 0.0;
};

struct DiceScores3D {
    double et = 0.0;
    double tc = 0.0;
    double wt = 0.0;
    double mean = 0.0;
};

class InferenceEngine {
public:
    explicit InferenceEngine(const std::string& modelPath, int numThreads = 4);
    ~InferenceEngine();

    // Uruchamia multimodalną inferencję 2.5D (T1, T1ce, T2, FLAIR -> ET, TC, WT)
    void runMultimodal25DAsync(
        const std::array<Volume3D, 4>& modalities,
        std::array<Volume3D, 3>& outputMasks, // [0]=ET, [1]=TC, [2]=WT
        float threshold = 0.5f,
        std::function<void(const SegmentationStats&)> onComplete = nullptr
    );

    [[nodiscard]] bool isRunning() const noexcept { return running_.load(); }
    [[nodiscard]] float progress() const noexcept { return progress_.load(); }
    [[nodiscard]] SegmentationStats lastStats() const noexcept { return stats_; }

    [[nodiscard]] static DiceScores3D computeDice3D(
        const std::array<Volume3D, 3>& predMasks,
        const Volume3D& gtLabels // 1=WT, 2=TC, 3=ET
    );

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