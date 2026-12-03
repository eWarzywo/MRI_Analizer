#include "InferenceEngine.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <vector>
#include <queue>
#include <cstring>
#include <array>

InferenceEngine::InferenceEngine(const std::string& modelPath, int numThreads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "MRI_UNet_Engine"),
      sessionOptions_(),
      session_(nullptr) {

    sessionOptions_.SetIntraOpNumThreads(numThreads);
    sessionOptions_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
    std::wstring wModelPath(modelPath.begin(), modelPath.end());
    session_ = Ort::Session(env_, wModelPath.c_str(), sessionOptions_);
#else
    session_ = Ort::Session(env_, modelPath.c_str(), sessionOptions_);
#endif

    Ort::AllocatorWithDefaultOptions allocator;
    auto inNamePtr = session_.GetInputNameAllocated(0, allocator);
    auto outNamePtr = session_.GetOutputNameAllocated(0, allocator);
    inputName_ = inNamePtr.get();
    outputName_ = outNamePtr.get();
}

InferenceEngine::~InferenceEngine() {
    stopRequested_.store(true);
    if (workerThread_.joinable()) {
        workerThread_.join();
    }
}

cv::Mat InferenceEngine::predictSlice(const cv::Mat& floatSlice, float threshold) const {
    constexpr int targetH = 240;
    constexpr int targetW = 240;

    cv::Mat resized;
    if (floatSlice.rows != targetH || floatSlice.cols != targetW) {
        cv::resize(floatSlice, resized, cv::Size(targetW, targetH), 0, 0, cv::INTER_LINEAR);
    } else {
        resized = floatSlice.isContinuous() ? floatSlice : floatSlice.clone();
    }

    std::vector<float> inputTensorValues(targetH * targetW);
    std::memcpy(inputTensorValues.data(), resized.ptr<float>(), inputTensorValues.size() * sizeof(float));

    const std::array<int64_t, 4> inputShape{1, 1, targetH, targetW};
    Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        inputTensorValues.data(),
        inputTensorValues.size(),
        inputShape.data(),
        inputShape.size()
    );

    const char* inputNames[] = {inputName_.c_str()};
    const char* outputNames[] = {outputName_.c_str()};

    auto outputTensors = session_.Run(
        Ort::RunOptions{nullptr},
        inputNames,
        &inputTensor,
        1,
        outputNames,
        1
    );

    const float* logits = outputTensors.front().GetTensorData<float>();

    cv::Mat mask(targetH, targetW, CV_8U);
    for (int r = 0; r < targetH; ++r) {
        uint8_t* dstRow = mask.ptr<uint8_t>(r);
        for (int c = 0; c < targetW; ++c) {
            float logit = logits[r * targetW + c];
            float prob = 1.0f / (1.0f + std::exp(-logit));
            dstRow[c] = (prob >= threshold) ? 1 : 0;
        }
    }

    if (floatSlice.rows != targetH || floatSlice.cols != targetW) {
        cv::Mat origSizeMask;
        cv::resize(mask, origSizeMask, floatSlice.size(), 0, 0, cv::INTER_NEAREST);
        return origSizeMask;
    }

    return mask;
}

// Zachowuje największą spójną bryłę 3D (6-sąsiedztwo), eliminując fałszywe detekcje w pniu mózgu
static size_t keepLargestComponent3D(Volume3D& mask) {
    const size_t w = mask.width();
    const size_t h = mask.height();
    const size_t d = mask.depth();
    const size_t total = w * h * d;
    auto& data = mask.rawData();

    std::vector<uint8_t> visited(total, 0);
    std::vector<size_t> bestComponent;
    std::vector<size_t> currentComponent;
    std::queue<size_t> q;

    const int dx[6] = {1, -1, 0, 0, 0, 0};
    const int dy[6] = {0, 0, 1, -1, 0, 0};
    const int dz[6] = {0, 0, 0, 0, 1, -1};

    for (size_t idx = 0; idx < total; ++idx) {
        if (data[idx] > 0.5f && !visited[idx]) {
            currentComponent.clear();
            visited[idx] = 1;
            q.push(idx);

            while (!q.empty()) {
                size_t curr = q.front();
                q.pop();
                currentComponent.push_back(curr);

                size_t cz = curr / (w * h);
                size_t rem = curr % (w * h);
                size_t cy = rem / w;
                size_t cx = rem % w;

                for (int dir = 0; dir < 6; ++dir) {
                    int nx = static_cast<int>(cx) + dx[dir];
                    int ny = static_cast<int>(cy) + dy[dir];
                    int nz = static_cast<int>(cz) + dz[dir];

                    if (nx >= 0 && nx < static_cast<int>(w) &&
                        ny >= 0 && ny < static_cast<int>(h) &&
                        nz >= 0 && nz < static_cast<int>(d)) {
                        size_t nIdx = static_cast<size_t>(nz) * (w * h) +
                                      static_cast<size_t>(ny) * w +
                                      static_cast<size_t>(nx);
                        if (data[nIdx] > 0.5f && !visited[nIdx]) {
                            visited[nIdx] = 1;
                            q.push(nIdx);
                        }
                    }
                }
            }

            if (currentComponent.size() > bestComponent.size()) {
                bestComponent = std::move(currentComponent);
            }
        }
    }

    std::fill(data.begin(), data.end(), 0.0f);
    for (size_t idx : bestComponent) {
        data[idx] = 1.0f;
    }
    return bestComponent.size();
}

void InferenceEngine::runVolumeAsync(
    const Volume3D& inputVolume,
    Volume3D& outputMask,
    float threshold,
    std::function<void(const SegmentationStats&)> onComplete
) {
    if (running_.load()) return;

    if (workerThread_.joinable()) {
        workerThread_.join();
    }

    stopRequested_.store(false);
    running_.store(true);
    progress_.store(0.0f);

    workerThread_ = std::thread([this, &inputVolume, &outputMask, threshold, onComplete]() {
        const size_t w = inputVolume.width();
        const size_t h = inputVolume.height();
        const size_t d = inputVolume.depth();
        const auto sp = inputVolume.spacing();

        outputMask = Volume3D(w, h, d, sp);

        auto tStart = std::chrono::high_resolution_clock::now();

        for (size_t z = 0; z < d; ++z) {
            if (stopRequested_.load()) break;

            cv::Mat slice = inputVolume.getFloatSlice(SlicePlane::Axial, z);

            double minVal = 0.0, maxVal = 0.0;
            cv::minMaxLoc(slice, &minVal, &maxVal);
            if (std::abs(maxVal - minVal) > 1e-4) {
                cv::Mat predMask = predictSlice(slice, threshold);

                cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
                cv::morphologyEx(predMask, predMask, cv::MORPH_OPEN, kernel);

                for (size_t y = 0; y < h; ++y) {
                    const uint8_t* rowPtr = predMask.ptr<uint8_t>(static_cast<int>(y));
                    for (size_t x = 0; x < w; ++x) {
                        if (rowPtr[x] > 0) {
                            outputMask.at(x, y, z) = 1.0f;
                        }
                    }
                }
            }

            progress_.store(static_cast<float>(z + 1) / static_cast<float>(d));
        }

        // Post-processing 3D: zostawiamy główną masę guza
        size_t totalTumorVoxels = keepLargestComponent3D(outputMask);

        auto tEnd = std::chrono::high_resolution_clock::now();
        double totalMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

        double voxelVolMm3 = static_cast<double>(sp[0]) * sp[1] * sp[2];
        stats_.tumorVoxelCount = totalTumorVoxels;
        stats_.volumeCm3 = (static_cast<double>(totalTumorVoxels) * voxelVolMm3) / 1000.0;
        stats_.totalInferenceMs = totalMs;
        stats_.avgSliceMs = (d > 0) ? (totalMs / static_cast<double>(d)) : 0.0;

        running_.store(false);
        if (onComplete) {
            onComplete(stats_);
        }
    });
}

double InferenceEngine::computeDice3D(const Volume3D& pred, const Volume3D& gt) {
    const auto& pData = pred.rawData();
    const auto& gData = gt.rawData();
    if (pData.size() != gData.size() || pData.empty()) return 0.0;

    size_t inter = 0, pSum = 0, gSum = 0;
    for (size_t i = 0; i < pData.size(); ++i) {
        bool p = pData[i] > 0.5f;
        bool g = gData[i] > 0.5f;
        if (p) ++pSum;
        if (g) ++gSum;
        if (p && g) ++inter;
    }
    if (pSum + gSum == 0) return 1.0;
    return (2.0 * static_cast<double>(inter)) / static_cast<double>(pSum + gSum);
}