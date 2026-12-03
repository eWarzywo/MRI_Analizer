#include "InferenceEngine.hpp"
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>
#include <vector>
#include <queue>
#include <algorithm>
#include <array>

InferenceEngine::InferenceEngine(const std::string& modelPath, int numThreads)
    : env_(ORT_LOGGING_LEVEL_WARNING, "MRI_UNet_25D_Engine"),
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

// Normalizacja Z-score pojedynczego przekroju (identyczna jak normalize_channel w Pythonie)
static void normalizeSliceAndCopy(const cv::Mat& slice240, float* dstBuffer) {
    double sum = 0.0;
    size_t count = 0;

    for (int r = 0; r < 240; ++r) {
        const float* row = slice240.ptr<float>(r);
        for (int c = 0; c < 240; ++c) {
            float v = row[c];
            if (v > 0.0f) {
                sum += v;
                ++count;
            }
        }
    }

    if (count == 0) {
        std::fill(dstBuffer, dstBuffer + 240 * 240, 0.0f);
        return;
    }

    const double mean = sum / static_cast<double>(count);
    double sqSum = 0.0;
    for (int r = 0; r < 240; ++r) {
        const float* row = slice240.ptr<float>(r);
        for (int c = 0; c < 240; ++c) {
            float v = row[c];
            if (v > 0.0f) {
                double diff = v - mean;
                sqSum += diff * diff;
            }
        }
    }

    const float invStd = 1.0f / static_cast<float>(std::sqrt(sqSum / static_cast<double>(count)) + 1e-6);
    const float fMean = static_cast<float>(mean);

    for (int r = 0; r < 240; ++r) {
        const float* row = slice240.ptr<float>(r);
        for (int c = 0; c < 240; ++c) {
            float v = row[c];
            dstBuffer[r * 240 + c] = (v > 0.0f) ? ((v - fMean) * invStd) : 0.0f;
        }
    }
}

// Zachowuje wszystkie istotne spójne bryły 3D (>= minVoxels lub zawierające rdzeń TC/ET),
// eliminując drobny szum, ale zachowując guzy wieloogniskowe!
static size_t filterSignificantComponents3D(
    Volume3D& wtMask,
    const Volume3D& tcMask,
    size_t minVoxels = 150
) {
    const size_t w = wtMask.width();
    const size_t h = wtMask.height();
    const size_t d = wtMask.depth();
    const size_t total = w * h * d;

    auto& wtData = wtMask.rawData();
    const auto& tcData = tcMask.rawData();

    std::vector<uint8_t> visited(total, 0);
    std::vector<size_t> keptVoxels;
    std::vector<size_t> currentComponent;
    std::queue<size_t> q;

    const int dx[6] = {1, -1, 0, 0, 0, 0};
    const int dy[6] = {0, 0, 1, -1, 0, 0};
    const int dz[6] = {0, 0, 0, 0, 1, -1};

    for (size_t idx = 0; idx < total; ++idx) {
        if (wtData[idx] > 0.5f && !visited[idx]) {
            currentComponent.clear();
            bool hasCore = false;
            visited[idx] = 1;
            q.push(idx);

            while (!q.empty()) {
                size_t curr = q.front();
                q.pop();
                currentComponent.push_back(curr);
                if (tcData[curr] > 0.5f) {
                    hasCore = true;
                }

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
                        if (wtData[nIdx] > 0.5f && !visited[nIdx]) {
                            visited[nIdx] = 1;
                            q.push(nIdx);
                        }
                    }
                }
            }

            // Zachowujemy ognisko, jeśli ma >= 150 wokseli (0.15 cm^3) LUB zawiera wykryty rdzeń TC
            if (currentComponent.size() >= minVoxels || (hasCore && currentComponent.size() >= 30)) {
                keptVoxels.insert(keptVoxels.end(), currentComponent.begin(), currentComponent.end());
            }
        }
    }

    std::fill(wtData.begin(), wtData.end(), 0.0f);
    for (size_t idx : keptVoxels) {
        wtData[idx] = 1.0f;
    }
    return keptVoxels.size();
}

void InferenceEngine::runMultimodal25DAsync(
    const std::array<Volume3D, 4>& modalities,
    std::array<Volume3D, 3>& outputMasks,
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

    workerThread_ = std::thread([this, &modalities, &outputMasks, threshold, onComplete]() {
        const size_t w = modalities[0].width();
        const size_t h = modalities[0].height();
        const size_t d = modalities[0].depth();
        const auto sp = modalities[0].spacing();

        for (size_t c = 0; c < 3; ++c) {
            outputMasks[c] = Volume3D(w, h, d, sp);
        }

        constexpr int targetH = 240;
        constexpr int targetW = 240;
        constexpr size_t slicePixels = targetH * targetW;

        // Tensor wejściowy: [1, 12, 240, 240]
        std::vector<float> inputTensorValues(12 * slicePixels, 0.0f);
        const std::array<int64_t, 4> inputShape{1, 12, targetH, targetW};
        Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

        const char* inputNames[] = {inputName_.c_str()};
        const char* outputNames[] = {outputName_.c_str()};

        auto tStart = std::chrono::high_resolution_clock::now();

        for (size_t z = 0; z < d; ++z) {
            if (stopRequested_.load()) break;

            const size_t zPrev = (z > 0) ? (z - 1) : 0;
            const size_t zCurr = z;
            const size_t zNext = (z + 1 < d) ? (z + 1) : (d - 1);
            const std::array<size_t, 3> zIndices = {zPrev, zCurr, zNext};

            // Sprawdzamy, czy centralna warstwa FLAIR nie jest pusta
            cv::Mat centerFlair = modalities[3].getFloatSlice(SlicePlane::Axial, zCurr);
            double minVal = 0.0, maxVal = 0.0;
            cv::minMaxLoc(centerFlair, &minVal, &maxVal);

            if (std::abs(maxVal - minVal) > 1e-4) {
                // Składamy 12 kanałów: [zPrev(T1,T1ce,T2,FLAIR), zCurr(T1,T1ce,T2,FLAIR), zNext(T1,T1ce,T2,FLAIR)]
                for (size_t t = 0; t < 3; ++t) {
                    for (size_t m = 0; m < 4; ++m) {
                        cv::Mat rawSlice = modalities[m].getFloatSlice(SlicePlane::Axial, zIndices[t]);
                        cv::Mat resized;
                        if (rawSlice.rows != targetH || rawSlice.cols != targetW) {
                            cv::resize(rawSlice, resized, cv::Size(targetW, targetH), 0, 0, cv::INTER_LINEAR);
                        } else {
                            resized = rawSlice;
                        }
                        const size_t channelIdx = t * 4 + m;
                        normalizeSliceAndCopy(resized, inputTensorValues.data() + channelIdx * slicePixels);
                    }
                }

                Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
                    memInfo,
                    inputTensorValues.data(),
                    inputTensorValues.size(),
                    inputShape.data(),
                    inputShape.size()
                );

                auto outputTensors = session_.Run(
                    Ort::RunOptions{nullptr},
                    inputNames,
                    &inputTensor,
                    1,
                    outputNames,
                    1
                );

                // Wyjście modelu ONNX ma już nałożony Sigmoid -> prawdopodobieństwa [1, 3, 240, 240]
                const float* probs = outputTensors.front().GetTensorData<float>();

                for (size_t c = 0; c < 3; ++c) {
                    const float* chanProbs = probs + c * slicePixels;
                    cv::Mat probMat(targetH, targetW, CV_32F, const_cast<float*>(chanProbs));
                    cv::Mat resizedProb;
                    if (static_cast<int>(h) != targetH || static_cast<int>(w) != targetW) {
                        cv::resize(probMat, resizedProb, cv::Size(static_cast<int>(w), static_cast<int>(h)), 0, 0, cv::INTER_LINEAR);
                    } else {
                        resizedProb = probMat;
                    }

                    // Histereza: niższy próg (0.85 * threshold) dla rdzenia ET/TC, standardowy dla WT
                    const float classThresh = (c < 2) ? (threshold * 0.85f) : threshold;

                    for (size_t y = 0; y < h; ++y) {
                        const float* rowPtr = resizedProb.ptr<float>(static_cast<int>(y));
                        for (size_t x = 0; x < w; ++x) {
                            if (rowPtr[x] >= classThresh) {
                                outputMasks[c].at(x, y, z) = 1.0f;
                            }
                        }
                    }
                }
            }

            progress_.store(static_cast<float>(z + 1) / static_cast<float>(d));
        }

        // 1. Filtrujemy główną spójną masę 3D całego guza (WT)
        filterSignificantComponents3D(outputMasks[2], outputMasks[1], 150);

        // 2. Propagacja hierarchiczna 3D (Core-to-Whole): ET ⊆ TC ⊆ WT
        auto& etData = outputMasks[0].rawData();
        auto& tcData = outputMasks[1].rawData();
        auto& wtData = outputMasks[2].rawData();

        size_t etCount = 0, tcCount = 0, wtCount = 0;
        for (size_t i = 0; i < wtData.size(); ++i) {
            if (wtData[i] < 0.5f) {
                tcData[i] = 0.0f;
                etData[i] = 0.0f;
            } else {
                if (etData[i] > 0.5f) {
                    tcData[i] = 1.0f; // Każdy woksel ET jest częścią TC
                }
            }
            if (etData[i] > 0.5f) ++etCount;
            if (tcData[i] > 0.5f) ++tcCount;
            if (wtData[i] > 0.5f) ++wtCount;
        }

        auto tEnd = std::chrono::high_resolution_clock::now();
        double totalMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();

        double voxelVolCm3 = (static_cast<double>(sp[0]) * sp[1] * sp[2]) / 1000.0;
        stats_.etVoxelCount = etCount;
        stats_.tcVoxelCount = tcCount;
        stats_.wtVoxelCount = wtCount;

        stats_.etVolumeCm3 = static_cast<double>(etCount) * voxelVolCm3;
        stats_.tcVolumeCm3 = static_cast<double>(tcCount) * voxelVolCm3;
        stats_.wtVolumeCm3 = static_cast<double>(wtCount) * voxelVolCm3;

        stats_.totalInferenceMs = totalMs;
        stats_.avgSliceMs = (d > 0) ? (totalMs / static_cast<double>(d)) : 0.0;

        running_.store(false);
        if (onComplete) {
            onComplete(stats_);
        }
    });
}

DiceScores3D InferenceEngine::computeDice3D(
    const std::array<Volume3D, 3>& predMasks,
    const Volume3D& gtLabels
) {
    const auto& gData = gtLabels.rawData();
    const auto& etData = predMasks[0].rawData();
    const auto& tcData = predMasks[1].rawData();
    const auto& wtData = predMasks[2].rawData();

    if (gData.empty() || gData.size() != wtData.size()) return {};

    size_t inter[3] = {0, 0, 0};
    size_t pSum[3] = {0, 0, 0};
    size_t gSum[3] = {0, 0, 0};

    // W prepare_test_volume.py zapisaliśmy etykiety: 1=WT (obrzęk), 2=TC (rdzeń), 3=ET (aktywny rdzeń)
    for (size_t i = 0; i < gData.size(); ++i) {
        int lbl = static_cast<int>(std::round(gData[i]));
        bool gET = (lbl == 3);
        bool gTC = (lbl == 2 || lbl == 3);
        bool gWT = (lbl >= 1);

        bool pET = etData[i] > 0.5f;
        bool pTC = tcData[i] > 0.5f;
        bool pWT = wtData[i] > 0.5f;

        if (pET) ++pSum[0];
        if (gET) ++gSum[0];
        if (pET && gET) ++inter[0];

        if (pTC) ++pSum[1];
        if (gTC) ++gSum[1];
        if (pTC && gTC) ++inter[1];

        if (pWT) ++pSum[2];
        if (gWT) ++gSum[2];
        if (pWT && gWT) ++inter[2];
    }

    auto calc = [](size_t in, size_t p, size_t g) -> double {
        if (p + g == 0) return 1.0;
        return (2.0 * static_cast<double>(in)) / static_cast<double>(p + g);
    };

    DiceScores3D scores;
    scores.et = calc(inter[0], pSum[0], gSum[0]);
    scores.tc = calc(inter[1], pSum[1], gSum[1]);
    scores.wt = calc(inter[2], pSum[2], gSum[2]);
    scores.mean = (scores.et + scores.tc + scores.wt) / 3.0;
    return scores;
}