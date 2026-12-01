#pragma once

#include <opencv2/core.hpp>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace exam_hacker::layout {
struct LayoutRegion {
    std::string type;
    cv::Rect bbox; // left, top, width, height
    double confidence = 0.0;
    int iteration = 0;
    std::size_t index = 0;
};
struct LayoutAnalysisOptions {
    std::string pythonExecutable;
    std::filesystem::path workerScript;
    std::filesystem::path modelCache = "/workspace/proj/AI_models/.paddleocr";
    std::string model = "PP-DocLayout_plus-L";
    std::string device = "gpu:0";
    double layoutConfidence = 0.44;
    double overlapThreshold = 0.8;
    std::string mergeBboxes = "small";
    int iterationNum = 5;
};
struct LayoutAnalysisResult {
    std::filesystem::path inputImage;
    std::filesystem::path jsonReport;
    std::filesystem::path previewImage;
    std::filesystem::path iterationDebugDirectory;
    std::vector<LayoutRegion> regions;
    int iterationsRun = 0;
};

/** Persistent PaddleOCR worker plus native iterative layout processing. */
class LayoutAnalysis {
public:
    explicit LayoutAnalysis(LayoutAnalysisOptions options = {});
    ~LayoutAnalysis();
    LayoutAnalysis(const LayoutAnalysis&) = delete;
    LayoutAnalysis& operator=(const LayoutAnalysis&) = delete;
    LayoutAnalysis(LayoutAnalysis&&) noexcept;
    LayoutAnalysis& operator=(LayoutAnalysis&&) noexcept;
    LayoutAnalysisResult analyze(const std::filesystem::path& inputImage) const;
private:
    class PythonWorker;
    LayoutAnalysisOptions options_;
    std::unique_ptr<PythonWorker> worker_;
};
} // namespace exam_hacker::layout
