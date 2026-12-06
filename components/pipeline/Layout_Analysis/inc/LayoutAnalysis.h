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
    std::filesystem::path finalMaskedImage;
    std::filesystem::path iterationDebugDirectory;
    std::vector<LayoutRegion> regions;
    int iterationsRun = 0;
};

/** Persistent PaddleOCR worker plus native iterative layout processing. */
class LayoutAnalysis {
public:
    /**
     * @brief LayoutAnalysis::LayoutAnalysis(LayoutAnalysisOptions) Starts the persistent PaddleOCR worker.
     * @param options Model, device, filtering, and worker configuration.
     * @return None; construction throws if the worker cannot be initialized.
     */
    explicit LayoutAnalysis(LayoutAnalysisOptions options = {});

    /**
     * @brief LayoutAnalysis::~LayoutAnalysis() Stops the persistent Python worker.
     * @return None.
     */
    ~LayoutAnalysis();

    /**
     * @brief LayoutAnalysis::LayoutAnalysis(const LayoutAnalysis&) Disables copying of worker ownership.
     * @param other Source instance that would otherwise be copied.
     * @return None; copying is unavailable.
     */
    LayoutAnalysis(const LayoutAnalysis&) = delete;

    /**
     * @brief LayoutAnalysis::operator=(const LayoutAnalysis&) Disables copy assignment of worker ownership.
     * @param other Source instance that would otherwise be assigned.
     * @return A reference to this instance; the operation is unavailable.
     */
    LayoutAnalysis& operator=(const LayoutAnalysis&) = delete;

    /**
     * @brief LayoutAnalysis::LayoutAnalysis(LayoutAnalysis&&) Transfers ownership from another instance.
     * @param other Instance whose worker and configuration are moved.
     * @return A newly constructed LayoutAnalysis instance.
     */
    LayoutAnalysis(LayoutAnalysis&&) noexcept;

    /**
     * @brief LayoutAnalysis::operator=(LayoutAnalysis&&) Transfers ownership from another instance.
     * @param other Instance whose worker and configuration are moved.
     * @return A reference to this instance.
     */
    LayoutAnalysis& operator=(LayoutAnalysis&&) noexcept;

    /**
     * @brief LayoutAnalysis::analyze(const std::filesystem::path&) Detects and saves layout regions for an image.
     * @param inputImage Path to the source image to analyze.
     * @return Paths and metadata for the generated report, preview, final masked
     *         image, debug images, and accepted regions.
     */
    LayoutAnalysisResult analyze(const std::filesystem::path& inputImage) const;
private:
    class PythonWorker;
    LayoutAnalysisOptions options_;
    std::unique_ptr<PythonWorker> worker_;
};
} // namespace exam_hacker::layout
