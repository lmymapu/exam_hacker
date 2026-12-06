#include "LayoutAnalysis.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace exam_hacker::layout {
namespace fs = std::filesystem;
namespace {
/**
 * @brief jsonString Escapes a string for safe insertion into a JSON document.
 * @param value Source text to encode.
 * @return A quoted JSON string with control characters escaped.
 */
std::string jsonString(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        switch (c) {
        case '"': out << "\\\""; break;
        case '\\': out << "\\\\"; break;
        case '\b': out << "\\b"; break;
        case '\f': out << "\\f"; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (c < 0x20) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c) << std::dec;
            else out << static_cast<char>(c);
        }
    }
    out << '"';
    return out.str();
}
/**
 * @brief token Replaces filename-unsafe characters with underscores.
 * @param s Model or region label to make safe for an output filename.
 * @return A filename-safe version of the input token.
 */
std::string token(std::string s) {
    for (char& c : s) if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_' && c != '.') c = '_';
    return s;
}
/**
 * @brief number Formats a finite floating-point value for JSON output.
 * @param n Value to format.
 * @return A compact decimal representation, or zero when n is not finite.
 */
std::string number(double n) {
    if (!std::isfinite(n)) return "0";
    std::ostringstream out; out << std::setprecision(10) << n; return out.str();
}
/**
 * @brief bboxJson Serializes a rectangle as left, top, right, and bottom coordinates.
 * @param r Rectangle whose edges are serialized.
 * @return A four-element JSON array.
 */
std::string bboxJson(const cv::Rect& r) {
    return "[" + std::to_string(r.x) + ", " + std::to_string(r.y) + ", " +
           std::to_string(r.x + r.width) + ", " + std::to_string(r.y + r.height) + "]";
}
/**
 * @brief regionJson Serializes one accepted layout region and its metadata.
 * @param r Region to serialize, including its globally unique index.
 * @return A JSON object containing the index, type, box, confidence, and iteration.
 */
std::string regionJson(const LayoutRegion& r) {
    return "{\"index\": " + std::to_string(r.index) + ", \"type\": " + jsonString(r.type) + ", \"bbox\": " + bboxJson(r.bbox) +
           ", \"confidence\": " + number(r.confidence) + ", \"iteration\": " + std::to_string(r.iteration) + "}";
}
/**
 * @brief writeRegions Writes a JSON array's region objects to a stream.
 * @param out Destination stream.
 * @param regions Regions to serialize, in their current order.
 * @param indent Prefix written before each object.
 * @return None; data is appended to out.
 */
void writeRegions(std::ostream& out, const std::vector<LayoutRegion>& regions, const char* indent) {
    for (std::size_t i = 0; i < regions.size(); ++i)
        out << indent << regionJson(regions[i]) << (i + 1 == regions.size() ? "\n" : ",\n");
}
/**
 * @brief intersectionOverArea Measures a new box's overlap relative to an old box.
 * @param newer Candidate box from the current inference pass.
 * @param old Box accepted in the preceding pass.
 * @return Intersection area divided by old-box area, or zero for an empty old box.
 */
double intersectionOverArea(const cv::Rect& newer, const cv::Rect& old) {
    const double area = static_cast<double>(old.width) * old.height;
    if (area <= 0.0) return 0.0;
    return static_cast<double>((newer & old).area()) / area;
}
/**
 * @brief iterationStem Creates a zero-padded name for one debug iteration.
 * @param i One-based iteration number.
 * @return A name such as iteration_01.
 */
std::string iterationStem(int i) {
    std::ostringstream out; out << "iteration_" << std::setw(2) << std::setfill('0') << i; return out.str();
}
/**
 * @brief regionFilename Builds the required PNG filename for a predicted region.
 * @param region Accepted region whose type, iteration, index, and coordinates are encoded.
 * @return A sanitized region filename ending in .png.
 */
std::string regionFilename(const LayoutRegion& region) {
    const int x1 = region.bbox.x;
    const int y1 = region.bbox.y;
    const int x2 = x1 + region.bbox.width;
    const int y2 = y1 + region.bbox.height;
    return "region_" + token(region.type) + "_iter=" + std::to_string(region.iteration) +
           "_index=" + std::to_string(region.index) + "_bbox=" + std::to_string(x1) + "-" +
           std::to_string(y1) + "-" + std::to_string(x2) + "-" + std::to_string(y2) + ".png";
}
/**
 * @brief requireWrite Creates the parent directory for a requested output path.
 * @param path Output path whose parent must exist.
 * @param what Human-readable description used in an error message.
 * @return None; throws when the required directory cannot be created.
 */
void requireWrite(const fs::path& path, const std::string& what) {
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path());
    if (!path.empty() && !fs::exists(path.parent_path().empty() ? fs::path(".") : path.parent_path()))
        throw std::runtime_error("Could not create output directory for " + what);
}
} // namespace

class LayoutAnalysis::PythonWorker {
public:
    /**
     * @brief PythonWorker::PythonWorker Starts Python and waits for model initialization.
     * @param options Configuration passed to the worker before importing PaddleOCR.
     * @return None; construction throws if the worker fails to become ready.
     */
    explicit PythonWorker(const LayoutAnalysisOptions& options) {
        if (options.pythonExecutable.empty()) throw std::invalid_argument("Python executable is empty");
        if (options.workerScript.empty() || !fs::is_regular_file(options.workerScript))
            throw std::runtime_error("Layout worker script does not exist: " + options.workerScript.string());
        int toChild[2], fromChild[2];
        if (pipe(toChild) != 0 || pipe(fromChild) != 0) throw std::runtime_error("Could not create Python worker pipes");
        pid_ = fork();
        if (pid_ < 0) throw std::runtime_error("Could not start Python worker process");
        if (pid_ == 0) {
            dup2(toChild[0], STDIN_FILENO); dup2(fromChild[1], STDOUT_FILENO);
            close(toChild[0]); close(toChild[1]); close(fromChild[0]); close(fromChild[1]);
            const auto py = options.pythonExecutable;
            const auto script = options.workerScript.string();
            const auto model = options.model;
            const auto device = options.device;
            const auto threshold = number(options.layoutConfidence);
            const auto merge = options.mergeBboxes;
            const auto cache = options.modelCache.string();
            execlp(py.c_str(), py.c_str(), "-u", script.c_str(), "--model", model.c_str(), "--device", device.c_str(),
                   "--threshold", threshold.c_str(), "--merge-bboxes", merge.c_str(), "--model-cache", cache.c_str(),
                   static_cast<char*>(nullptr));
            _exit(127);
        }
        close(toChild[0]); close(fromChild[1]);
        input_ = fdopen(toChild[1], "w"); output_ = fdopen(fromChild[0], "r");
        if (!input_ || !output_) { stop(); throw std::runtime_error("Could not open Python worker streams"); }
        const std::string startup = readLine();
        if (startup != "READY") { stop(); throw std::runtime_error("PaddleOCR worker failed to initialize: " + startup); }
    }

    /**
     * @brief PythonWorker::~PythonWorker Requests worker shutdown and reaps the child.
     * @return None.
     */
    ~PythonWorker() { stop(); }

    /**
     * @brief PythonWorker::predict Requests layout inference for one image file.
     * @param image Input image path sent to the already initialized model.
     * @param hasResult Output flag set when the worker returned a prediction object.
     * @return Tuples containing each label, confidence, and floating-point box.
     */
    std::vector<std::tuple<std::string, double, std::array<double, 4>>> predict(const fs::path& image, bool& hasResult) const {
        const std::string path = fs::absolute(image).string();
        if (path.find_first_of("\r\n") != std::string::npos) throw std::runtime_error("Image path cannot contain newline characters");
        if (std::fprintf(input_, "%s\n", path.c_str()) < 0 || std::fflush(input_) != 0)
            throw std::runtime_error("Failed to send inference request to Python worker");
        std::string reply = readLine();
        if (reply.rfind("ERROR\t", 0) == 0) throw std::runtime_error("PaddleOCR inference failed: " + reply.substr(6));
        if (reply == "NO_RESULT") { hasResult = false; return {}; }
        if (reply.rfind("OK\t", 0) != 0) throw std::runtime_error("Invalid response from Python worker: " + reply);
        hasResult = true;
        std::size_t count = 0;
        try { count = static_cast<std::size_t>(std::stoul(reply.substr(3))); }
        catch (...) { throw std::runtime_error("Invalid region count from Python worker"); }
        std::vector<std::tuple<std::string, double, std::array<double, 4>>> regions;
        regions.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::string row = readLine();
            std::array<std::string, 6> fields;
            std::size_t start = 0;
            for (int f = 0; f < 5; ++f) {
                const auto tab = row.find('\t', start);
                if (tab == std::string::npos) throw std::runtime_error("Malformed region row from Python worker");
                fields[f] = row.substr(start, tab - start); start = tab + 1;
            }
            fields[5] = row.substr(start);
            try {
                std::array<double, 4> box{};
                for (int j = 0; j < 4; ++j) box[j] = std::stod(fields[j + 2]);
                regions.emplace_back(fields[0], std::stod(fields[1]), box);
            } catch (...) { throw std::runtime_error("Invalid numeric value in Python worker response"); }
        }
        return regions;
    }
private:
    /**
     * @brief PythonWorker::readLine Reads one newline-terminated worker response.
     * @return The response text without its line terminator.
     */
    std::string readLine() const {
        std::string line;
        int c;
        while ((c = std::fgetc(output_)) != EOF && c != '\n') line.push_back(static_cast<char>(c));
        if (c == EOF) throw std::runtime_error("Python worker closed its output (exit status " + std::to_string(childStatus()) + ")");
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return line;
    }

    /**
     * @brief PythonWorker::childStatus Checks whether the worker process has exited.
     * @return The child's exit code when available, otherwise -1.
     */
    int childStatus() const {
        int status = 0;
        if (pid_ > 0 && waitpid(pid_, &status, WNOHANG) == pid_) return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        return -1;
    }

    /**
     * @brief PythonWorker::stop Sends the shutdown command and closes worker streams.
     * @return None; cleanup is best-effort and does not throw.
     */
    void stop() noexcept {
        if (input_) { std::fputs("QUIT\n", input_); std::fflush(input_); std::fclose(input_); input_ = nullptr; }
        if (output_) { std::fclose(output_); output_ = nullptr; }
        if (pid_ > 0) { int status = 0; waitpid(pid_, &status, 0); pid_ = -1; }
    }
    pid_t pid_ = -1;
    mutable FILE* input_ = nullptr;
    mutable FILE* output_ = nullptr;
};

/**
 * @brief LayoutAnalysis::LayoutAnalysis(LayoutAnalysisOptions) Validates options and starts the Python worker.
 * @param options Requested model, threshold, device, and iteration settings.
 * @return None; invalid options or worker startup failures raise an exception.
 */
LayoutAnalysis::LayoutAnalysis(LayoutAnalysisOptions options) : options_(std::move(options)) {
    if (options_.pythonExecutable.empty()) options_.pythonExecutable = LAYOUT_ANALYSIS_PYTHON_EXECUTABLE;
    if (options_.workerScript.empty()) options_.workerScript = LAYOUT_ANALYSIS_WORKER_SCRIPT;
    if (options_.iterationNum < 1) throw std::invalid_argument("iterationNum must be at least 1");
    if (options_.overlapThreshold < 0.0 || options_.overlapThreshold > 1.0) throw std::invalid_argument("overlapThreshold must be between 0 and 1");
    if (options_.layoutConfidence < 0.0 || options_.layoutConfidence > 1.0) throw std::invalid_argument("layoutConfidence must be between 0 and 1");
    if (options_.mergeBboxes != "small" && options_.mergeBboxes != "large" && options_.mergeBboxes != "union") throw std::invalid_argument("mergeBboxes must be small, large, or union");
    worker_ = std::make_unique<PythonWorker>(options_);
}
/**
 * @brief LayoutAnalysis::~LayoutAnalysis() Releases the owned inference worker.
 * @return None.
 */
LayoutAnalysis::~LayoutAnalysis() = default;
/**
 * @brief LayoutAnalysis::LayoutAnalysis(LayoutAnalysis&&) Move-constructs an analyzer.
 * @param other Analyzer whose options and worker ownership are transferred.
 * @return The newly constructed analyzer.
 */
LayoutAnalysis::LayoutAnalysis(LayoutAnalysis&&) noexcept = default;
/**
 * @brief LayoutAnalysis::operator=(LayoutAnalysis&&) Move-assigns an analyzer.
 * @param other Analyzer whose options and worker ownership are transferred.
 * @return A reference to this analyzer.
 */
LayoutAnalysis& LayoutAnalysis::operator=(LayoutAnalysis&&) noexcept = default;

/**
 * @brief LayoutAnalysis::analyze(const fs::path&) Runs iterative layout detection and writes artifacts.
 * @param input Path to the source image.
 * @return Result metadata, including report and preview paths plus detected regions.
 */
LayoutAnalysisResult LayoutAnalysis::analyze(const fs::path& input) const {
    const fs::path imagePath = fs::absolute(input);
    cv::Mat original = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
    if (original.empty()) throw std::runtime_error("Could not read input image: " + imagePath.string());
    const std::string suffix = token(options_.model) + "_" + number(options_.layoutConfidence) + "_" + options_.mergeBboxes;
    const fs::path outDirectory = imagePath.parent_path() / "out";
    fs::create_directories(outDirectory);
    const fs::path base = outDirectory / imagePath.stem();
    LayoutAnalysisResult result;
    result.inputImage = imagePath;
    result.jsonReport = base.string() + "_out_" + suffix + ".json";
    result.previewImage = base.string() + "_preview_" + suffix + ".png";
    result.finalMaskedImage = outDirectory / (imagePath.stem().string() + "_masked.png");
    result.iterationDebugDirectory = base.string() + "_iteration_" + suffix;
    fs::create_directories(result.iterationDebugDirectory);
    cv::Mat working = original.clone();
    std::vector<LayoutRegion> previous;

    // Each pass predicts from the current working image, then compares candidates
    // only with boxes accepted in the immediately preceding pass. Accepted areas
    // are painted white before the next pass so the detector can reveal regions
    // that were obscured by larger detections.
    for (int iteration = 1; iteration <= options_.iterationNum; ++iteration) {
        const std::string stem = iterationStem(iteration);
        const fs::path inputDebug = result.iterationDebugDirectory / (stem + "_input.png");
        const fs::path predictionsDebug = result.iterationDebugDirectory / (stem + "_predictions.png");
        const fs::path maskedDebug = result.iterationDebugDirectory / (stem + "_masked.png");
        const fs::path summaryPath = result.iterationDebugDirectory / (stem + ".json");
        if (!cv::imwrite(inputDebug.string(), working)) throw std::runtime_error("Could not save " + inputDebug.string());
        bool hasPredictionResult = false;
        const auto raw = worker_->predict(inputDebug, hasPredictionResult);
        result.iterationsRun = iteration;
        if (!hasPredictionResult) {
            cv::imwrite(predictionsDebug.string(), working); cv::imwrite(maskedDebug.string(), working);
            std::ofstream summary(summaryPath);
            summary << "{\n  \"iteration\": " << iteration << ",\n  \"status\": \"no_prediction_result\",\n  \"candidate_count\": 0,\n  \"new_box_count\": 0,\n  \"candidates\": [],\n  \"new_regions\": []\n}\n";
            break;
        }
        struct Candidate { LayoutRegion region; bool accepted; std::string reason; double overlap; cv::Rect previousBox; };
        std::vector<Candidate> candidates;
        std::vector<LayoutRegion> newlyFound;
        for (const auto& item : raw) {
            const auto& [label, score, coordinates] = item;
            const int x1 = static_cast<int>(std::lround(coordinates[0]));
            const int y1 = static_cast<int>(std::lround(coordinates[1]));
            const int x2 = static_cast<int>(std::lround(coordinates[2]));
            const int y2 = static_cast<int>(std::lround(coordinates[3]));
            const int left = std::clamp(x1, 0, working.cols - 1), top = std::clamp(y1, 0, working.rows - 1);
            const int right = std::clamp(x2, 0, working.cols - 1), bottom = std::clamp(y2, 0, working.rows - 1);
            LayoutRegion region{label, cv::Rect(left, top, std::max(0, right-left), std::max(0, bottom-top)), score, iteration};
            if (right < left || bottom < top) { candidates.push_back({region, false, "invalid_bbox", 0.0, {}}); continue; }
            double maxOverlap = 0.0; cv::Rect overlapBox;
            // The overlap ratio uses the old box as its denominator. This keeps
            // a new large box from being rejected merely because it contains an
            // earlier, smaller detection.
            for (const auto& old : previous) {
                const double overlap = intersectionOverArea(region.bbox, old.bbox);
                if (overlap > maxOverlap) { maxOverlap = overlap; overlapBox = old.bbox; }
            }
            if (maxOverlap > options_.overlapThreshold) candidates.push_back({region, false, "overlaps_previous_iteration_box", maxOverlap, overlapBox});
            else {
                region.index = result.regions.size() + newlyFound.size() + 1;
                newlyFound.push_back(region);
                candidates.push_back({region, true, "new_box", maxOverlap, {}});
            }
        }
        cv::Mat candidateImage = working.clone();
        for (const auto& c : candidates) {
            if (c.region.bbox.width <= 0 || c.region.bbox.height <= 0) continue;
            cv::rectangle(candidateImage, c.region.bbox, c.accepted ? cv::Scalar(0,150,0) : cv::Scalar(30,30,220), std::max(2, working.cols/700));
        }
        if (!cv::imwrite(predictionsDebug.string(), candidateImage)) throw std::runtime_error("Could not save " + predictionsDebug.string());
        std::ofstream summary(summaryPath);
        if (!summary) throw std::runtime_error("Could not create " + summaryPath.string());
        summary << "{\n  \"iteration\": " << iteration << ",\n  \"status\": " << jsonString(newlyFound.empty() ? "no_new_boxes" : "boxes_masked")
                << ",\n  \"candidate_count\": " << candidates.size() << ",\n  \"new_box_count\": " << newlyFound.size() << ",\n  \"candidates\": [\n";
        for (std::size_t i=0; i<candidates.size(); ++i) {
            const auto& c = candidates[i];
            summary << "    {\"type\": " << jsonString(c.region.type) << ", \"bbox\": " << bboxJson(c.region.bbox)
                    << ", \"confidence\": " << number(c.region.confidence) << ", \"iteration\": " << iteration
                    << ", \"accepted\": " << (c.accepted ? "true" : "false") << ", \"reason\": " << jsonString(c.reason);
            if (c.accepted) summary << ", \"index\": " << c.region.index;
            if (c.accepted) summary << ", \"max_overlap_ratio\": " << number(c.overlap);
            else if (c.reason == "overlaps_previous_iteration_box") summary << ", \"overlap_ratio\": " << number(c.overlap) << ", \"previous_bbox\": " << bboxJson(c.previousBox);
            summary << "}" << (i+1==candidates.size() ? "\n" : ",\n");
        }
        summary << "  ],\n  \"new_regions\": [\n"; writeRegions(summary, newlyFound, "    "); summary << "  ]\n}\n";
        if (newlyFound.empty()) { cv::imwrite(maskedDebug.string(), working); break; }
        result.regions.insert(result.regions.end(), newlyFound.begin(), newlyFound.end());
        for (const auto& region : newlyFound) cv::rectangle(working, region.bbox, cv::Scalar(255,255,255), cv::FILLED);
        previous = std::move(newlyFound);
        if (!cv::imwrite(maskedDebug.string(), working)) throw std::runtime_error("Could not save " + maskedDebug.string());
    }

    // The working image after the final pass is identical to that pass's
    // iteration_NN_masked.png, whether iteration stopped early or hit its limit.
    if (!cv::imwrite(result.finalMaskedImage.string(), working))
        throw std::runtime_error("Could not save final masked image: " + result.finalMaskedImage.string());

    requireWrite(result.jsonReport, "layout report");
    std::ofstream report(result.jsonReport);
    if (!report) throw std::runtime_error("Could not create " + result.jsonReport.string());
    report << "{\n  \"image\": " << jsonString(imagePath.string()) << ",\n  \"model\": " << jsonString(options_.model)
           << ",\n  \"layout_confidence\": " << number(options_.layoutConfidence) << ",\n  \"overlap_threshold\": " << number(options_.overlapThreshold)
           << ",\n  \"merge_bboxes\": " << jsonString(options_.mergeBboxes) << ",\n  \"iteration_num\": " << options_.iterationNum
           << ",\n  \"iterations_run\": " << result.iterationsRun << ",\n  \"iteration_debug_dir\": " << jsonString(result.iterationDebugDirectory.string())
           << ",\n  \"final_masked_image\": " << jsonString(result.finalMaskedImage.string()) << ",\n  \"regions\": [\n";
    writeRegions(report, result.regions, "    "); report << "  ]\n}\n";

    // Crop from the original image, not the progressively masked working copy,
    // so every exported region retains its source pixels.
    for (const auto& region : result.regions) {
        const cv::Rect cropBounds = region.bbox & cv::Rect(0, 0, original.cols, original.rows);
        if (cropBounds.empty()) continue;
        const fs::path cropPath = outDirectory / regionFilename(region);
        if (!cv::imwrite(cropPath.string(), original(cropBounds)))
            throw std::runtime_error("Could not save predicted region image: " + cropPath.string());
    }

    cv::Mat preview = original.clone();
    const std::array<cv::Scalar,4> palette{cv::Scalar(255,144,30),cv::Scalar(60,20,220),cv::Scalar(34,139,34),cv::Scalar(0,140,255)};
    const int thickness = std::max(2, original.cols/700), fontSize = std::max(14, original.cols/90);
    const double scale = std::max(0.4, fontSize/28.0);
    for (std::size_t i=0; i<result.regions.size(); ++i) {
        const auto& r = result.regions[i]; const cv::Scalar color=palette[i%palette.size()];
        cv::rectangle(preview, r.bbox, color, thickness);
        // The small local formatter keeps confidence labels consistent in the preview.
        const std::string label=r.type+" "+[&]{std::ostringstream x;x<<std::fixed<<std::setprecision(2)<<r.confidence;return x.str();}();
        int baseline=0; const cv::Size size=cv::getTextSize(label,cv::FONT_HERSHEY_SIMPLEX,scale,thickness,&baseline);
        cv::Rect bg(r.bbox.x, std::max(0,r.bbox.y-size.height-baseline), size.width, size.height+baseline);
        cv::rectangle(preview,bg,color,cv::FILLED);
        cv::putText(preview,label,cv::Point(bg.x,bg.y+size.height),cv::FONT_HERSHEY_SIMPLEX,scale,cv::Scalar(255,255,255),thickness,cv::LINE_AA);
    }
    if (!cv::imwrite(result.previewImage.string(), preview)) throw std::runtime_error("Could not save " + result.previewImage.string());
    return result;
}
} // namespace exam_hacker::layout
