#include "LayoutAnalysis.h"
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

using exam_hacker::layout::LayoutAnalysis;
using exam_hacker::layout::LayoutAnalysisOptions;

namespace {
/**
 * @brief usage Prints the command-line syntax and supported options.
 * @param program Executable name shown in the usage line.
 * @return None; usage text is written to standard error.
 */
void usage(const char* program) {
    std::cerr << "Usage: " << program << " <input-image> [options]\n"
              << "  --device cpu|gpu:0       Paddle device (default gpu:0)\n"
              << "  --model NAME             Layout model\n"
              << "  --layout-confidence N    Confidence threshold\n"
              << "  --overlap-threshold N   Previous-box overlap limit\n"
              << "  --merge-bboxes MODE     small|large|union\n"
              << "  --iteration-num N       Maximum iterations\n"
              << "  --model-cache PATH      PaddleX cache directory\n"
              << "  --python PATH           Python interpreter\n"
              << "  --worker PATH           Python worker script\n";
}
}
int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 2; }
    try {
        const std::filesystem::path input = argv[1];
        LayoutAnalysisOptions options;
        for (int i=2; i<argc; ++i) {
            const std::string arg=argv[i];
            /**
             * @brief value Reads the next command-line token as an option value.
             * @param name Option name used when reporting a missing value.
             * @return The next argv entry, advancing the parser index.
             */
            auto value=[&](const char* name)->std::string {
                if (i+1>=argc) throw std::invalid_argument(std::string(name)+" requires a value");
                return argv[++i];
            };
            if (arg=="--device") options.device=value("--device");
            else if (arg=="--model") options.model=value("--model");
            else if (arg=="--layout-confidence") options.layoutConfidence=std::stod(value("--layout-confidence"));
            else if (arg=="--overlap-threshold") options.overlapThreshold=std::stod(value("--overlap-threshold"));
            else if (arg=="--merge-bboxes") options.mergeBboxes=value("--merge-bboxes");
            else if (arg=="--iteration-num") options.iterationNum=std::stoi(value("--iteration-num"));
            else if (arg=="--model-cache") options.modelCache=value("--model-cache");
            else if (arg=="--python") options.pythonExecutable=value("--python");
            else if (arg=="--worker") options.workerScript=value("--worker");
            else throw std::invalid_argument("Unknown option: "+arg);
        }
        LayoutAnalysis analyzer(std::move(options));
        auto result=analyzer.analyze(input);
        std::cout << "Detected " << result.regions.size() << " layout regions\n"
                  << "Iterations run: " << result.iterationsRun << "\n"
                  << "Iteration debug files: " << result.iterationDebugDirectory << "\n"
                  << "JSON: " << result.jsonReport << "\n"
                  << "Final masked image: " << result.finalMaskedImage << "\n"
                  << "Preview: " << result.previewImage << "\n";
        for (const auto& region:result.regions)
            std::cout << region.type << " iteration=" << region.iteration << " bbox=["
                      << region.bbox.x << ',' << region.bbox.y << ',' << region.bbox.x+region.bbox.width
                      << ',' << region.bbox.y+region.bbox.height << "] confidence=" << region.confidence << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Layout analysis failed: " << error.what() << '\n';
        return 1;
    }
}
