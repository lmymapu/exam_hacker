cmake_minimum_required(VERSION 3.16)
project(exam_hacker_layout_analysis VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_library(exam_layout_analysis src/LayoutAnalysis.cpp)
target_include_directories(exam_layout_analysis PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/inc)
target_link_libraries(exam_layout_analysis PUBLIC ${OpenCV_LIBS})
target_compile_definitions(exam_layout_analysis PRIVATE
    LAYOUT_ANALYSIS_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}"
    LAYOUT_ANALYSIS_WORKER_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/src/layout_detection_worker.py")

add_executable(exam_layout src/main.cpp)
target_link_libraries(exam_layout PRIVATE exam_layout_analysis)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "Python interpreter: ${Python3_EXECUTABLE}")
