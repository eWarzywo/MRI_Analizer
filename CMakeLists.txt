cmake_minimum_required(VERSION 3.20)
project(MRI_Analyzer VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")

include(FetchContent)

# 1. Biblioteka NIfTI
FetchContent_Declare(
        nifti_clib
        GIT_REPOSITORY https://github.com/NIFTI-Imaging/nifti_clib.git
        GIT_TAG        v3.0.1
)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(NIFTI_BUILD_APPLICATIONS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(nifti_clib)

# 2. Dear ImGui
FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.5
)
FetchContent_MakeAvailable(imgui)

# 3. OpenCV, OpenGL, GLFW
find_package(OpenCV REQUIRED)
find_package(OpenGL REQUIRED)
find_package(glfw3 REQUIRED)

# 4. ONNX Runtime
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime
)
find_library(ONNXRUNTIME_LIB onnxruntime
        HINTS /opt/homebrew/lib /usr/local/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "Nie znaleziono ONNX Runtime!")
endif()

# Kopiowanie modeli i przykładowych skanów do katalogu wynikowego
file(COPY ${CMAKE_SOURCE_DIR}/models DESTINATION ${CMAKE_BINARY_DIR})
file(COPY ${CMAKE_SOURCE_DIR}/sample_scans DESTINATION ${CMAKE_BINARY_DIR})

# Pliki źródłowe Dear ImGui (rdzeń + backend GLFW + OpenGL3)
set(IMGUI_SOURCES
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
        ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

add_executable(mri_analyzer
        src/main.cpp
        src/Volume3D.cpp
        src/NiftiLoader.cpp
        src/InferenceEngine.cpp
        src/AppViewer.cpp
        ${IMGUI_SOURCES}
)

target_include_directories(mri_analyzer PRIVATE
        include
        ${OpenCV_INCLUDE_DIRS}
        ${ONNXRUNTIME_INCLUDE_DIR}
        ${nifti_clib_SOURCE_DIR}/niftilib
        ${nifti_clib_SOURCE_DIR}/znzlib
        ${imgui_SOURCE_DIR}
        ${imgui_SOURCE_DIR}/backends
)

target_link_libraries(mri_analyzer PRIVATE
        ${OpenCV_LIBS}
        ${ONNXRUNTIME_LIB}
        niftiio
        OpenGL::GL
        glfw
)

# Wyciszenie ostrzeżeń OpenGL na macOS
if(APPLE)
    target_compile_definitions(mri_analyzer PRIVATE GL_SILENCE_DEPRECATION)
endif()