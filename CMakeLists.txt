cmake_minimum_required(VERSION 3.20)
project(MRI_Analyzer VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# ==============================================================================
# 1. KONFIGURACJA ZALEŻNOŚCI PER PLATFORMĘ (macOS vs Windows)
# ==============================================================================
if(APPLE)
    list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew")
    find_package(OpenCV REQUIRED)
    find_package(OpenGL REQUIRED)
    find_package(glfw3 REQUIRED)

    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
            HINTS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime
    )
    find_library(ONNXRUNTIME_LIB onnxruntime
            HINTS /opt/homebrew/lib /usr/local/lib
    )
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
        message(FATAL_ERROR "Nie znaleziono ONNX Runtime na macOS (brew install onnxruntime)!")
    endif()

elseif(WIN32)
    find_package(OpenGL REQUIRED)

    # A) ZLIB (wymagany przez nifti_clib do obsługi .nii.gz)
    FetchContent_Declare(
            zlib
            GIT_REPOSITORY https://github.com/madler/zlib.git
            GIT_TAG        v1.3.1
    )
    set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(zlib)
    set(ZLIB_LIBRARY zlibstatic CACHE FILEPATH "" FORCE)
    set(ZLIB_INCLUDE_DIR "${zlib_SOURCE_DIR}" "${zlib_BINARY_DIR}" CACHE PATH "" FORCE)

    # B) GLFW 3.4
    FetchContent_Declare(
            glfw
            GIT_REPOSITORY https://github.com/glfw/glfw.git
            GIT_TAG        3.4
    )
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(glfw)

    # C) ONNX Runtime (stabilny pakiet z oficjalnego CDN NuGet — zwykły plik .zip)
    FetchContent_Declare(
            onnxruntime_win
            URL https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/1.20.1
            DOWNLOAD_NAME onnxruntime-win-x64-1.20.1.zip
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(onnxruntime_win)
    set(ONNXRUNTIME_INCLUDE_DIR "${onnxruntime_win_SOURCE_DIR}/build/native/include")
    if(MINGW)
        set(ONNXRUNTIME_LIB "${onnxruntime_win_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.dll")
    else()
        set(ONNXRUNTIME_LIB "${onnxruntime_win_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.lib")
    endif()
    set(ONNXRUNTIME_DLL "${onnxruntime_win_SOURCE_DIR}/runtimes/win-x64/native/onnxruntime.dll")

    # D) OpenCV dla Windows (gotowe binaria dla MinGW lub instalacja systemowa)
    find_package(OpenCV QUIET)
    if(NOT OpenCV_FOUND)
        if(MINGW)
            # Gotowy pakiet OpenCV 4.10.0 skompilowany pod MinGW-w64
            FetchContent_Declare(
                    opencv_mingw
                    URL https://github.com/huihut/OpenCV-MinGW-Build/archive/refs/heads/OpenCV-4.5.5-x64.zip
            )
            FetchContent_MakeAvailable(opencv_mingw)
            set(OpenCV_DIR "${opencv_mingw_SOURCE_DIR}/x64/mingw/lib")
            find_package(OpenCV REQUIRED)
        else()
            message(FATAL_ERROR "Zainstaluj OpenCV dla Windows i ustaw OpenCV_DIR!")
        endif()
    endif()
endif()

# ==============================================================================
# 2. WSPÓLNE BIBLIOTEKI ZEWNĘTRZNE (NIfTI + Dear ImGui)
# ==============================================================================
FetchContent_Declare(
        nifti_clib
        GIT_REPOSITORY https://github.com/NIFTI-Imaging/nifti_clib.git
        GIT_TAG        v3.0.1
)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(NIFTI_BUILD_APPLICATIONS OFF CACHE BOOL "" FORCE)
set(CMAKE_SKIP_INSTALL_RULES ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(nifti_clib)

FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.5
)
FetchContent_MakeAvailable(imgui)

# Kopiowanie modeli i przykładowych skanów do katalogu wynikowego
file(COPY ${CMAKE_SOURCE_DIR}/models DESTINATION ${CMAKE_BINARY_DIR})
file(COPY ${CMAKE_SOURCE_DIR}/sample_scans DESTINATION ${CMAKE_BINARY_DIR})

# ==============================================================================
# 3. PLIKI ŹRÓDŁOWE I TARGET APLIKACJI
# ==============================================================================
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
        src/Viewport3D.cpp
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

# ==============================================================================
# 4. USTAWIENIA SPECYFICZNE DLA SYSTEMU PO KOMPILACJI
# ==============================================================================
if(APPLE)
    target_compile_definitions(mri_analyzer PRIVATE GL_SILENCE_DEPRECATION)
elseif(WIN32)
    # Automatyczne kopiowanie onnxruntime.dll oraz bibliotek OpenCV obok pliku .exe
    add_custom_command(TARGET mri_analyzer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DLL}"
            $<TARGET_FILE_DIR:mri_analyzer>
    )
    file(GLOB OPENCV_DLLS "${OpenCV_DIR}/../bin/*.dll")
    if(OPENCV_DLLS)
        add_custom_command(TARGET mri_analyzer POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${OPENCV_DLLS}
                $<TARGET_FILE_DIR:mri_analyzer>
        )
    endif()
endif()