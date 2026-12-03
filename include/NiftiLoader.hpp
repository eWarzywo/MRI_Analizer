#pragma once

#include "Volume3D.hpp"
#include <string>

class NiftiLoader {
public:
    // Wczytuje plik .nii lub .nii.gz i konwertuje woksele do float32
    static Volume3D load(const std::string& filePath);
};