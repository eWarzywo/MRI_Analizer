#include "NiftiLoader.hpp"
#include <nifti1_io.h>
#include <stdexcept>
#include <cstring>

Volume3D NiftiLoader::load(const std::string& filePath) {
    nifti_image* nim = nifti_image_read(filePath.c_str(), 1);
    if (!nim) {
        throw std::runtime_error("Nie udało się wczytać pliku NIfTI: " + filePath);
    }

    if (nim->ndim < 3) {
        nifti_image_free(nim);
        throw std::runtime_error("Plik NIfTI musi być obrazem 3D!");
    }

    const size_t w = static_cast<size_t>(nim->nx);
    const size_t h = static_cast<size_t>(nim->ny);
    const size_t d = static_cast<size_t>(nim->nz);
    const std::array<float, 3> spacing = {
        nim->dx > 0.0f ? nim->dx : 1.0f,
        nim->dy > 0.0f ? nim->dy : 1.0f,
        nim->dz > 0.0f ? nim->dz : 1.0f
    };

    Volume3D vol(w, h, d, spacing);
    const size_t totalVoxels = w * h * d;
    auto& dst = vol.rawData();

    // Obsługa najpopularniejszych typów danych w skanach medycznych
    switch (nim->datatype) {
        case NIFTI_TYPE_FLOAT32: {
            std::memcpy(dst.data(), nim->data, totalVoxels * sizeof(float));
            break;
        }
        case NIFTI_TYPE_FLOAT64: {
            const auto* src = static_cast<const double*>(nim->data);
            for (size_t i = 0; i < totalVoxels; ++i) dst[i] = static_cast<float>(src[i]);
            break;
        }
        case NIFTI_TYPE_INT16: {
            const auto* src = static_cast<const int16_t*>(nim->data);
            for (size_t i = 0; i < totalVoxels; ++i) dst[i] = static_cast<float>(src[i]);
            break;
        }
        case NIFTI_TYPE_UINT16: {
            const auto* src = static_cast<const uint16_t*>(nim->data);
            for (size_t i = 0; i < totalVoxels; ++i) dst[i] = static_cast<float>(src[i]);
            break;
        }
        case NIFTI_TYPE_UINT8: {
            const auto* src = static_cast<const uint8_t*>(nim->data);
            for (size_t i = 0; i < totalVoxels; ++i) dst[i] = static_cast<float>(src[i]);
            break;
        }
        default: {
            int dtype = nim->datatype;
            nifti_image_free(nim);
            throw std::runtime_error("Nieobsługiwany typ danych NIfTI: " + std::to_string(dtype));
        }
    }

    nifti_image_free(nim);
    return vol;
}