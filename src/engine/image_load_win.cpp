// Windows: srup_image_load (image files through WIC, with their metadata) and srup_image_rgb16, which reads the file again.
#include <windows.h>

#include <filesystem>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "api_internal.h"
#include "api_objects.h"
#include "hash.h"
#include "image_io.h"
#include "srup.h"

using namespace srup;

namespace {
std::string file_name_utf8(const wchar_t* path) {
    return utf8_from_wide(std::filesystem::path(path).filename().wstring());
}
}  // namespace

extern "C" srup_status srup_image_load(const wchar_t* path, srup_image** out) {
    return api_guard([&] {
        if (!path || !out) throw ApiError(SRUP_E_INVALID_ARGUMENT, "path or out is null");
        *out = nullptr;
        std::vector<uint8_t> bytes;
        try {
            bytes = read_file_bytes(path, kMaxImageFileBytes);  // a larger file is refused before it is read and hashed
        } catch (const FileTooLarge& ft) {
            throw ApiError(SRUP_E_IMAGE_DECODE, ft.what());
        } catch (const FileError& fe) {
            const bool nf = fe.code() == ERROR_FILE_NOT_FOUND || fe.code() == ERROR_PATH_NOT_FOUND;
            throw ApiError(nf ? SRUP_E_NOT_FOUND : SRUP_E_IO, fe.what());
        }
        auto img = std::make_unique<srup_image>();
        {
            Sha256 h;
            h.update(bytes.data(), bytes.size());
            img->sha256 = h.hex();
        }
        img->meta = extract_metadata(bytes.data(), bytes.size());
        try {
            img->img = load_image_srgb_memory(bytes.data(), bytes.size(), file_name_utf8(path));
            img->meta.converted = img->img.from_profile;
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& ex) {
            throw ApiError(SRUP_E_IMAGE_DECODE, ex.what());
        }
        img->path = path;
        *out = img.release();
        return SRUP_OK;
    });
}

extern "C" srup_status srup_image_rgb16(const srup_image* img, const uint16_t** rgb) {
    return api_guard([&] {
        if (!img || !rgb) throw ApiError(SRUP_E_INVALID_ARGUMENT, "img or rgb is null");
        *rgb = nullptr;
        if (!img->img.deep || img->path.empty()) return SRUP_OK;
        std::call_once(img->rgb16_once, [&] {  // too little memory leaves it open: the next call tries again
            try {
                const std::vector<uint8_t> bytes = read_file_bytes(img->path, kMaxImageFileBytes);
                Sha256 h;
                h.update(bytes.data(), bytes.size());
                if (h.hex() != img->sha256) return;  // another file by now
                RgbImage16 deep = load_image_srgb16_memory(bytes.data(), bytes.size(), file_name_utf8(img->path.c_str()), img->img.way);
                if (deep.width == img->img.width && deep.height == img->img.height) img->rgb16 = std::move(deep.rgb);
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception&) {  // gone, or locked: the 8 bits are there
            }
        });
        if (!img->rgb16.empty()) *rgb = img->rgb16.data();
        return SRUP_OK;
    });
}
