// Windows: srup_image_load (image files through WIC, with their metadata).
#include <windows.h>

#include <filesystem>
#include <memory>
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
        *out = img.release();
        return SRUP_OK;
    });
}
