// A source image's metadata, for copying into the result PNG: EXIF, XMP and text, taken from the file's bytes
// (JPEG, PNG and WebP; other formats give none), with the orientation set to 1 (it is applied to the pixels),
// the embedded thumbnail removed and the pixel dimensions set to the result's.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace srup {

struct SourceMetadata {
    std::vector<uint8_t> exif;  // TIFF-format EXIF block (byte-order mark first), as in a PNG eXIf chunk
    std::string xmp;            // XMP packet, UTF-8
    struct Chunk {
        char type[4];
        std::vector<uint8_t> data;
    };
    std::string xmp_said;  // a packet that is not copied, only asked what it says of AI: one that is not UTF-8, or of another file type
    std::vector<Chunk> text;  // PNG tEXt, zTXt and iTXt chunks copied as they are (a JPEG comment becomes one)
    bool converted = false;   // the pixels were converted to sRGB: the colour space the tags name is no longer theirs
    bool empty() const { return exif.empty() && xmp.empty() && text.empty(); }
};

// Never throws on malformed metadata: a block that cannot be read is left out.
SourceMetadata extract_metadata(const uint8_t* data, size_t size);

// The orientation tag (1..8) of a TIFF-layout EXIF block's first IFD, or 0 when there is none.
int exif_block_orientation(const std::vector<uint8_t>& exif);

// The source's EXIF block and XMP packet as they go into the result (width x height): orientation 1, the result's
// pixel dimensions, sRGB as the colour space when the pixels were converted, the EXIF thumbnail removed, the XMP
// without a parameter record of an earlier upscale. Either is empty when the source has none or its EXIF cannot be read.
struct ResultMetadata {
    std::vector<uint8_t> exif;  // TIFF layout
    std::string xmp;            // UTF-8
    // JPEG only: what one segment cannot hold, in segments of its own after `xmp`, which has its name (record_xmp.h).
    std::string xmp_extension, xmp_extension_name;
    std::string xmp_least;  // what `xmp` is where the source's packet has no room: the source type alone (ai_mark.h); "" without one
};
ResultMetadata result_metadata(const SourceMetadata& m, int width, int height);
// `source_type` (ai_mark.h) put into the packet, or into one of its own.
void add_source_type(ResultMetadata& r, const std::string& source_type);

// The PNG chunks for the result (width x height): eXIf, an iTXt "XML:com.adobe.xmp" and the text chunks, each
// with length and CRC, ready to go before the first IDAT (EXIF and XMP from result_metadata). `source_type`: "" for none.
std::vector<uint8_t> metadata_chunks(const SourceMetadata& m, int width, int height, const std::string& source_type = {});

// Shared with the record writer: one PNG chunk with length and CRC.
void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t size);

}  // namespace srup
