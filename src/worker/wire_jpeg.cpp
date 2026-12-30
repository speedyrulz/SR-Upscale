// JPEG for the parts of a result, with libjpeg-turbo (cmake/libjpeg.cmake).
//
// libjpeg reports an error by a call that must not return, so each direction is one function that it leaves by
// longjmp. No destructor may be skipped by that: what those functions hold are plain values, and the memory belongs to
// their callers or to libjpeg, which frees its own.
#include "wire_jpeg.h"

#include <csetjmp>
#include <cstdio>
#include <new>
#include <optional>
#include <vector>

#include <jpeglib.h>

#include "wire_parts.h"

#ifdef _MSC_VER
#pragma warning(disable : 4611)  // setjmp and destructors: see above
#pragma warning(disable : 4324)  // room between members, before a jmp_buf
#endif

namespace srup::wire {
namespace {

struct Errors {
    jpeg_error_mgr base;  // the first member: libjpeg knows only this
    std::jmp_buf back;
};

[[noreturn]] void jump_back(j_common_ptr c) { std::longjmp(reinterpret_cast<Errors*>(c->err)->back, 1); }
// Damage that libjpeg would go on with (level -1: a warning) is an error here, too.
void on_message(j_common_ptr c, int level) {
    if (level < 0) jump_back(c);
}
void on_text(j_common_ptr) {}

jpeg_error_mgr* set_up(Errors& e) {
    jpeg_std_error(&e.base);
    e.base.error_exit = jump_back;
    e.base.emit_message = on_message;
    e.base.output_message = on_text;
    return &e.base;
}

/* ---- to a vector that grows ---- */

struct Sink {
    jpeg_destination_mgr base;  // the first member
    std::vector<uint8_t>* out;
};

// Room for more, `used` bytes being written.
bool grow(Sink& s, size_t used) {
    try {
        s.out->resize(2 * s.out->size());
    } catch (const std::bad_alloc&) {
        return false;
    }
    s.base.next_output_byte = s.out->data() + used;
    s.base.free_in_buffer = s.out->size() - used;
    return true;
}
void sink_begin(j_compress_ptr c) {
    Sink& s = *reinterpret_cast<Sink*>(c->dest);
    s.base.next_output_byte = s.out->data();
    s.base.free_in_buffer = s.out->size();
}
boolean sink_full(j_compress_ptr c) {  // the whole buffer is written, whatever free_in_buffer says
    Sink& s = *reinterpret_cast<Sink*>(c->dest);
    if (!grow(s, s.out->size())) jump_back(reinterpret_cast<j_common_ptr>(c));
    return TRUE;
}
void sink_end(j_compress_ptr) {}

// out: not empty; its size is that of the JPEG afterwards.
bool compress(const uint8_t* rgb, int w, int h, int quality, std::vector<uint8_t>* out) {
    jpeg_compress_struct c;
    Errors errors;
    Sink sink;
    c.err = set_up(errors);
    if (setjmp(errors.back)) {
        jpeg_destroy_compress(&c);
        return false;
    }
    jpeg_create_compress(&c);
    sink.out = out;
    sink.base.init_destination = sink_begin;
    sink.base.empty_output_buffer = sink_full;
    sink.base.term_destination = sink_end;
    c.dest = &sink.base;
    c.image_width = static_cast<JDIMENSION>(w), c.image_height = static_cast<JDIMENSION>(h);
    c.input_components = 3, c.in_color_space = JCS_RGB;
    jpeg_set_defaults(&c);  // YCbCr, baseline, the exact transform
    jpeg_set_quality(&c, quality, TRUE);
    c.comp_info[0].h_samp_factor = c.comp_info[0].v_samp_factor = 1;  // 4:4:4
    c.optimize_coding = TRUE;                                         // a few per cent smaller
    jpeg_start_compress(&c, TRUE);
    while (c.next_scanline < c.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(rgb) + static_cast<size_t>(3) * static_cast<size_t>(w) * c.next_scanline;
        jpeg_write_scanlines(&c, &row, 1);
    }
    jpeg_finish_compress(&c);
    out->resize(out->size() - sink.base.free_in_buffer);
    jpeg_destroy_compress(&c);
    return true;
}

// What compress makes, and nothing else that libjpeg can read: a machine that is not trusted sent this. With one scan
// and the right size, neither the memory nor the time depends on what else the data says.
bool expected(j_decompress_ptr c, int w, int h) {
    if (c->image_width != static_cast<JDIMENSION>(w) || c->image_height != static_cast<JDIMENSION>(h)) return false;
    if (c->data_precision != 8 || c->num_components != 3 || c->jpeg_color_space != JCS_YCbCr) return false;
    for (int i = 0; i < 3; ++i)
        if (c->comp_info[i].h_samp_factor != 1 || c->comp_info[i].v_samp_factor != 1) return false;
    return !c->progressive_mode && !c->arith_code && !jpeg_has_multiple_scans(c);
}

}  // namespace

std::optional<std::vector<uint8_t>> encode_jpeg(const uint8_t* rgb, int w, int h, int quality) {
    if (!valid_quality(quality)) return std::nullopt;
    std::vector<uint8_t> out(static_cast<size_t>(w) * static_cast<size_t>(h) + 4096);
    if (!compress(rgb, w, h, quality, &out)) return std::nullopt;
    return out;
}

bool decode_jpeg(const uint8_t* data, size_t bytes, int w, int h, uint8_t* rgb, size_t stride) {
    if (bytes == 0) return false;
    jpeg_decompress_struct c;
    Errors errors;
    c.err = set_up(errors);
    if (setjmp(errors.back)) {
        jpeg_destroy_decompress(&c);
        return false;
    }
    jpeg_create_decompress(&c);
    jpeg_mem_src(&c, data, static_cast<unsigned long>(bytes));
    jpeg_read_header(&c, TRUE);
    bool good = expected(&c, w, h);
    if (good) {
        c.out_color_space = JCS_RGB;
        jpeg_start_decompress(&c);
        while (c.output_scanline < c.output_height) {
            JSAMPROW row = rgb + static_cast<size_t>(c.output_scanline) * stride;
            jpeg_read_scanlines(&c, &row, 1);
        }
        jpeg_finish_decompress(&c);
        good = c.src->bytes_in_buffer == 0;  // nothing behind its end
    }
    jpeg_destroy_decompress(&c);
    return good;
}

}  // namespace srup::wire
