// Tests of the parameter record in an XMP packet (record_xmp.cpp) and of the XMP edits made when a source's metadata
// goes into a result (metadata.cpp): the round trip, a packet without a record left alone, and packets made to be slow.
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "metadata.h"
#include "record_xmp.h"
#include "test.h"

using namespace srup;

namespace {

double MillisecondsSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// A packet as a photo editor writes it: one Description with a few properties, no record.
std::string SourcePacket()
{
    return "<?xpacket begin=\"\xEF\xBB\xBF\" id=\"W5M0MpCehiHzreSzNTczkc9d\"?>\n"
           "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\">\n"
           " <rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">\n"
           "  <rdf:Description rdf:about=\"\" xmlns:tiff=\"http://ns.adobe.com/tiff/1.0/\" tiff:Orientation=\"6\">\n"
           "   <tiff:ImageWidth>4000</tiff:ImageWidth>\n"
           "  </rdf:Description>\n"
           " </rdf:RDF>\n"
           "</x:xmpmeta>\n"
           "<?xpacket end=\"w\"?>";
}

// A Description binding `count` different prefixes to the record's namespace, then an end: about 60 bytes each.
std::string ManyPrefixes(int count)
{
    std::string x = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
                    "<rdf:Description rdf:about=\"\"";
    for (int i = 0; i < count; ++i) x += " xmlns:p" + std::to_string(i) + "=\"" + kRecordXmpNamespace + "\"";
    x += "/></rdf:RDF></x:xmpmeta>";
    return x;
}

}  // namespace

TEST(xmp_record_round_trips)
{
    std::string const json = "{\"scale\": 4, \"note\": \"a < b & c > d\"}";
    std::string const minimal = xmp_minimal_record(json, "SR Upscale 0.2.2");
    std::string text, software, why;
    CHECK(xmp_find_record(minimal, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == json);
    CHECK(software == "SR Upscale 0.2.2");
    CHECK(xmp_without_record(minimal).empty()); // a packet that held only the record

    std::string const source = SourcePacket();
    std::string const with = xmp_with_record(source, json, "");
    CHECK(xmp_find_record(with, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == json);
    CHECK(software.empty());
    CHECK(xmp_without_record(with) == source); // the source's packet back, byte for byte
}

TEST(xmp_without_a_record_is_left_unchanged)
{
    std::string const source = SourcePacket();
    std::string text, software, why;
    CHECK(xmp_find_record(source, &text, &software, &why) == XmpRecord::None);
    CHECK(xmp_without_record(source) == source);
}

TEST(xmp_unclosed_record_is_damaged)
{
    std::string x = xmp_minimal_record("{}", "");
    x.erase(x.find("</srup:Record>"), 14);
    std::string text, software, why;
    CHECK(xmp_find_record(x, &text, &software, &why) == XmpRecord::Damaged);
    CHECK(!why.empty());
}

// Each prefix bound to the record's namespace used to cost a scan of the whole packet, and checking for repeats a
// comparison with every earlier one: a WebP may carry 16 MiB of XMP, which took minutes. Now a packet that binds the
// namespace to more prefixes than any writer does is damaged, and dropped when its metadata is copied.
TEST(xmp_with_thousands_of_record_prefixes_is_read_quickly)
{
    std::string const x = ManyPrefixes(20000); // about 1.2 MiB
    auto t0 = std::chrono::steady_clock::now();
    std::string text, software, why;
    XmpRecord const found = xmp_find_record(x, &text, &software, &why);
    double const read_ms = MillisecondsSince(t0);
    t0 = std::chrono::steady_clock::now();
    std::string const without = xmp_without_record(x);
    double const strip_ms = MillisecondsSince(t0);
    std::printf("  timing: %zu bytes, read %.1f ms, record removed %.1f ms\n", x.size(), read_ms, strip_ms);
    CHECK(found == XmpRecord::Damaged);
    CHECK(without.empty());
    CHECK(read_ms < 2000.0);
    CHECK(strip_ms < 2000.0);
}

TEST(xmp_with_a_few_record_prefixes_still_works)
{
    // Two tools may each have bound the namespace under a prefix of their own.
    std::string x = xmp_minimal_record("{\"a\": 1}", "");
    size_t const at = x.find("xmlns:srup=");
    x.insert(at, std::string("xmlns:other=\"") + kRecordXmpNamespace + "\" ");
    std::string text, software, why;
    CHECK(xmp_find_record(x, &text, &software, &why) == XmpRecord::Found);
    CHECK(text == "{\"a\": 1}");
    CHECK(xmp_without_record(x).empty());
}

// Copying a source's metadata sets the orientation and the pixel dimensions in its XMP. Every match used to move the
// rest of the packet; a packet made of many such attributes took minutes.
TEST(xmp_metadata_with_many_orientation_attributes_is_copied_quickly)
{
    SourceMetadata m;
    m.xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\">"
            "<rdf:Description rdf:about=\"\"";
    for (int i = 0; i < 100000; ++i) m.xmp += " tiff:Orientation=\"66\""; // about 2.2 MiB
    m.xmp += "/></rdf:RDF></x:xmpmeta>";
    auto const t0 = std::chrono::steady_clock::now();
    ResultMetadata const r = result_metadata(m, 640, 480);
    double const ms = MillisecondsSince(t0);
    std::printf("  timing: %zu bytes of XMP copied in %.1f ms\n", m.xmp.size(), ms);
    CHECK(ms < 2000.0);
    CHECK(r.xmp.find("tiff:Orientation=\"1\"") != std::string::npos);
}

TEST(xmp_metadata_sets_orientation_and_size)
{
    SourceMetadata m;
    m.xmp = SourcePacket();
    ResultMetadata const r = result_metadata(m, 1600, 1200);
    CHECK(r.xmp.find("tiff:Orientation=\"1\"") != std::string::npos);
    CHECK(r.xmp.find("<tiff:ImageWidth>1600</tiff:ImageWidth>") != std::string::npos);
    CHECK(r.xmp.find("tiff:Orientation=\"6\"") == std::string::npos);
}

// ---- EXIF ----

namespace {

void Put16(std::vector<uint8_t>& b, size_t at, uint32_t v)
{
    if (b.size() < at + 2) b.resize(at + 2);
    for (int k = 0; k < 2; ++k) b[at + k] = static_cast<uint8_t>(v >> (8 * k));
}

void Put32(std::vector<uint8_t>& b, size_t at, uint32_t v)
{
    if (b.size() < at + 4) b.resize(at + 4);
    for (int k = 0; k < 4; ++k) b[at + k] = static_cast<uint8_t>(v >> (8 * k));
}

// One 12-byte IFD entry with count 1.
void PutEntry(std::vector<uint8_t>& b, size_t at, uint32_t tag, uint32_t type, uint32_t value)
{
    Put16(b, at, tag);
    Put16(b, at + 2, type);
    Put32(b, at + 4, 1);
    Put32(b, at + 8, value);
}

// A little-endian block with one IFD0 entry.
std::vector<uint8_t> ExifWithOneEntry(uint32_t tag, uint32_t type, uint32_t value)
{
    std::vector<uint8_t> b{'I', 'I', 42, 0};
    Put32(b, 4, 8);
    Put16(b, 8, 1);
    PutEntry(b, 10, tag, type, value);
    Put32(b, 22, 0);
    return b;
}

}  // namespace

// An EXIF IFD whose interoperability entries all lead back to itself: every entry used to be followed at three depths,
// so the time grew with the cube of their number (1000 entries, 12 KB, took over ten seconds).
TEST(exif_with_many_interoperability_entries_is_copied_quickly)
{
    int const n = 1000;
    SourceMetadata m;
    m.exif = ExifWithOneEntry(0x8769, 4, 26);
    Put16(m.exif, 26, n);
    for (int i = 0; i < n; ++i) PutEntry(m.exif, 28 + 12 * static_cast<size_t>(i), 0xA005, 4, 26);
    Put32(m.exif, 28 + 12 * static_cast<size_t>(n), 0);
    auto const t0 = std::chrono::steady_clock::now();
    ResultMetadata const r = result_metadata(m, 640, 480);
    double const ms = MillisecondsSince(t0);
    std::printf("  timing: %zu bytes of EXIF copied in %.1f ms\n", m.exif.size(), ms);
    CHECK(ms < 2000.0);
    CHECK(r.exif.size() == m.exif.size());
}

// The usual chain, IFD0 to the EXIF IFD to the interoperability IFD, is still followed.
TEST(exif_sub_ifd_gets_the_result_size)
{
    SourceMetadata m;
    m.exif = ExifWithOneEntry(0x8769, 4, 26);
    Put16(m.exif, 26, 2);
    PutEntry(m.exif, 28, 0xA002, 4, 4000);
    PutEntry(m.exif, 40, 0xA005, 4, 56);
    Put32(m.exif, 52, 0);
    Put16(m.exif, 56, 1);
    PutEntry(m.exif, 58, 0xA003, 4, 3000);
    Put32(m.exif, 70, 0);
    ResultMetadata const r = result_metadata(m, 640, 480);
    CHECK(r.exif.size() == m.exif.size());
    if (r.exif.size() != m.exif.size()) return;
    CHECK(r.exif[36] == (640 & 0xFF) && r.exif[37] == (640 >> 8));
    CHECK(r.exif[66] == (480 & 0xFF) && r.exif[67] == (480 >> 8));
}

// Some phones write the size in the first IFD too.
TEST(exif_first_ifd_gets_the_result_size)
{
    SourceMetadata m;
    m.exif = {'I', 'I', 42, 0};
    Put32(m.exif, 4, 8);
    Put16(m.exif, 8, 2);
    PutEntry(m.exif, 10, 0x0100, 4, 4000);
    PutEntry(m.exif, 22, 0x0101, 3, 3000);
    Put32(m.exif, 34, 0);
    ResultMetadata const r = result_metadata(m, 640, 480);
    CHECK(r.exif.size() == m.exif.size());
    if (r.exif.size() != m.exif.size()) return;
    CHECK(r.exif[18] == (640 & 0xFF) && r.exif[19] == (640 >> 8));
    CHECK(r.exif[30] == (480 & 0xFF) && r.exif[31] == (480 >> 8));
}

// Pixels that were converted from Adobe RGB are sRGB; those of a file without a profile are as the tag says.
TEST(exif_color_space_is_srgb_after_a_conversion)
{
    for (bool converted : {false, true})
    {
        SourceMetadata m;
        m.converted = converted;
        m.exif = ExifWithOneEntry(0x8769, 4, 26);
        Put16(m.exif, 26, 1);
        PutEntry(m.exif, 28, 0xA001, 3, 0xFFFF);
        Put32(m.exif, 40, 0);
        m.xmp = "<x:xmpmeta xmlns:x=\"adobe:ns:meta/\"><rdf:Description exif:ColorSpace=\"65535\"/></x:xmpmeta>";
        ResultMetadata const r = result_metadata(m, 640, 480);
        CHECK(r.exif.size() == m.exif.size());
        if (r.exif.size() != m.exif.size()) return;
        CHECK((r.exif[36] | r.exif[37] << 8) == (converted ? 1 : 0xFFFF));
        CHECK(r.xmp.find(converted ? "ColorSpace=\"1\"" : "ColorSpace=\"65535\"") != std::string::npos);
    }
}

// An orientation stored as LONG is applied to the pixels, so the copy must say 1, like one stored as SHORT.
TEST(exif_orientation_stored_as_long_is_applied_and_reset)
{
    for (uint32_t type : {3u, 4u})
    {
        SourceMetadata m;
        m.exif = ExifWithOneEntry(0x0112, type, 6);
        CHECK(exif_block_orientation(m.exif) == 6);
        ResultMetadata const r = result_metadata(m, 640, 480);
        CHECK(exif_block_orientation(r.exif) == 1);
    }
}
