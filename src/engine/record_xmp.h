// The parameter record in an XMP packet, for JPEG and WebP results (a PNG keeps it in its own iTXt chunk).
//
// The record's JSON text is the content of an element srup:Record, and the "Software" text that of srup:Software, in
// an rdf:Description of their own, under a private namespace:
//
//   <rdf:Description rdf:about="" xmlns:srup="http://ns.sr-upscale.invalid/record/1.0/">
//    <srup:Record>{ ...the JSON, XML-escaped... }</srup:Record>
//    <srup:Software>SR Upscale 1.2.3</srup:Software>
//   </rdf:Description>
//
// The namespace's host is under .invalid, a top-level domain reserved never to exist (RFC 2606): the name can belong
// to no one else. The Description goes into the source's packet (before its closing RDF tag), or into a minimal
// packet when the source has none. Readers find the namespace by its URI, whatever prefix a later tool gave it, and
// take the property as an element or as an attribute.
#pragma once

#include <string>

namespace srup {

inline constexpr const char* kRecordXmpNamespace = "http://ns.sr-upscale.invalid/record/1.0/";

// Removes the record's properties (srup:Record, srup:Software, under any prefix bound to the namespace, and the name of an
// extension with the record) from a packet, and a Description left empty by that; "" when no Description is left at all (a packet that held only a
// record). A packet without them is returned unchanged, byte for byte.
std::string xmp_without_record(const std::string& xmp);

// The packet without the name of an extension, which is in segments that are never copied; without one it is unchanged.
std::string xmp_without_extension(const std::string& xmp);

// `source_xmp` (already without a record) with the record added; when it is empty or has no closing RDF tag to put it before,
// `least`, a packet that every result has, with the record; and without that a minimal packet.
std::string xmp_with_record(const std::string& source_xmp, const std::string& json, const std::string& software, const std::string& least = {});
std::string xmp_minimal_record(const std::string& json, const std::string& software);
std::string xmp_packet_of(const std::string& description);  // a packet with one Description, which begins with a line break

// A JPEG's segment holds 64 KB, which a record with a touch-up can pass. Then the record is alone in a second packet, which goes into as
// many segments as it needs (the XMP standard's "extended XMP"), and the first packet has the name of the second, its MD5, in
// xmpNote:HasExtendedXMP, beside srup:Software.
std::string xmp_extension_record(const std::string& json);
std::string xmp_with_extension(const std::string& source_xmp, const std::string& software, const std::string& name, const std::string& least = {});
// The name of the extension in a first packet without a record, "" when there is none. *ours: the packet is one made so (it has srup:Software,
// which goes into *software); else another program's extension, in which a record can still be.
std::string xmp_extension_of(const std::string& xmp, bool* ours, std::string* software);

// The packet with the white-space padding before its closing "<?xpacket end" cut to one line break (the padding is
// room for editing in place; a JPEG segment has a size limit).
std::string xmp_without_padding(const std::string& xmp);

// False when the text holds a control character (other than tab, line feed and carriage return) that XML 1.0 cannot
// carry, not even as a character reference.
bool xml_can_carry(const std::string& s);

enum class XmpRecord { None, Found, Damaged };
// Looks for the record in a packet. Found: *json and *software set (software may be empty). Damaged: *why says
// what is wrong (an unclosed element, a bad character reference).
XmpRecord xmp_find_record(const std::string& xmp, std::string* json, std::string* software, std::string* why);

}  // namespace srup
