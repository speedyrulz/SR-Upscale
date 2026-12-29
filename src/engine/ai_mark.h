// What a result's XMP says of the part that AI had in the picture: the IPTC property DigitalSourceType, whose value is an address of the IPTC's own
// list. A result says it once. What the source says of itself, that it came out of a camera for one, is no longer so for the result; but a source
// that is AI's work already stays that, whatever is done to it here.
#pragma once

#include <string>

#include "srup.h"

namespace srup {

inline constexpr const char* kIptcExtNamespace = "http://iptc.org/std/Iptc4xmpExt/2008-02-29/";
inline constexpr const char* kSourceTypes = "http://cv.iptc.org/newscodes/digitalsourcetype/";  // before each of the values

// The value for a result, one of kSourceTypes: by what was done, and by what the source's packet says ("": there is none).
std::string source_type_of(srup_ai_use use, const std::string& source_xmp);

// `xmp`, the source's packet as it goes into the result, with that value in it exactly once, whatever it had of the property: under any prefix, as an
// element or an attribute, in one place or several. An empty packet, or one that is no whole XML with an RDF part, gives xmp_of_source_type.
std::string xmp_with_source_type(const std::string& xmp, const std::string& value);
std::string xmp_of_source_type(const std::string& value);  // a packet with nothing else

}  // namespace srup
