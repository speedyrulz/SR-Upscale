// "Small face fix" for one photo: which heads are drawn again, in which windows, and what the saved picture's record says of it. The finder is
// FaceFinder.h, the rules are FaceRules.h. Plain C++, nothing remembered: the same finds give the same plan, in any order, on every computer.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "FaceRules.h"
#include "Redraw.h"
#include "Sizes.h"

namespace srup_app
{
    struct JsonValue; // Restore.h

    struct SmallFaces
    {
        PixelSize input;                 // of the job, in whose pixels everything here is
        std::vector<HeadBox> heads;      // the small ones, on quarters of a pixel, as the record has them; the finds of the second search last
        size_t first = 0;                // so many are of the first search: these alone have chosen the windows
        std::vector<FaceWindow> windows; // each head in one of them
        std::vector<FaceBox> known;      // every face that was found, the large ones too, so that none is found anew. Not in the record
        bool searched = false;           // the second search is done, or there is none to do
    };

    // From the first search. `scale`: of the upscale.
    SmallFaces FacesOf(std::vector<FaceBox> found, PixelSize input, double scale);
    // With what the second search has found: found[i] in the redrawn window i, in pixels of the input from the window's corner. Only heads that are small,
    // new, and lie wholly in a window. The windows stay the same ones.
    SmallFaces WithMore(SmallFaces faces, std::vector<std::vector<FaceBox>> const& found, double scale);

    // The finds of the second search again, now that the windows are drawn: `laid`, for each window, whether its drawing is laid back. A head in one that is
    // not goes to the one that is in which it lies deepest. Nothing: there is none to move. A record's faces come out as they were when it was made.
    std::optional<SmallFaces> Settled(SmallFaces const& faces, std::vector<bool> const& laid);

    // The windows as places to redraw, from the top down. `strokes`: the places of the Restore brush, which lie on top of the faces.
    std::vector<RedrawPlace> PlacesOf(SmallFaces const& faces, std::vector<RedrawPlace> const& strokes);
    // One of them, drawn, ready for LayBack.h: its heads as ellipses, without what a stroke has there. Nothing: the drawing does not fit, or it is out of focus there.
    std::optional<LayWindow> FaceWindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale);

    // For "options.small_faces": how many faces there are, and where, so that a later finder or rule changes nothing in a picture that is opened again;
    // and how many of them were `rebuilt`: the others are out of focus. All are in it, for the windows come from them.
    std::string SmallFacesJson(SmallFaces const& faces, size_t rebuilt);
    // The entry of a picture made with the switch `on`: also when nobody could look for faces (`faces` nullptr), or a picture opened again would
    // turn it off. "": no entry, the switch was off.
    std::string SmallFacesEntry(bool on, SmallFaces const* faces, size_t rebuilt = 0);
    // `options`: the record's; nullptr: none.
    bool SmallFacesOn(JsonValue const* options);
    std::optional<SmallFaces> ReadSmallFaces(JsonValue const* options); // nothing: the record has no places, or they are damaged
}
