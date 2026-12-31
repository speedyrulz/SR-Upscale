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
#include "SoftParts.h"

namespace srup_app
{
    struct JsonValue; // Restore.h

    struct SoftFaces // what the soft parts begin with (SoftParts.h)
    {
        std::vector<SoftHead> heads; // on quarters, from the top down
        bool judged = false;         // they are the flagged ones already, or it is known that there are none: from a record
    };

    struct SmallFaces
    {
        PixelSize input;                 // of the job, in whose pixels everything here is
        std::vector<HeadBox> heads;      // the small ones, on quarters of a pixel, as the record has them; the finds of the second search last
        size_t first = 0;                // so many are of the first search: these alone have chosen the windows
        size_t crowd = 0;                // and so many of these, the first ones, are people in a crowd (InCrowd), each with what is around the head (CrowdBox)
        std::vector<FaceWindow> windows; // each head in one of them
        std::vector<FaceBox> known;      // every face that was found, the large ones too, so that none is found anew. Not in the record
        bool upscaled = true;            // they are drawn from the finished upscale (FaceFinish.h); false: from the photo, as until 0.5.0. A record says it
        bool searched = false;           // the second search is done, or there is none to do
        SoftFaces soft;                  // of the first search and the extra look, never of the second search, whatever the scale. Only an upscale at 4x asks for it
    };

    // Whether some of a window's heads are of a crowd: then its drawing is laid back also when it is haze (RedrawnCut::LiesOn).
    bool OfCrowd(SmallFaces const& faces, FaceWindow const& window);

    // From the first search, with its weak finds (kWeakFace), which count in a crowd only. `scale`: of the upscale. `blurred`: what the extra look has found (FindBlurred in FaceFinder.h). Those that are none of `found` add
    // heads to `soft`, and change nothing else. `anyWitness`: a crowd as until 0.5.0, for comparisons.
    SmallFaces FacesOf(std::vector<FaceBox> found, PixelSize input, double scale, std::vector<FaceBox> blurred = {}, bool anyWitness = false);
    // With what the second search has found: found[i] in the redrawn window i, in pixels of the input from the window's corner. Only heads that are small,
    // new, and lie wholly in a window. The windows stay the same ones.
    SmallFaces WithMore(SmallFaces faces, std::vector<std::vector<FaceBox>> const& found, double scale);

    // For each window, whether its drawing is laid back. `drawn`: in their order; nullptr: none.
    std::vector<bool> LaidOf(SmallFaces const& faces, std::vector<RedrawnCutPtr> const& drawn);
    // The finds of the second search again, now that the windows are drawn: `laid`, for each window, whether its drawing is laid back. A head in one that is
    // not goes to the one that is in which it lies deepest. Nothing: there is none to move. A record's faces come out as they were when it was made.
    std::optional<SmallFaces> Settled(SmallFaces const& faces, std::vector<bool> const& laid);

    // The windows as places to redraw, from the top down. `strokes`: the places of the Restore brush, which lie on top of the faces; `soft`: its strokes
    // with Soft, to which they give way, too.
    std::vector<RedrawPlace> PlacesOf(SmallFaces const& faces, std::vector<RedrawPlace> const& strokes, std::vector<RedrawSoft> const& soft = {});
    // Takes the heads out of the place of a window (as PlacesOf gives it) that lie in soft parts: a sharp face in a soft picture would show. Never out of
    // SmallFaces. `sigma` stays that of all heads of the window; without heads left it is `covered`. How many were taken out: with 0 the place is as before.
    // `soft`: the finished map; `scale`: of the upscale.
    size_t LeaveCovered(RedrawPlace& place, SoftMap const& soft, int32_t scale);
    // The same for all of them, as PlacesOf gives them. Whether a window is covered goes by its heads of the first search alone: it is not drawn for one that the
    // second search has found in a window beside it, and that Settled gives back to that one.
    size_t LeaveCovered(std::vector<RedrawPlace>& places, SmallFaces const& faces, SoftMap const& soft, int32_t scale);
    // One of them, drawn, ready for LayBack.h: its heads as ellipses, without what a stroke has there. Nothing: the drawing does not fit, or it is out of focus there.
    std::optional<LayWindow> FaceWindowOf(RedrawPlace const& place, RedrawnCutPtr const& drawn, int32_t scale);

    // For "options.small_faces": how many faces there are, and where, so that a later finder or rule changes nothing in a picture that is opened again;
    // and how many of them were `rebuilt`: the others are out of focus. All are in it, for the windows come from them.
    // `soft`: the flagged heads, when soft parts with some lie in the picture; nullptr or empty: none do. Of faces that are not `upscaled` the text is that of 0.5.0.
    std::string SmallFacesJson(SmallFaces const& faces, size_t rebuilt, std::vector<SoftHead> const* soft = nullptr);
    // The entry of a picture made with the switch `on`: also when nobody could look for faces (`faces` nullptr), or a picture opened again would
    // turn it off. "": no entry, the switch was off. With heads in `soft`, `faces` has to be there, if only with its `input`.
    std::string SmallFacesEntry(bool on, SmallFaces const* faces, size_t rebuilt = 0, std::vector<SoftHead> const* soft = nullptr);
    // `options`: the record's; nullptr: none.
    bool SmallFacesOn(JsonValue const* options);
    // Nothing: the record has no places, or they are damaged, or drawn in a way that is not known here. `soft` is judged in any case: without its part (0.5.0), or with one that is damaged or of a
    // rule that is not known here, there are no soft parts.
    std::optional<SmallFaces> ReadSmallFaces(JsonValue const* options);
}
