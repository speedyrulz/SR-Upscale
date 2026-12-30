// The strokes and fills of a photo that is colored from black and white (MainWindow::LinesBy), as the model sees them and as they are on the screen:
//   They have no Strength: each is laid on whole. How much of it the model is shown, its signal says (strokes_shown).
//   When later ones of other colors cover more than half of one, what is left of it goes too: who changes a color paints over it roughly, and the
//   model would mix the two.
// It is worked out from the list of actions each time and is in no record: undone, the later stroke gives the earlier one back. It does not depend on the
// part of the photo that is upscaled, nor on a job's size. Plain C++. Memory that is not there: std::bad_alloc.
#pragma once

#include <vector>

#include "TouchUp.h"

namespace srup_app
{
    // `actions` without those that go, every color at Strength 100; all others stay as they are. For any thread. What has been measured is kept for the next call:
    // one more stroke is one more to be drawn. Told to stop: `actions`.
    std::vector<TouchActionPtr> StrokesOnGrey(std::vector<TouchActionPtr> const& actions, PixelSize photo, StopAsked const& stop = {});
    // One as it is among them: a color at Strength 100.
    TouchActionPtr WholeOnGrey(TouchActionPtr const& a);
}
