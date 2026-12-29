// What the Touch-up panel (TouchPane.xaml) asks of the main window. The panel shows and changes the values it remembers (TouchPanel) and the sliders
// of the whole photo; the window owns the photo, the history and the viewer. All on the UI thread.
#pragma once

#include "EditSteps.h" // StepName
#include "TouchPanel.h"
#include "TouchUp.h"
#include "TouchView.h" // ViewTool

#include <memory>
#include <string>

namespace srup_app
{
    struct TouchPaneHost
    {
        virtual TouchPanel& TouchValues() = 0; // the settings': the panel writes into it, then tells with one of the calls below
        virtual void SaveTouchValues() = 0;    // into the settings file, a moment later

        virtual void TouchUndo() = 0;
        virtual void TouchRedo() = 0;
        virtual void TouchReset() = 0;
        virtual void TouchOriginalShown(bool on) = 0; // the Before side is the photo as it is in the file; at the start and else: with the touch-up

        // Another tool is chosen, also the eyedropper (Pick) and the tool that comes back after it. `byPointer`: with the mouse, a pen or a finger;
        // the window then gives the focus to the photo, so that the keys work there at once.
        virtual void TouchToolChanged(ViewTool tool, bool byPointer) = 0;
        virtual void TouchBrushChanged() = 0; // Size or Feather: the ring follows
        // One of these three was chosen: with TouchValues().hold it goes to what was painted last, too.
        // TouchValues().color, also when it was that one already. moving: by a slider, for each move of it; other: by another one than the last time.
        virtual void TouchColorChosen(bool moving, bool other) = 0;
        virtual void TouchStrengthChanged() = 0; // of the hint color; called for each move of the slider
        virtual void TouchAreaChanged() = 0;     // of Fill
        virtual void TouchFillDownload() = 0; // the selection model is wanted
        virtual void TouchMenuOpened() = 0;   // a menu of the panel is there: its window brings a mouse pointer of its own
        // A slider of the whole photo has moved (each move), or was set to 0 by a double-click, or Auto levels was pressed (`atOnce`: a step of its own).
        virtual void TouchTonesChanged(ToneSliders tones, StepName slider, bool atOnce) = 0;
        // The pointer is down on a slider that can change the photo: these, and with Hold those of the hint color; or it has gone up again, which may be
        // told twice. A press beside the thumb moves the slider before this. Keys, the wheel and the number boxes do not hold it.
        virtual void TouchSliderHeld(bool held, bool mouse, uint32_t pointer) = 0;

    protected:
        ~TouchPaneHost() = default;
    };

    // What the window tells the panel: only when something in it is another.
    struct TouchPaneState
    {
        bool contents = false; // it can be used; else all of it is dimmed
        bool undo = false, redo = false, reset = false;
        bool fill = true;                // the selection model is there
        bool strength = true;            // of the hint color: not on a photo that is colored from black and white, and there is no Gray there either
        std::wstring redrawOff;          // why Restore can do nothing here; empty: it can
        std::wstring blurredOff;         // the same of its method for blurred faces alone
        std::wstring flat;               // why the colors of Brush and Fill are laid on as they are; empty: they tell the model what is wanted
        std::shared_ptr<LookPalette const> palette; // of the look that gives the strokes their colors; null: the presets
        std::wstring undoName, redoName; // for screen readers: "Undo: brush stroke"
        ToneSliders tones;               // of the photo shown
        bool operator==(TouchPaneState const&) const = default;
    };
}
