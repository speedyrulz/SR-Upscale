// The slider for the size of a brush (the Touch-up panel). It is finer at the small end: its place goes from 0 to 100, and SizeToSlider and
// SliderToSize (TouchView.h) tell which size that is. A screen reader, and any other program that reads the window, hears and sets the size.
// (WinUI announces the place first; the size follows at once, and is what the slider answers when it is asked.)
#pragma once

namespace winrt::SRUpscale::implementation
{
    Microsoft::UI::Xaml::Controls::Slider MakeSizeSlider();
}
