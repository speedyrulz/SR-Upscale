// What the Touch-up panel remembers from start to start, and its colors. Plain C++.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace srup_app
{
    struct HintColor // a* and b* in hundredths, -12800..12800, as TouchAction has them: light and dark come from the photo
    {
        int16_t a = 0, b = 0;
        bool operator==(HintColor const&) const = default;
    };
    struct Rgb8
    {
        uint8_t r = 0, g = 0, b = 0;
        bool operator==(Rgb8 const&) const = default;
    };

    HintColor HintOf(Rgb8 color); // what is left of a color without its lightness

    struct Hsv
    {
        double hue = 0;                   // 0..360, 360 left out
        double saturation = 0, value = 0; // 0..1
    };
    // sRGB, 0..1. What a color does not say is taken from `keep`: the hue of a gray, hue and saturation of black.
    std::array<double, 3> RgbOf(Hsv const& color);
    Hsv HsvOf(std::array<double, 3> const& rgb, Hsv const& keep = {});

    // A color as the panel has it: the hint that goes to the photo, and the color the user sees and changes. This one keeps its hue when saturation or
    // value is 0. In whole numbers, so that it comes back from the settings as it was.
    struct PanelColor
    {
        HintColor hint;
        int32_t hue = 0;                   // hundredths of a degree, 0..35999
        int32_t saturation = 0, value = 0; // hundredths of a percent, 0..10000
        bool operator==(PanelColor const&) const = default;
    };
    PanelColor PanelColorOf(Hsv const& color); // with its hint
    PanelColor PanelColorOf(Rgb8 color);
    PanelColor PanelColorOf(HintColor hint); // of a hint alone: with a lightness that shows it well
    PanelColor PanelColorOf(HintColor hint, double lightness); // L*, 0..100
    Hsv HsvOf(PanelColor const& color);
    Rgb8 RgbOf(PanelColor const& color);
    int16_t PickedLight(PanelColor const& color); // L* in hundredths, for TouchAction::light; -1 for a gray, which has none
    std::wstring HexOf(Rgb8 color); // "#8B8556"
    // "#8B8556", "8b8556" and "#fa0", with blanks around it. nullopt: no color.
    std::optional<Rgb8> ParseHex(std::wstring_view text);

    struct HintPreset
    {
        wchar_t const* key; // of its name in the text resources
        PanelColor color;
    };
    std::array<HintPreset, 12> const& HintPresets(); // Gray is the first

    // Whether a color means gray, on a photo that is colored from black and white: Saturation 0. Any other is a color, however dull; many things on old photos
    // are. (Black has no hue at any saturation.)
    bool IsGray(PanelColor const& color);
    // The same of a stroke or fill (TouchAction). One of so little color without a lightness is a gray: PickedLight gives it none, and before there was a
    // lightness such colors were taken for gray.
    bool IsGray(HintColor hint, int16_t light);

    // The colors that a look brings for its strokes (srup_adapter_palette): they are shown after Gray, in place of the other presets.
    struct LookColor
    {
        std::wstring name;
        PanelColor color;
        bool operator==(LookColor const&) const = default;
    };
    using LookPalette = std::vector<LookColor>; // 1 to 11

    inline constexpr size_t kOwnColors = 5;

    enum class ViewTool : uint8_t; // TouchView.h

    struct TouchPanel
    {
        bool open = false;
        ViewTool tool{};      // the one chosen last, never the eyedropper; at first Move
        bool hold = false;    // the button Hold: a new color, strength or area goes to what is held, too
        double paneWidth = 0; // in effective pixels; 0: the default
        PanelColor color = HintPresets()[3].color; // Olive
        std::optional<PanelColor> base;            // the color that Adjust has made `color` of; none: it is as it was chosen
        bool forGray = false;                      // `color` only stands in for Gray (OfferGray): the settings file gets Gray
        std::vector<PanelColor> own;               // "Your colors", the newest first
        int32_t size = 60;           // on the screen, of all tools
        int32_t feather = 50, strength = 100;        // Brush; the Eraser has its feather
        int32_t toneFeather = 70, toneStrength = 30; // Dodge, Burn
        int32_t area = 1;                            // Fill: 0 small, 1 medium, 2 large
        int32_t redrawFeather = 30, method = 0;      // Restore; how: 0 clear, 1 soft
        bool colorsOpen = true, wholeOpen = true; // the two groups
        bool pickerHsl = false;                   // the numbers in the color picker: hue, saturation and lightness, else red, green and blue
        bool operator==(TouchPanel const&) const = default;

        void Normalize();
        int32_t& FeatherOf(ViewTool t); // tools that do much the same share one
        int32_t FeatherOf(ViewTool t) const { return const_cast<TouchPanel*>(this)->FeatherOf(t); }
        void Choose(PanelColor const& c);
        // Another saturation and value for the chosen color, as a PanelColor has them. Back at those of the color that was chosen, it is that one again.
        void Adjust(int32_t saturation, int32_t value);
        PanelColor const& Base() const { return base ? *base : color; }
        // The same with the numbers of the two sliders, 0..100. That of the chosen color stands for its own value, to the last digit.
        // false: it is that number already, and nothing changes.
        static int32_t Percent(int32_t hundredths) { return (hundredths + 50) / 100; }
        bool SetSaturation(int32_t percent);
        bool SetBrightness(int32_t percent);
        void AddOwn(PanelColor c); // first; what looks the same is not there twice, and the sixth goes
        void RemoveOwn(size_t index);
        // The preset Gray is not offered on a photo that is colored from black and white (IsGray). Where it is the chosen color, `instead` stands in for
        // it until a photo comes that it is for, or the user takes a color. true: the chosen color is another one now.
        bool OfferGray(bool offered, PanelColor const& instead);
    };
    // Lines of the settings file, "touch_up_...". Read: false when the key is not one of these; a value that is none changes nothing.
    std::string WriteTouchPanel(TouchPanel const& p);
    bool ReadTouchPanel(TouchPanel& p, std::string_view key, std::string_view value);
}
