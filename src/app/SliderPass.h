// The sliders of Touch-up on the graphics card: a tile of the viewer, made with one position of them, as it is with another, by a pixel shader. The
// same as TouchShow does with srup_touch_move where there are no strokes, but for one step of 8 bits (some more in a few pixels), in a tenth of the time. Direct3D 11, feature
// level 10.0. No WinUI: the unit tests compile it. One thread, that of the device's context.
#pragma once

#include <d3d11.h>
#include <winrt/base.h>

#include <memory>
#include <vector>

#include "Knots.h"
#include "Sizes.h"
#include "TouchShow.h"

struct srup_touch_plane; // srup.h

namespace srup_app
{
    class SliderPass
    {
    public:
        // nullptr: this device cannot. All of its pictures go with it.
        static std::unique_ptr<SliderPass> Make(ID3D11Device* device, MoveNumbers numbers);

        // Pixels on the card. BGRA8 premultiplied, or in linear light, 16 bits as floats (`plain`).
        struct Picture
        {
            winrt::com_ptr<ID3D11Texture2D> texture;
            winrt::com_ptr<ID3D11ShaderResourceView> from;
            winrt::com_ptr<ID3D11RenderTargetView> to; // only of one that is drawn into
            explicit operator bool() const { return texture != nullptr; }
        };
        Picture Pixels(uint32_t w, uint32_t h, void const* bgra, size_t stride) const; // empty: it has failed
        Picture Target(uint32_t w, uint32_t h) const;
        Picture Plain(uint32_t w, uint32_t h, uint16_t const* halves) const; // linear light, as Halves gives it, w * h * 4
        Picture Knot(uint32_t w, uint32_t h, uint32_t const* packed) const;  // ComposeKnots
        Picture Copy(Picture const& of) const;                               // of a Target
        static void Halves(float const* rgb, size_t pixels, uint16_t* to);   // on any thread
        static constexpr size_t kPlainBytes = 8;                             // of a pixel

        // A slider of the options pane: the tile is a mixture of pictures that were made with it at two or three places (Knots.h).
        struct Mix
        {
            Picture const* knots = nullptr; // 3, the last may be empty
            KnotWeights now{}, was{};
            bool onTop = false; // strokes lie over it: `own`, which was made with `was`, is changed by the difference, and `move` does not count
        };
        // The pixels `part` of `to`: those of `own`, which has them as `move` says, `on`: all of it. `plain`: the same without any sliders, or nullptr. false: nothing
        // is drawn, and nothing will be. In any order with Direct2D's calls on the same device, but it must have been flushed. Done after the last one of a frame.
        // `mix`: that in place of `own`.
        bool Draw(CardMove const& move, SourceRect const& on, uint32_t w, uint32_t h, Picture const& own, Picture const* plain, Picture const& to, PixelRect const& part,
                  Mix const* mix = nullptr);
        void Done();
        // How long the card has worked from the first Draw to a Done, for one of the last frames, once: it is asked without waiting. false: not known yet.
        bool Took(double& ms);
        // What it keeps from one frame to the next: another photo comes, or nothing moves any more.
        void Forget()
        {
            m_planes.clear(), m_ready.clear();
            m_between[0] = m_between[1] = {};
        }

    private:
        struct Constants;
        // How light the photo is, and how light it is around each place at one position. They stay for as long as a move goes on from it or to it.
        struct Plane
        {
            SliderPositionPtr of; // (its memory is there while this is)
            float const* light = nullptr;
            Picture picture;
        };
        struct Ready
        {
            SliderPositionPtr of;
            uint32_t w = 0, h = 0; // of `around`
            Picture around, back;
            bool made = false; // `around` is that of this position
            uint64_t used = 0;
        };
        struct Clock
        {
            winrt::com_ptr<ID3D11Query> all, begin, end;
            bool runs = false, asked = false;
        };
        SliderPass(ID3D11Device* device, MoveNumbers numbers);
        bool Create();
        Picture Texture(uint32_t w, uint32_t h, DXGI_FORMAT format, bool target, void const* px, size_t stride) const;
        bool Write(ID3D11Buffer* buffer, void const* from, size_t bytes);
        void Pass(ID3D11PixelShader* shader, ID3D11RenderTargetView* to, uint32_t w, uint32_t h, std::initializer_list<ID3D11ShaderResourceView*> from, D3D11_RECT const& part);
        Ready* Of(SliderPositionPtr const& position);
        bool Around(Ready& ready, float const (&end)[24], srup_touch_plane const& plane);
        void Begin();

        winrt::com_ptr<ID3D11Device> m_device;
        winrt::com_ptr<ID3D11DeviceContext> m_context;
        MoveNumbers m_numbers;
        winrt::com_ptr<ID3D11VertexShader> m_all;
        winrt::com_ptr<ID3D11PixelShader> m_tile, m_adjust, m_start, m_across, m_down, m_line;
        winrt::com_ptr<ID3D11Buffer> m_move, m_box;
        winrt::com_ptr<ID3D11RasterizerState> m_raster;
        Picture m_gamut, m_between[2];
        uint32_t m_betweenW = 0, m_betweenH = 0;
        std::vector<Plane> m_planes;
        std::vector<Ready> m_ready;
        uint64_t m_uses = 0;
        bool m_begun = false;
        Clock m_clocks[4]; // for so many frames that the card may be behind
    };
}
