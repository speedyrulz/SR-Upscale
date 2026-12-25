// Draws the viewer: Direct3D 11 and Direct2D on the viewer's SwapChainPanel (UI design 2 and 5). UI thread only.
//
// The picture is never one large texture. The source is kept in host memory as a pyramid of reduced copies; the tiles
// of the level that suits the zoom are uploaded as they come into view and kept in a cache of bounded size. Each tile
// carries a border of its neighbours' pixels and is clipped to its own area, so filtering shows no seams.
//
// Below 100 % the source is drawn straight to the screen with good filtering. At 100 % and above the visible part is
// first drawn at output size (source enlarged with bicubic), then enlarged with no smoothing, so that output pixels
// show as squares (UI design 5.1).
#pragma once

#include <d2d1_3.h>
#include <d3d11_4.h>
#include <dxgi1_3.h>

#include <memory>
#include <unordered_map>

#include "ImageDecode.h"
#include "Sizes.h"
#include "ViewMath.h"

namespace srup_app
{
    class ViewRenderer
    {
    public:
        explicit ViewRenderer(winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel const& panel);
        ~ViewRenderer();
        ViewRenderer(ViewRenderer const&) = delete;
        ViewRenderer& operator=(ViewRenderer const&) = delete;

        // The pane in physical pixels.
        void Resize(uint32_t width, uint32_t height, float scaleX, float scaleY);
        // The decoded source; nullptr shows nothing.
        void SetSource(std::shared_ptr<ImagePyramid const> source);
        // The upscaled side: a pyramid whose level 0 is drawn over the whole displayed image, transparent where nothing
        // is computed yet (the source shows there). nullptr: the "after" side shows the source too.
        void SetAfter(std::shared_ptr<ImagePyramid const> after);
        void ReplaceAfter(std::shared_ptr<ImagePyramid const> copy); // the same pixels in other memory
        // What the "after" side shows where nothing is computed yet, in place of the source: the source with the colours to
        // come (`region` of it fills the displayed image). nullptr: the source.
        void SetAfterSource(std::shared_ptr<ImagePyramid const> source, SourceRect region);
        // Level-0 pixels [x0, x1) x [y0, y1) of the "after" pyramid changed: its cached tiles there are uploaded again.
        void InvalidateAfter(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1);
        // A stream of frames (the video player) drawn in place of the pyramids: `before` stretched over the displayed
        // image, `after` over it on its side of the divider (null: "before" everywhere). Each frame is one texture, uploaded
        // when it changes. ClearStream returns to the pyramids, which are kept meanwhile.
        void SetStreamFrames(std::shared_ptr<HostImage const> before, std::shared_ptr<HostImage const> after);
        void ClearStream();
        // The colour of what the picture leaves: the theme's (MainWindow::SetupViewer). The window's own backdrop
        // showed through a transparent swap chain and kept the old theme's colour until a resize.
        void SetBackground(D2D1_COLOR_F color) { m_background = color; }
        bool Streaming() const { return m_streamBefore != nullptr; }
        // How the source maps to the displayed image: `region` of the source fills displayW x displayH.
        void SetGeometry(SourceRect region, double displayW, double displayH);
        // What is left and right of the divider; Before, After: that side everywhere.
        enum class Sides { BeforeAfter, AfterBefore, Before, After };
        // Draws and presents. `dividerX` is the divider's position in physical pixels from the pane's left edge. False when
        // the graphics device was lost while presenting (it is recreated by the next Render, which the caller should ask
        // for); reported once per loss, so a device that keeps failing does not make the caller loop.
        bool Render(ViewState const& view, double dividerX, Sides sides);

        struct Stats
        {
            double renderMs = 0;   // the last Render call, presenting included
            int uploads = 0;       // tiles uploaded by it
            double uploadMs = 0;   // time spent uploading them
            int tilesDrawn = 0;
            int level = 0;         // pyramid level drawn
            size_t cacheBytes = 0; // tiles held on the graphics card
        };
        Stats const& LastStats() const { return m_stats; }

    private:
        struct Tile
        {
            winrt::com_ptr<ID2D1Bitmap1> bitmap;
            D2D1_RECT_F bordered{}; // in level pixels
            uint64_t lastFrame = 0;
            size_t bytes = 0;
        };

        bool CreateDevice();
        void CreateSwapChain();
        void CreateTarget();
        void ReleaseDevice();
        // Draws `src` (its `region` filling the displayed image) through `displayToTarget`, which scales by
        // `targetScale`; `targetVisible` is the target area that needs drawing. `layer` keys the tile cache.
        void DrawLayer(ImagePyramid const& src, SourceRect const& region, uint64_t layer, D2D1_INTERPOLATION_MODE enlarge,
                       D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible);
        // `after`: the part of `targetVisible` that shows the "after" side; empty for none.
        void DrawBoth(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible, D2D1_RECT_F const& after);
        void DrawStream(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& after);
        // The texture of a stream frame, uploaded again when the frame changed or the device was recreated.
        ID2D1Bitmap1* StreamBitmap(std::shared_ptr<HostImage const> const& frame, winrt::com_ptr<ID2D1Bitmap1>& bitmap, HostImage const*& uploaded);
        Tile* GetTile(ImagePyramid const& src, uint64_t layer, int level, uint32_t tx, uint32_t ty);
        void DropLayer(uint64_t layer); // its cached tiles
        void Trim();

        winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel m_panel{nullptr};
        winrt::com_ptr<ID3D11Device> m_d3d;
        winrt::com_ptr<ID2D1Factory1> m_factory;
        winrt::com_ptr<ID2D1Device> m_d2d;
        winrt::com_ptr<ID2D1DeviceContext> m_ctx;
        winrt::com_ptr<IDXGISwapChain1> m_swapChain;
        winrt::com_ptr<ID2D1Bitmap1> m_target;
        winrt::com_ptr<ID2D1Bitmap1> m_intermediate;
        D2D1_SIZE_U m_intermediateSize{};
        uint32_t m_width = 1, m_height = 1;
        float m_scaleX = 1, m_scaleY = 1;

        std::shared_ptr<ImagePyramid const> m_source;
        std::shared_ptr<ImagePyramid const> m_after;
        SourceRect m_region{};
        std::shared_ptr<ImagePyramid const> m_afterSource;
        SourceRect m_afterSourceRegion{};
        double m_displayW = 0, m_displayH = 0;
        std::shared_ptr<HostImage const> m_streamBefore, m_streamAfter;
        winrt::com_ptr<ID2D1Bitmap1> m_streamBeforeBitmap, m_streamAfterBitmap;
        HostImage const* m_streamBeforeUploaded = nullptr; // the frame in each texture
        HostImage const* m_streamAfterUploaded = nullptr;
        std::unordered_map<uint64_t, Tile> m_tiles;
        size_t m_cacheBytes = 0;
        uint64_t m_frame = 0;
        D2D1_COLOR_F m_background{0, 0, 0, 1};
        bool m_deviceLostReported = false; // Render has returned false for a loss and no frame has been presented since
        Stats m_stats;
    };
}
