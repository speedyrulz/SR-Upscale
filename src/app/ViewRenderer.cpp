#include "pch.h"
#include "ViewRenderer.h"

#include <microsoft.ui.xaml.media.dxinterop.h>

#include <atomic>
#include <cfloat>

namespace srup_app
{
    namespace
    {
        constexpr uint32_t kTile = 512;                    // tile size on the graphics card, before its border
        constexpr uint32_t kBorder = 8;                    // neighbours' pixels around each tile, for filtering
        // The layers, bottom first: the top two bits of a cached tile's key.
        constexpr uint64_t kSourceLayer = uint64_t(ViewLayer::Before), kAfterSourceLayer = uint64_t(ViewLayer::StandIn), kAfterLayer = uint64_t(ViewLayer::After);
        constexpr size_t kAlone = 65536; // pixels to paint that are not worth starting threads for
        constexpr int32_t kRows = 64;    // of a tile that a thread paints at a time
        bool SameRegion(SourceRect const& a, SourceRect const& b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }
        constexpr size_t kFew = 150000;  // pixels in view of a picture that is painted at once where there is nothing else to show
        constexpr D2D1_PIXEL_FORMAT kFormat{DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED};

        double Now()
        {
            static LARGE_INTEGER freq = [] {
                LARGE_INTEGER f;
                QueryPerformanceFrequency(&f);
                return f;
            }();
            LARGE_INTEGER t;
            QueryPerformanceCounter(&t);
            return t.QuadPart * 1000.0 / freq.QuadPart;
        }

        D2D1_POINT_2F Apply(D2D1_MATRIX_3X2_F const& m, float x, float y)
        {
            return {x * m._11 + y * m._21 + m._31, x * m._12 + y * m._22 + m._32};
        }

        // A cached tile's key: the layer in the top two bits, then the level and the place.
        uint64_t KeyOf(uint64_t layer, int level, uint32_t tx, uint32_t ty) { return (layer << 62) | (uint64_t(level) << 48) | (uint64_t(ty) << 24) | tx; }

        int LevelOf(uint64_t key) { return int((key >> 48) & 0x3FFF); }

        // The part of a level of `size` that such a tile holds, with its border.
        PixelRect TileRect(PixelSize size, uint32_t tx, uint32_t ty)
        {
            uint32_t const x0 = tx * kTile, y0 = ty * kTile;
            uint32_t const bx0 = x0 > kBorder ? x0 - kBorder : 0, by0 = y0 > kBorder ? y0 - kBorder : 0;
            uint32_t const bx1 = std::min(size.w, x0 + kTile + kBorder), by1 = std::min(size.h, y0 + kTile + kBorder);
            return {int32_t(bx0), int32_t(by0), int32_t(bx1 - bx0), int32_t(by1 - by0)};
        }

        PixelRect Both(PixelRect const& a, PixelRect const& b) // what they share; w = 0: nothing
        {
            int32_t const x0 = std::max(a.x, b.x), y0 = std::max(a.y, b.y), x1 = std::min(a.x + a.w, b.x + b.w), y1 = std::min(a.y + a.h, b.y + b.h);
            return x1 > x0 && y1 > y0 ? PixelRect{x0, y0, x1 - x0, y1 - y0} : PixelRect{};
        }

        bool Within(PixelRect const& a, PixelRect const& b) // a in b
        {
            return a.w <= 0 || (b.w > 0 && a.x >= b.x && a.y >= b.y && a.x + a.w <= b.x + b.w && a.y + a.h <= b.y + b.h);
        }

        // Pixels of level 0 in another level, with one more on each side: a reduced one mixes several of level 0.
        PixelRect InLevel(PixelRect const& part, HostImage const& all, HostImage const& lv)
        {
            double const fx = double(lv.w) / all.w, fy = double(lv.h) / all.h;
            int32_t const x0 = int32_t(std::floor(part.x * fx)) - 1, y0 = int32_t(std::floor(part.y * fy)) - 1;
            return {x0, y0, int32_t(std::ceil((double(part.x) + part.w) * fx)) + 1 - x0, int32_t(std::ceil((double(part.y) + part.h) * fy)) + 1 - y0};
        }

        std::vector<PixelRect> Without(PixelRect const& a, PixelRect const& b) // a without b: above, below, left and right of it
        {
            PixelRect const c = Both(a, b);
            if (a.w <= 0 || c.w <= 0) return a.w > 0 ? std::vector<PixelRect>{a} : std::vector<PixelRect>();
            std::vector<PixelRect> rest{{a.x, a.y, a.w, c.y - a.y}, {a.x, c.y + c.h, a.w, a.y + a.h - c.y - c.h}, {a.x, c.y, c.x - a.x, c.h}, {c.x + c.w, c.y, a.x + a.w - c.x - c.w, c.h}};
            std::erase_if(rest, [](PixelRect const& r) { return r.w <= 0 || r.h <= 0; });
            return rest;
        }

        PixelRect Around(PixelRect const& a, PixelRect const& b) // the smallest that has both
        {
            if (a.w <= 0) return b;
            if (b.w <= 0) return a;
            int32_t const x0 = std::min(a.x, b.x), y0 = std::min(a.y, b.y);
            return {x0, y0, std::max(a.x + a.w, b.x + b.w) - x0, std::max(a.y + a.h, b.y + b.h) - y0};
        }
    }

    ViewRenderer::ViewRenderer(winrt::Microsoft::UI::Xaml::Controls::SwapChainPanel const& panel) : m_panel(panel) {}

    ViewRenderer::~ViewRenderer()
    {
        if (m_panel)
            if (auto native = m_panel.try_as<ISwapChainPanelNative>()) native->SetSwapChain(nullptr);
        ReleaseDevice();
    }

    void ViewRenderer::ReleaseDevice()
    {
        m_other = true;
        m_tiles.clear();
        m_cacheBytes = 0;
        DropLate(false); // (their bitmaps are of this device)
        m_pass = nullptr;
        m_passFailed = false;
        m_streamBeforeBitmap = nullptr;
        m_streamAfterBitmap = nullptr;
        m_streamBeforeUploaded = m_streamAfterUploaded = nullptr;
        m_intermediate = nullptr;
        m_intermediateSize = {};
        m_target = nullptr;
        if (m_ctx) m_ctx->SetTarget(nullptr);
        m_ctx = nullptr;
        m_swapChain = nullptr;
        m_d2d = nullptr;
        m_factory = nullptr;
        m_d3d = nullptr;
    }

    bool ViewRenderer::CreateDevice()
    {
        D3D_FEATURE_LEVEL const levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0};
        UINT const flags = D3D11_CREATE_DEVICE_BGRA_SUPPORT;
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                                       m_d3d.put(), nullptr, nullptr);
        m_software = FAILED(hr);
        if (m_software)
            hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION, m_d3d.put(),
                                   nullptr, nullptr);
        if (FAILED(hr)) return false;
        D2D1_FACTORY_OPTIONS options{};
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), &options, m_factory.put_void()))) return false;
        auto dxgi = m_d3d.as<IDXGIDevice>();
        winrt::com_ptr<IDXGIAdapter> adapter;
        DXGI_ADAPTER_DESC card{};
        if (SUCCEEDED(dxgi->GetAdapter(adapter.put())) && SUCCEEDED(adapter->GetDesc(&card)) && card.VendorId == 0x1414 && card.DeviceId == 0x8C)
            m_software = true; // Windows' own, where there is no driver
        if (FAILED(m_factory->CreateDevice(dxgi.get(), m_d2d.put()))) return false;
        if (FAILED(m_d2d->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, m_ctx.put()))) return false;
        m_ctx->SetUnitMode(D2D1_UNIT_MODE_PIXELS);
        CreateSwapChain();
        return m_swapChain != nullptr;
    }

    void ViewRenderer::CreateSwapChain()
    {
        auto dxgi = m_d3d.as<IDXGIDevice>();
        winrt::com_ptr<IDXGIAdapter> adapter;
        winrt::com_ptr<IDXGIFactory2> factory;
        if (FAILED(dxgi->GetAdapter(adapter.put())) || FAILED(adapter->GetParent(__uuidof(IDXGIFactory2), factory.put_void()))) return;
        DXGI_SWAP_CHAIN_DESC1 desc{};
        desc.Width = m_width;
        desc.Height = m_height;
        desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        desc.SampleDesc.Count = 1;
        desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
        desc.BufferCount = 2;
        desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
        desc.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED; // each frame is cleared opaque first (SetBackground)
        desc.Scaling = DXGI_SCALING_STRETCH;
        if (FAILED(factory->CreateSwapChainForComposition(m_d3d.get(), &desc, nullptr, m_swapChain.put()))) return;
        if (auto native = m_panel.try_as<ISwapChainPanelNative>()) native->SetSwapChain(m_swapChain.get());
        CreateTarget();
    }

    void ViewRenderer::CreateTarget()
    {
        m_target = nullptr;
        winrt::com_ptr<IDXGISurface> surface;
        if (FAILED(m_swapChain->GetBuffer(0, __uuidof(IDXGISurface), surface.put_void()))) return;
        auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW, kFormat);
        m_ctx->CreateBitmapFromDxgiSurface(surface.get(), &props, m_target.put());
        // One swap chain pixel per physical pixel: undo the panel's scaling to effective pixels.
        if (auto sc2 = m_swapChain.try_as<IDXGISwapChain2>())
        {
            DXGI_MATRIX_3X2_F inverse{1.0f / m_scaleX, 0, 0, 1.0f / m_scaleY, 0, 0};
            sc2->SetMatrixTransform(&inverse);
        }
    }

    void ViewRenderer::Resize(uint32_t width, uint32_t height, float scaleX, float scaleY)
    {
        width = std::max(1u, width);
        height = std::max(1u, height);
        if (width == m_width && height == m_height && scaleX == m_scaleX && scaleY == m_scaleY && m_swapChain) return;
        m_width = width;
        m_height = height;
        m_scaleX = scaleX > 0 ? scaleX : 1;
        m_scaleY = scaleY > 0 ? scaleY : 1;
        if (!m_swapChain) return; // created on the first render
        m_ctx->SetTarget(nullptr);
        m_target = nullptr;
        if (FAILED(m_swapChain->ResizeBuffers(2, m_width, m_height, DXGI_FORMAT_UNKNOWN, 0)))
        {
            ReleaseDevice();
            return;
        }
        CreateTarget();
    }

    void ViewRenderer::SetSource(std::shared_ptr<ImagePyramid const> source)
    {
        DropShown();
        m_source = std::move(source);
        m_other = true;
        m_tiles.clear();
        m_cacheBytes = 0;
        for (int& level : m_complete) level = -1;
        if (m_pass) m_pass->Forget();
    }

    void ViewRenderer::SetAfter(std::shared_ptr<ImagePyramid const> after)
    {
        if (after != m_after) AdjustEnds();
        ReplaceLayer(kAfterLayer, m_after.get(), after.get());
        if (after != m_after) m_beingLaid = {};
        if (m_after && after != m_after) DropShown();
        if (after != m_after) m_shownKnows = false;
        m_after = std::move(after);
    }

    void ViewRenderer::ReplaceAfter(std::shared_ptr<ImagePyramid const> copy) { m_after = std::move(copy); }

    void ViewRenderer::SetAfterSource(std::shared_ptr<ImagePyramid const> source, SourceRect region)
    {
        ReplaceLayer(kAfterSourceLayer, SameRegion(region, m_afterSourceRegion) ? m_afterSource.get() : nullptr, source.get());
        if (m_afterSource && source != m_afterSource) DropShown();
        m_afterSource = std::move(source);
        m_afterSourceRegion = region;
        DropPlain(); // (they are made of it, where there is one)
    }

    // One of the same size, as with a step back, takes the place of what is on screen once it is there; else there is nothing to show meanwhile.
    void ViewRenderer::ReplaceLayer(uint64_t layer, ImagePyramid const* was, ImagePyramid const* now)
    {
        auto const alike = [](HostImage const& a, HostImage const& b) { return a.w == b.w && a.h == b.h; };
        if (!was || !now || !std::equal(was->levels.begin(), was->levels.end(), now->levels.begin(), now->levels.end(), alike)) return DropLayer(layer);
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != layer) continue;
            Free(tile, false, true);
            D2D1_RECT_F const& all = tile.bordered;
            Changed(tile, {int32_t(all.left), int32_t(all.top), int32_t(all.right - all.left), int32_t(all.bottom - all.top)}, false, false);
        }
    }

    void ViewRenderer::DropLayer(uint64_t layer)
    {
        m_complete[layer] = -1;
        m_other = true;
        for (auto it = m_tiles.begin(); it != m_tiles.end();)
        {
            if (it->first >> 62 == layer)
            {
                m_cacheBytes -= it->second.bytes;
                it = m_tiles.erase(it);
            }
            else ++it;
        }
    }

    void ViewRenderer::SetStreamFrames(std::shared_ptr<HostImage const> before, std::shared_ptr<HostImage const> after)
    {
        // The frame in each texture is known by its address, which a later frame can get once this one is freed.
        if (before != m_streamBefore) m_streamBeforeUploaded = nullptr;
        if (after != m_streamAfter) m_streamAfterUploaded = nullptr;
        m_streamBefore = std::move(before);
        m_streamAfter = std::move(after);
    }

    void ViewRenderer::ClearStream()
    {
        m_streamBefore = nullptr;
        m_streamAfter = nullptr;
        m_streamBeforeBitmap = nullptr;
        m_streamAfterBitmap = nullptr;
        m_streamBeforeUploaded = m_streamAfterUploaded = nullptr;
    }

    ID2D1Bitmap1* ViewRenderer::StreamBitmap(std::shared_ptr<HostImage const> const& frame, winrt::com_ptr<ID2D1Bitmap1>& bitmap,
                                             HostImage const*& uploaded)
    {
        if (!frame || !frame->px) return nullptr;
        if (uploaded == frame.get() && bitmap) return bitmap.get();
        double const t0 = Now();
        if (bitmap)
        {
            D2D1_SIZE_U const size = bitmap->GetPixelSize();
            if (size.width != frame->w || size.height != frame->h) bitmap = nullptr;
        }
        if (!bitmap)
        {
            auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
            if (FAILED(m_ctx->CreateBitmap(D2D1::SizeU(frame->w, frame->h), frame->px.get(), static_cast<UINT32>(frame->stride), &props,
                                           bitmap.put())))
                return nullptr;
        }
        else if (FAILED(bitmap->CopyFromMemory(nullptr, frame->px.get(), static_cast<UINT32>(frame->stride))))
            return nullptr;
        uploaded = frame.get();
        ++m_stats.uploads;
        m_stats.uploadMs += Now() - t0;
        return bitmap.get();
    }

    // The player's frames: each one texture stretched over the displayed image (so a source with non-square pixels is
    // shown at its display aspect), smoothed when reduced, "after" with no smoothing when enlarged (its pixels are output
    // pixels), the "before" side enlarged with bicubic as for a still.
    void ViewRenderer::DrawStream(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& afterPart)
    {
        D2D1_RECT_F const display = D2D1::RectF(0, 0, float(m_displayW), float(m_displayH));
        if (ID2D1Bitmap1* before = StreamBitmap(m_streamBefore, m_streamBeforeBitmap, m_streamBeforeUploaded))
        {
            m_ctx->SetTransform(displayToTarget);
            m_ctx->DrawBitmap(before, &display, 1.0f, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, nullptr, nullptr);
            m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        }
        if (afterPart.left >= afterPart.right) return;
        ID2D1Bitmap1* after = StreamBitmap(m_streamAfter, m_streamAfterBitmap, m_streamAfterUploaded);
        if (!after) return;
        D2D1_SIZE_U const size = after->GetPixelSize();
        double const perPixel = std::min(m_displayW / size.width, m_displayH / size.height) * targetScale;
        m_ctx->PushAxisAlignedClip(afterPart, D2D1_ANTIALIAS_MODE_ALIASED);
        m_ctx->SetTransform(displayToTarget);
        m_ctx->DrawBitmap(after, &display, 1.0f,
                          perPixel < 1 - 1e-9 ? D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC : D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR, nullptr, nullptr);
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        m_ctx->PopAxisAlignedClip();
        ++m_stats.tilesDrawn;
    }

    void ViewRenderer::InvalidateAfter(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, bool later)
    {
        if (!m_after || m_after->levels.empty() || x1 <= x0 || y1 <= y0) return;
        m_shownKnows = false; // (it would paint the sliders over pixels that have them)
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != kAfterLayer || size_t(LevelOf(key)) >= m_after->levels.size()) continue;
            HostImage const& lv = m_after->levels[size_t(LevelOf(key))];
            PixelRect const here = Both(InLevel({int32_t(x0), int32_t(y0), int32_t(x1 - x0), int32_t(y1 - y0)}, m_after->levels[0], lv),
                                        TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF)));
            if (here.w <= 0) continue;
            Free(tile, false, true); // (it is of the pixels before)
            Changed(tile, here, later, false);
        }
    }

    void ViewRenderer::Changed(Tile& tile, PixelRect const& here, bool later, bool same)
    {
        bool const clean = tile.dirty.w <= 0;
        tile.later = later && (tile.later || clean);
        tile.same = same && (tile.same || clean);
        tile.old = tile.old || !later;
        tile.dirty = Around(tile.dirty, here);
        tile.fresh = {};
        tile.stamp = ++m_stamp;
        m_repaint = true;
    }

    void ViewRenderer::SetGeometry(SourceRect region, double displayW, double displayH)
    {
        if (region.x != m_region.x || region.y != m_region.y || region.w != m_region.w || region.h != m_region.h) DropPlain(), m_other = true;
        m_region = region;
        m_displayW = displayW;
        m_displayH = displayH;
    }

    void ViewRenderer::Repaint(ViewLayer layer, PixelRect const& part, bool same)
    {
        if (part.w <= 0 || part.h <= 0) return;
        ImagePyramid const* const picture = (layer == ViewLayer::Before ? m_source : layer == ViewLayer::StandIn ? m_afterSource : m_after).get();
        if (!picture || picture->levels.empty()) return;
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != uint64_t(layer)) continue;
            size_t const level = size_t((key >> 48) & 0x3FFF);
            if (level >= picture->levels.size()) continue;
            HostImage const& lv = picture->levels[level];
            PixelRect const here = Both(InLevel(part, picture->levels[0], lv), TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF)));
            if (here.w <= 0) continue;
            Changed(tile, here, same, same);
        }
    }

    bool ViewRenderer::AfterHides(SourceRect const& part) const
    {
        if (!m_after || m_after->levels.empty()) return false;
        HostImage const& least = m_after->levels.back(); // (where a tile is missing, it is missing here too)
        auto const touches = [&](PixelRect const& r, HostImage const& lv) {
            double const x = 1.0 / least.w, y = 1.0 / least.h;
            return r.w > 0 && double(r.x) / lv.w < part.x + part.w + x && double(r.x + r.w) / lv.w > part.x - x && double(r.y) / lv.h < part.y + part.h + y && double(r.y + r.h) / lv.h > part.y - y;
        };
        // (In a move a tile that is not there yet is left out as a whole: MakeNow.)
        if (m_beingLaid.w > 0 && (m_moving || touches(m_beingLaid, m_after->levels[0]))) return false;
        for (auto const& [key, tile] : m_tiles) // new pixels are in memory, and the tile does not have them: it can be transparent there
            if (key >> 62 == kAfterLayer && tile.later && !tile.same && tile.lastFrame + 1 >= m_frame && size_t(LevelOf(key)) < m_after->levels.size() &&
                touches(tile.dirty, m_after->levels[size_t(LevelOf(key))]))
                return false;
        auto const cut = [](double v, uint32_t size) { return int32_t(std::clamp(v, 0.0, double(size))); };
        int32_t const x0 = cut(std::floor(part.x * least.w) - 1, least.w), x1 = cut(std::ceil((part.x + part.w) * least.w) + 1, least.w);
        int32_t const y0 = cut(std::floor(part.y * least.h) - 1, least.h), y1 = cut(std::ceil((part.y + part.h) * least.h) + 1, least.h);
        for (int32_t y = y0; y < y1; ++y)
        {
            uint8_t const* const row = least.Row(uint32_t(y));
            for (int32_t x = x0; x < x1; ++x)
                if (row[size_t(x) * 4 + 3] != 255) return false;
        }
        return true;
    }

    bool ViewRenderer::Hidden(uint64_t layer, ImagePyramid const& src, SourceRect const& region, HostImage const& lv, PixelRect const& at) const
    {
        if (layer != kAfterSourceLayer) return false;
        double const fx = double(src.Width()) / lv.w / region.w, fy = double(src.Height()) / lv.h / region.h;
        return AfterHides({at.x * fx - region.x / region.w, at.y * fy - region.y / region.h, at.w * fx, at.h * fy});
    }

    bool ViewRenderer::Covered(uint64_t layer, ImagePyramid const& src, SourceRect const& region, HostImage const& lv, PixelRect const& at, D2D1_MATRIX_3X2_F const& toTarget) const
    {
        if (layer != kSourceLayer) return Hidden(layer, src, region, lv, at);
        if (!m_coveredPart) return false;
        D2D1_POINT_2F const a = Apply(toTarget, float(at.x), float(at.y)), b = Apply(toTarget, float(at.x + at.w), float(at.y + at.h));
        return a.x >= m_coveredPart->left && a.y >= m_coveredPart->top && b.x <= m_coveredPart->right && b.y <= m_coveredPart->bottom;
    }

    void ViewRenderer::FindPieces(ImagePyramid const& src, SourceRect const& region, uint64_t layer, int level, uint32_t tx0, uint32_t ty0, uint32_t tx1, uint32_t ty1,
                                  PixelRect const& seen, D2D1_MATRIX_3X2_F const& toTarget)
    {
        HostImage const& lv = src.levels[size_t(level)];
        bool const moving = m_moving && m_paint;
        for (uint32_t ty = ty0; ty <= ty1; ++ty)
            for (uint32_t tx = tx0; tx <= tx1; ++tx)
            {
                uint64_t const key = KeyOf(layer, level, tx, ty);
                PixelRect const all = TileRect({lv.w, lv.h}, tx, ty);
                auto it = m_tiles.find(key);
                if (it != m_tiles.end())
                {
                    bool const stayed = it->second.lastFrame + 1 >= m_frame;
                    it->second.lastFrame = m_frame;
                    if (it->second.adjusted) // (DrawAdjusted has been there)
                    {
                        if (!stayed) it->second.mixed = 0, m_more = true;
                        continue;
                    }
                    if (it->second.dirty.w <= 0) continue;
                    if (!stayed && !m_moving) // one that comes into view has an earlier picture yet
                    {
                        m_cacheBytes -= it->second.bytes;
                        m_tiles.erase(it);
                        it = m_tiles.end();
                    }
                }
                Piece p;
                p.src = &src, p.region = region, p.key = key, p.tile = p.at = all;
                p.missing = it == m_tiles.end() || !it->second.bitmap || it->second.gone;
                if (it != m_tiles.end()) p.at = it->second.dirty, p.later = it->second.later, p.same = it->second.same;
                if (moving)
                {
                    PixelRect const part = Both(p.at, seen);
                    if (part.w <= 0) continue;
                    if (Within(all, p.at)) p.at = part; // (else all of what has changed: Tile::valid)
                    if (it != m_tiles.end() && Within(p.at, it->second.fresh)) continue;
                    p.hidden = Hidden(layer, src, region, lv, p.at);
                    if (p.hidden && it != m_tiles.end()) continue;
                }
                else p.covered = Covered(layer, src, region, lv, p.at, toTarget);
                m_pieces.push_back(std::move(p));
            }
    }

    bool ViewRenderer::Spent()
    {
        // (HIWORD: what waits in the queue now. A click must not wait for the rest of the portion.)
        // (Before the first move of a drag the pointer always has something waiting, and that very move is what it wants to see.)
        if (m_portionFrom) return Now() - m_portionFrom >= m_portion * (m_hurry ? 5 : 1) || (!m_hurry && HIWORD(GetQueueStatus(QS_INPUT)) != 0);
        m_portionFrom = Now(); // each frame does at least one thing
        return false;
    }

    ViewRenderer::Wait ViewRenderer::CanWait()
    {
        if ((m_shot && !m_asItIs && !m_waits) || !m_paint || !m_paintNow) return Wait::No;
        if (!m_framePaint)
        {
            double const t0 = Now();
            m_framePaint = m_paintNow();
            m_stats.snapMs = Now() - t0;
        }
        return m_framePaint->nothing ? Wait::Nothing : m_framePaint->paint ? Wait::Yes : Wait::NotNow;
    }

    // What FindPieces has found goes to the graphics card, once it is painted.
    void ViewRenderer::MakePieces()
    {
        std::vector<Piece> pieces = std::exchange(m_pieces, {});
        m_looked = true;
        if (pieces.empty() && m_late.empty()) return;
        if (m_moving) // the slider's own: here and now. But new pixels of the picture are none of it.
        {
            auto const own = std::stable_partition(pieces.begin(), pieces.end(), [](Piece const& p) { return !p.later || p.missing || p.hidden; });
            std::vector<Piece> others(std::make_move_iterator(own), std::make_move_iterator(pieces.end()));
            pieces.erase(own, pieces.end());
            if (others.empty() && m_late.empty()) return MakeNow(pieces);
            if (CanWait() == Wait::Yes)
            {
                MakeNow(pieces);
                std::erase_if(others, [&](Piece const& p) { return Ordered(p); });
                for (Piece& p : others) p.at = m_tiles.at(p.key).dirty; // (not only what is in view)
                PaintLate(others);
                if (m_waits) m_latePainters.Wait();
                return TakeLate();
            }
            pieces.insert(pieces.end(), std::make_move_iterator(others.begin()), std::make_move_iterator(others.end()));
            MakeNow(pieces);
            return TakeLate(); // (what no tile waits for any more would ask for frames without end)
        }
        Wait const wait = CanWait();
        if (wait == Wait::No) return MakeNow(pieces);
        if (!m_stateFrom) // what was painted from pixels that were changing just then is not left until a thread comes to it
        {
            auto const half = std::stable_partition(pieces.begin(), pieces.end(), [&](Piece const& p) {
                auto const tile = m_tiles.find(p.key);
                return tile == m_tiles.end() || !tile->second.halfLaid || BeingLaid(p.key, p.at);
            });
            std::vector<Piece> now(std::make_move_iterator(half), std::make_move_iterator(pieces.end()));
            pieces.erase(half, pieces.end());
            MakeNow(now);
        }
        std::erase_if(pieces, [&](Piece const& p) {
            return ((p.same || p.covered) && m_rest) || Ordered(p);
        });
        // (First what is seen.)
        std::stable_partition(pieces.begin(), pieces.end(), [](Piece const& p) { return !p.covered; });
        if (wait != Wait::Yes)
        {
            // Nothing is laid over: they only go to the graphics card, for as long as the portion lasts. Or a stroke is on its way, and what it is painted from may change
            // at any moment: what it has changed is painted here, what has nothing to show in portions, and the rest waits for its end.
            std::vector<Piece> now, together;
            for (Piece& p : pieces)
            {
                if (!p.later && !p.missing && !p.covered) (wait == Wait::Nothing ? together : now).push_back(std::move(p));
                else if (wait == Wait::NotNow && (!p.missing || p.covered)) m_soon = true;
                else if (Spent()) m_more = true;
                else
                {
                    std::vector<Piece> one;
                    one.push_back(std::move(p));
                    MakeNow(one);
                }
            }
            MakeNow(now);
            pieces = std::move(together);
        }
        PaintLate(pieces);
        if (m_waits) m_latePainters.Wait();
        TakeLate();
        ByCard();
        if (m_stateFrom && !m_drew && Now() - m_stateFrom >= m_patience) GiveUpState();
        if (m_stateFrom && std::none_of(m_late.begin(), m_late.end(), [](Late const& l) { return l.together; })) m_stats.stateMs = Now() - std::exchange(m_stateFrom, 0);
    }

    bool ViewRenderer::Ordered(Piece const& p) const
    {
        auto const it = m_tiles.find(p.key);
        return it != m_tiles.end() && std::any_of(m_late.begin(), m_late.end(), [&](Late const& l) { return l.key == p.key && l.stamp == it->second.stamp; });
    }

    ViewRenderer::Late ViewRenderer::Order(Piece const& p, bool state)
    {
        auto it = m_tiles.find(p.key);
        if (it == m_tiles.end())
        {
            Tile tile;
            tile.bordered = D2D1::RectF(float(p.tile.x), float(p.tile.y), float(p.tile.x + p.tile.w), float(p.tile.y + p.tile.h));
            tile.dirty = p.tile;
            tile.lastFrame = m_frame;
            it = m_tiles.emplace(p.key, std::move(tile)).first;
        }
        if (!it->second.stamp) it->second.stamp = ++m_stamp;
        Late l;
        l.part = std::make_shared<LatePart>();
        LatePart& part = *l.part;
        uint64_t const layer = p.key >> 62;
        part.src = layer == kAfterLayer ? m_after : layer == kAfterSourceLayer ? m_afterSource : m_source;
        part.layer = ViewLayer(layer), part.region = p.region, part.level = LevelOf(p.key), part.at = p.at, part.paint = m_framePaint->paint;
        l.key = p.key, l.stamp = it->second.stamp, l.tile = p.tile;
        l.together = !p.later && !p.covered && (state || !p.missing), l.same = p.same || p.covered;
        return l;
    }

    void ViewRenderer::PaintLate(std::vector<Piece>& pieces)
    {
        if (pieces.empty()) return;
        std::vector<Late> late;
        std::vector<std::function<void()>> tasks;
        // (While something waits to change as one, what has no pixels yet comes with it: below it the state before is still seen.)
        bool const state = m_stateFrom || std::any_of(pieces.begin(), pieces.end(), [](Piece const& p) { return !p.missing && !p.later && !p.covered; });
        for (Piece const& p : pieces)
        {
            late.push_back(Order(p, state));
            tasks.push_back([part = late.back().part, waker = m_waker] {
                part->Make();
                if (waker->wanted.exchange(false) && waker->wake) waker->wake();
            });
        }
        if (m_noThreads || !m_latePainters.Add(std::move(tasks))) return MakeNow(pieces, true); // no thread is to be had, and nobody else would ever do it
        if (!m_stateFrom && std::any_of(late.begin(), late.end(), [](Late const& l) { return l.together; })) m_stateFrom = Now();
        m_late.insert(m_late.end(), std::make_move_iterator(late.begin()), std::make_move_iterator(late.end()));
    }

    ViewRenderer::Tile* ViewRenderer::Awaits(Late const& l)
    {
        auto const it = m_tiles.find(l.key);
        return it != m_tiles.end() && it->second.stamp == l.stamp && it->second.dirty.w > 0 ? &it->second : nullptr;
    }

    bool ViewRenderer::BeingLaid(uint64_t key, PixelRect const& at) const
    {
        if (m_beingLaid.w <= 0 || key >> 62 != kAfterLayer || !m_after || size_t(LevelOf(key)) >= m_after->levels.size()) return false;
        return Both(InLevel(m_beingLaid, m_after->levels[0], m_after->levels[size_t(LevelOf(key))]), at).w > 0;
    }

    // It takes long, beside an upscale for instance, or new pixels keep coming in: the state before goes, and the new one comes as it is finished.
    void ViewRenderer::GiveUpState()
    {
        for (auto& [key, tile] : m_tiles) tile.gone = tile.gone || (tile.dirty.w > 0 && !tile.later);
        for (Late& l : m_late) l.together = false;
        m_stats.stateMs = Now() - std::exchange(m_stateFrom, 0);
    }

    void ViewRenderer::Hand(std::vector<std::shared_ptr<LatePart>> gone)
    {
        if (!gone.empty()) m_latePainters.Add({[gone = std::move(gone)] {}});
    }

    void ViewRenderer::DropShown() // (it may be the last to have a large picture: a thread frees that)
    {
        if (auto gone = std::exchange(m_shownPaint, std::nullopt)) m_latePainters.Add({[gone = std::move(gone)] {}});
    }

    void ViewRenderer::DropLate(bool same)
    {
        std::vector<std::shared_ptr<LatePart>> gone;
        std::erase_if(m_late, [&](Late const& l) { // (and with it its bitmap, here)
            if ((!same || !l.same) && Awaits(l)) return false;
            gone.push_back(l.part);
            return true;
        });
        Hand(std::move(gone));
    }

    // Those that are finished, for as long as the portion lasts. What changes together does so once all of it is on the graphics card.
    void ViewRenderer::TakeLate()
    {
        DropLate(false);
        double const t0 = Now();
        std::vector<std::shared_ptr<LatePart>> gone;
        auto const drop = [&](Late const& l) {
            gone.push_back(l.part);
            return true;
        };
        bool all = true, failed = false, state = false;
        for (Late& l : m_late)
        {
            bool const held = BeingLaid(l.key, l.tile);
            LatePart const& part = *l.part;
            if (l.Done() && !l.Failed() && !held && !l.bitmap && (l.together || !Awaits(l)->bitmap) && !Spent())
            {
                auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
                l.failed = FAILED(m_ctx->CreateBitmap(D2D1::SizeU(UINT32(part.at.w), UINT32(part.at.h)), part.px.get(), UINT32(part.at.w) * 4, &props, l.bitmap.put()));
                ++m_stats.uploads;
            }
            all = all && (!l.together || (!held && (l.bitmap || (l.Done() && l.Failed()))));
            state = state || l.together;
        }
        if (all && state && m_drew && !m_waits) all = false, m_more = true; // one picture of this frame shows the state before already
        std::erase_if(m_late, [&](Late& l) {
            if (!l.Done() || (l.together && !all) || BeingLaid(l.key, l.tile)) return false;
            LatePart const& part = *l.part;
            Tile& tile = *Awaits(l);
            bool const straight = !l.bitmap && !l.Failed(); // from memory into the tile
            if (straight && (!tile.bitmap || Spent())) return false;
            D2D1_POINT_2U const to{UINT32(part.at.x - l.tile.x), UINT32(part.at.y - l.tile.y)};
            if (straight)
            {
                D2D1_RECT_U const into = D2D1::RectU(to.x, to.y, to.x + UINT32(part.at.w), to.y + UINT32(part.at.h));
                l.failed = FAILED(tile.bitmap->CopyFromMemory(&into, part.px.get(), UINT32(part.at.w) * 4));
                ++m_stats.uploads;
            }
            else if (!l.Failed() && !tile.bitmap) // (then it is all of the tile)
            {
                size_t const bytes = size_t(part.at.w) * size_t(part.at.h) * 4;
                tile.bitmap = l.bitmap, tile.bytes += bytes, m_cacheBytes += bytes;
            }
            else if (!l.Failed()) l.failed = FAILED(tile.bitmap->CopyFromBitmap(&to, l.bitmap.get(), nullptr));
            if (l.Failed()) // it stays as it is, and is asked for again
            {
                failed = true;
                return drop(l);
            }
            Done(tile, part.at);
            size_t const pixels = size_t(part.at.w) * size_t(part.at.h);
            if (part.painted) m_stats.painted += pixels, m_stats.beside += pixels;
            return drop(l);
        });
        m_more = m_more || Arrived();
        m_soon = m_soon || failed;
        Hand(std::move(gone));
        m_stats.uploadMs += Now() - t0;
    }

    // What changes together is painted by the card at once, where it can do all of it: the exact picture follows as after a move.
    void ViewRenderer::ByCard()
    {
        if (!m_onCard || m_waits || m_drew) return;
        std::vector<Piece> pieces;
        for (Late const& l : m_late)
        {
            if (!l.together) continue;
            if (BeingLaid(l.key, l.tile)) return;
            Tile const& tile = *Awaits(l);
            Piece p;
            p.src = l.part->src.get(), p.region = l.part->region, p.key = l.key, p.tile = l.tile, p.at = l.part->at;
            if (!Asked(p) || p.Strokes() || (p.move.was && !tile.plain)) return;
            pieces.push_back(std::move(p));
        }
        if (pieces.empty()) return;
        std::vector<Piece*> all;
        for (Piece& p : pieces)
        {
            Tile& tile = m_tiles.at(p.key);
            if (tile.own && tile.shown) continue;
            if (Spent())
            {
                m_more = true; // the others with the next frame
                return;
            }
            if (!Ready(p, tile, false)) return;
        }
        for (Piece& p : pieces)
        {
            all.push_back(&p);
        }
        double const t0 = Now();
        if (!DrawOnCard(all)) return; // (some may have changed: the exact ones are on their way)
        for (Piece const& p : pieces)
        {
            Tile& tile = m_tiles.at(p.key);
            Shown(tile, p.at);
            tile.byCard = false, tile.later = tile.same = true;
        }
        for (Late& l : m_late)
            if (l.together) l.together = false, l.same = true;
        m_stats.paintMs += Now() - t0;
    }

    // What the next TakeLate would take away. (What is held up by a part that is being laid is asked for when that has ended.)
    bool ViewRenderer::Arrived() const
    {
        return std::any_of(m_late.begin(), m_late.end(),
                           [&](Late const& l) { return l.Done() && (!l.together || (!l.bitmap && !l.Failed())) && !BeingLaid(l.key, l.tile); });
    }

    ViewRenderer::Next ViewRenderer::Asks()
    {
        if (m_more) return Next::Frame;
        if (!m_late.empty() && m_looked)
        {
            m_waker->wanted = true; // (first: one that is finished from here on calls)
            return Arrived() && m_waker->wanted.exchange(false) ? Next::Frame : Next::Arrival;
        }
        return m_soon ? Next::Soon : Next::Nothing;
    }

    void ViewRenderer::MakeNow(std::vector<Piece>& pieces, bool exactly)
    {
        if (m_shot && !m_asItIs && !m_waits) exactly = true;
        if (m_beingLaid.w > 0 && !exactly) // its pixels are changing right now: what a tile has stays until then, but where the card paints from a copy
        {
            auto const waits = [&](Piece& p) {
                if (!BeingLaid(p.key, p.at)) return false;
                auto const tile = m_tiles.find(p.key);
                bool const copy = m_onCard && m_moving && tile != m_tiles.end() && tile->second.own && Asked(p) && !p.Strokes();
                return !copy && (m_moving || !p.missing);
            };
            std::vector<Piece> rest;
            for (Piece& p : pieces)
                if (!waits(p)) rest.push_back(std::move(p));
            pieces = std::move(rest);
        }
        if (pieces.empty()) return;
        m_roughly = !exactly && m_paintWaits && m_paintWaits();
        auto const pictureOf = [&](Piece const& p) -> HostImage const& { return p.src->levels[size_t(LevelOf(p.key))]; };
        MovePieces(pieces);

        // Painted all together, before the first of them goes to the graphics card.
        if (m_paint)
        {
            double const t0 = Now();
            struct Rows
            {
                Piece* of;
                PixelRect at;
                bool painted = false;
            };
            std::vector<Rows> rows;
            size_t pixels = 0;
            for (Piece& p : pieces)
            {
                if (p.hidden || p.done) continue;
                pixels += p.Count();
                if (!m_moving) m_stats.here += p.Count();
                p.px = NewPages(p.Count() * 4); // (filled by the threads: new memory takes its time)
                if (!p.px) continue; // then without what is to be laid over it
                for (int32_t y = 0; y < p.at.h; y += kRows) rows.push_back({&p, {p.at.x, p.at.y + y, p.at.w, std::min(kRows, p.at.h - y)}});
            }
            auto const to = [&](Rows const& r) { return r.of->px.get() + size_t(r.at.y - r.of->at.y) * size_t(r.at.w) * 4; };
            auto const paint = [&](size_t i) {
                Rows& r = rows[i];
                Piece const& p = *r.of;
                r.painted = m_paint(ViewLayer(p.key >> 62), *p.src, p.region, LevelOf(p.key), r.at, to(r), size_t(r.at.w) * 4);
            };
            if (pixels < kAlone)
                for (size_t i = 0; i < rows.size(); ++i) paint(i);
            else m_painters.Run(rows.size(), paint);
            for (Rows const& r : rows) r.of->painted = r.of->painted || r.painted;
            for (Rows const& r : rows)
                if (r.of->painted && !r.painted)
                    for (int32_t y = 0; y < r.at.h; ++y)
                        std::memcpy(to(r) + size_t(y) * size_t(r.at.w) * 4, pictureOf(*r.of).Row(uint32_t(r.at.y + y)) + size_t(r.at.x) * 4, size_t(r.at.w) * 4);
            for (Piece const& p : pieces) // (where a picture only shows its own pixels, as with "Show original", the processor has nothing beside the card)
                if (p.painted) m_stats.painted += p.Count();
            m_stats.paintMs += Now() - t0;
        }

        double const t0 = Now();
        for (Piece const& p : pieces)
        {
            if (p.done) continue;
            bool const half = !m_moving && BeingLaid(p.key, p.at);
            HostImage const& lv = pictureOf(p);
            uint8_t const* const px = p.painted ? p.px.get() : lv.Row(uint32_t(p.at.y)) + size_t(p.at.x) * 4;
            UINT32 const stride = p.painted ? UINT32(p.at.w) * 4 : UINT32(lv.stride);
            ++m_stats.uploads;
            D2D1_RECT_U const to = D2D1::RectU(UINT32(p.at.x - p.tile.x), UINT32(p.at.y - p.tile.y), UINT32(p.at.x - p.tile.x + p.at.w), UINT32(p.at.y - p.tile.y + p.at.h));
            auto const it = m_tiles.find(p.key);
            if (p.rest)
            {
                if (it != m_tiles.end() && it->second.bitmap) it->second.bitmap->CopyFromMemory(&to, px, stride);
                continue;
            }
            if (it != m_tiles.end() && it->second.bitmap)
            {
                Tile& tile = it->second;
                m_roughly && p.painted ? Shown(tile, p.at) : Done(tile, p.at);
                tile.halfLaid = half;
                if (tile.dirty.w > 0) tile.fresh = p.at;
                if (!m_moving && tile.dirty.w > 0) tile.later = tile.same = true;
                if (SUCCEEDED(tile.bitmap->CopyFromMemory(&to, px, stride))) continue;
                m_cacheBytes -= it->second.bytes; // made anew by the next frame
                m_tiles.erase(it);
                continue;
            }
            Tile tile;
            auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
            bool const whole = Within(p.tile, p.at);
            if (FAILED(m_ctx->CreateBitmap(D2D1::SizeU(UINT32(p.tile.w), UINT32(p.tile.h)), whole ? px : nullptr, whole ? stride : 0, &props, tile.bitmap.put()))) continue;
            if (!whole && FAILED(tile.bitmap->CopyFromMemory(&to, px, stride))) continue;
            if (!whole || p.hidden || (m_roughly && p.painted)) tile.dirty = p.tile;
            if (tile.dirty.w > 0 && !p.hidden) tile.fresh = p.at;
            if (!whole) tile.valid = p.at;
            tile.halfLaid = half;
            if (!m_moving && tile.dirty.w > 0) tile.later = tile.same = true;
            if (it != m_tiles.end()) tile.stamp = it->second.stamp; // (who paints all of it goes on)
            tile.bordered = D2D1::RectF(float(p.tile.x), float(p.tile.y), float(p.tile.x + p.tile.w), float(p.tile.y + p.tile.h));
            tile.lastFrame = m_frame;
            tile.bytes = size_t(p.tile.w) * size_t(p.tile.h) * 4;
            m_cacheBytes += tile.bytes;
            m_tiles.insert_or_assign(p.key, std::move(tile));
        }
        m_stats.uploadMs += Now() - t0;
    }

    // Beside tiles that wait to change as one: what has nothing to show yet comes in the state that they still show, and changes with them.
    void ViewRenderer::MakeAsBefore(std::vector<Piece>& pieces)
    {
        std::swap(m_paint, m_shownPaint->paint);
        std::function<bool()> const waits = std::exchange(m_paintWaits, nullptr);
        MakeNow(pieces);
        m_paintWaits = waits;
        std::swap(m_paint, m_shownPaint->paint);
        for (Piece const& p : pieces)
            if (auto const it = m_tiles.find(p.key); it != m_tiles.end())
            {
                Tile& tile = it->second;
                tile.dirty = p.tile, tile.fresh = {};
                tile.later = tile.same = false, tile.old = true;
            }
    }

    void ViewRenderer::Shown(Tile& tile, PixelRect const& at)
    {
        tile.gone = tile.old = false;
        tile.valid = Within(tile.dirty, at) ? PixelRect{} : at;
    }

    void ViewRenderer::Done(Tile& tile, PixelRect const& at)
    {
        Shown(tile, at);
        tile.halfLaid = false;
        if (Within(tile.dirty, at)) tile.dirty = tile.fresh = {};
        else tile.fresh = at;
    }

    // The slider was let go: the picture that stays is the processor's.
    void ViewRenderer::LeaveCard()
    {
        m_repaint = true;
        if (m_passFailed || m_cacheBytes > m_budget) FreeCard();
        for (auto& [key, tile] : m_tiles)
        {
            if (tile.adjusted) continue;
            // (What is in view looks as it will. What was not has pixels of the slider as it was before.)
            tile.gone = tile.gone || (tile.old && tile.dirty.w > 0);
            tile.later = tile.byCard || tile.dirty.w > 0;
            tile.same = tile.dirty.w <= 0 || tile.fresh.w > 0; // (the pixels in view are there)
            if (!std::exchange(tile.byCard, false)) continue;
            D2D1_RECT_F const& all = tile.bordered;
            tile.dirty = {int32_t(all.left), int32_t(all.top), int32_t(all.right - all.left), int32_t(all.bottom - all.top)};
            tile.fresh = {};
            tile.stamp = ++m_stamp;
        }
    }

    void ViewRenderer::Free(Tile& tile, bool plain, bool own)
    {
        size_t const pixels = size_t(tile.bordered.right - tile.bordered.left) * size_t(tile.bordered.bottom - tile.bordered.top);
        size_t const bytes = (plain && tile.plain ? pixels * SliderPass::kPlainBytes : 0) + (own && tile.own ? pixels * 4 : 0);
        if (plain) tile.plain = {}, tile.ahead.reset();
        if (own) tile.own = {};
        tile.bytes -= bytes;
        m_cacheBytes -= bytes;
    }

    void ViewRenderer::DropPlain()
    {
        for (auto& [key, tile] : m_tiles) Free(tile, true, false);
    }

    // What the card has kept for the next move: no use where it cannot do it, and in a large window too much to keep, for the next to need the card's memory is
    // the upscale. (Else it stays: the next press would wait for it.) The tiles stay as they are shown.
    void ViewRenderer::FreeCard()
    {
        for (auto& [key, tile] : m_tiles)
        {
            Free(tile, true, true);
            if (!tile.adjusted) FreeAdjust(tile, true);
        }
        if (m_pass) m_pass->Forget();
    }

    // ---- the sliders of the options pane -------------------------------------------------------------------------

    ViewRenderer::Piece ViewRenderer::PieceOf(uint64_t key) const
    {
        ViewLayer const layer = ViewLayer(key >> 62);
        bool const after = layer == ViewLayer::After, below = layer == ViewLayer::StandIn;
        ImagePyramid const* const src = (after ? m_after : below ? m_afterSource : m_source).get();
        Piece p;
        if (!src || size_t(LevelOf(key)) >= src->levels.size()) return p;
        HostImage const& lv = src->levels[size_t(LevelOf(key))];
        p.src = src;
        p.region = after ? SourceRect{0, 0, double(src->levels[0].w), double(src->levels[0].h)} : below ? m_afterSourceRegion : m_region;
        p.key = key;
        p.tile = p.at = TileRect({lv.w, lv.h}, uint32_t(key & 0xFFFFFF), uint32_t((key >> 24) & 0xFFFFFF));
        return p;
    }

    void ViewRenderer::FreeAdjust(Tile& tile, bool knots)
    {
        size_t const each = size_t(tile.bordered.right - tile.bordered.left) * size_t(tile.bordered.bottom - tile.bordered.top) * 4;
        size_t bytes = tile.under ? each : 0;
        tile.under = {};
        if (knots)
        {
            for (SliderPass::Picture& k : tile.knots) bytes += k ? each : 0, k = {};
            tile.knotsId = 0;
        }
        tile.bytes -= bytes;
        m_cacheBytes -= bytes;
    }

    std::vector<ViewRenderer::AdjustPlace> ViewRenderer::AdjustLacks(uint64_t id) const
    {
        std::vector<AdjustPlace> lacks;
        for (auto const& [key, tile] : m_tiles)
            if (key >> 62 == kAfterLayer && tile.lastFrame == m_frame && LevelOf(key) == m_complete[kAfterLayer] && tile.knotsId != id)
                if (Piece const p = PieceOf(key); p.src) lacks.push_back({key, LevelOf(key), p.tile});
        return lacks;
    }

    bool ViewRenderer::AdjustGet(uint64_t id, AdjustPlace const& of, std::vector<std::vector<uint32_t>> const& knots, std::optional<KnotWeights> const& shown)
    {
        auto const it = m_tiles.find(of.key);
        Piece const p = PieceOf(of.key);
        size_t const pixels = size_t(of.at.w) * size_t(of.at.h);
        if (it == m_tiles.end() || !p.src || p.tile.w != of.at.w || p.tile.h != of.at.h || p.tile.x != of.at.x || p.tile.y != of.at.y) return true; // it has gone meanwhile
        if (!CanAdjust() || knots.empty() || knots.size() > 3) return false;
        for (auto const& k : knots)
            if (k.size() != pixels) return false;
        if (shown) // else the first move would be a jump: colors that are not there yet, tiles of another job
        {
            HostImage const& lv = p.src->levels[size_t(of.level)];
            size_t looked = 0, others = 0;
            for (int32_t y = 0; y < of.at.h; y += 5)
                for (int32_t x = y % 7; x < of.at.w; x += 7)
                {
                    uint8_t const* const px = lv.Row(uint32_t(of.at.y + y)) + size_t(of.at.x + x) * 4;
                    size_t const i = size_t(y) * size_t(of.at.w) + size_t(x);
                    bool other = (px[3] == 0) != (knots[0][i] >> 30 == 0);
                    for (int c = 0; c < 3 && !other && px[3] == 255; ++c)
                    {
                        float v = 0;
                        for (size_t k = 0; k < knots.size(); ++k) v += (*shown)[k] * UnpackKnot(knots[k][i], c);
                        other = std::abs(std::clamp(v, 0.0f, 1.0f) * 255 - px[2 - c]) > 8;
                    }
                    ++looked, others += other;
                }
            if (others * 50 > looked) return false;
        }
        Tile& tile = it->second;
        FreeAdjust(tile, true);
        size_t const bytes = pixels * 4 * knots.size();
        // (Three more of the size will come: what is shown, what lies under strokes, and the photo for the sliders of Touch-up.)
        auto const room = [&] { return m_cacheBytes + bytes + pixels * 4 * 3 <= m_budget && RoomOnCard(bytes); };
        if (!room())
            for (auto& [other, t] : m_tiles) Free(t, true, true); // made ahead for a slider that nobody moves now
        if (!room()) return false;
        for (size_t k = 0; k < knots.size(); ++k)
        {
            tile.knots[k] = m_pass->Knot(uint32_t(of.at.w), uint32_t(of.at.h), knots[k].data());
            if (!tile.knots[k])
            {
                for (SliderPass::Picture& made : tile.knots) made = {};
                return false;
            }
        }
        tile.knotsId = id;
        tile.mixed = 0;
        tile.bytes += bytes, m_cacheBytes += bytes;
        return true;
    }

    // Of the card's memory that Windows gives this program: an eighth, and room for this, stay free.
    bool ViewRenderer::RoomOnCard(size_t bytes) const
    {
        winrt::com_ptr<IDXGIDevice> device = m_d3d.try_as<IDXGIDevice>();
        winrt::com_ptr<IDXGIAdapter> adapter;
        if (!device || FAILED(device->GetAdapter(adapter.put()))) return true;
        auto const known = adapter.try_as<IDXGIAdapter3>();
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        if (!known || FAILED(known->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)) || !info.Budget) return true;
        return info.CurrentUsage + bytes + info.Budget / 8 < info.Budget;
    }

    bool ViewRenderer::Adjust(uint64_t id, KnotWeights const& now, KnotWeights const& shown)
    {
        if (!CanAdjust()) return false;
        if (!m_adjust.on || m_adjust.id != id)
        {
            size_t seen = 0;
            for (auto const& [key, tile] : m_tiles)
            {
                if (key >> 62 != kAfterLayer || tile.lastFrame != m_frame || LevelOf(key) != m_complete[kAfterLayer]) continue;
                bool const fine = tile.dirty.w <= 0 || (tile.later && tile.same);
                if (tile.knotsId != id || !tile.bitmap || tile.gone || !fine) return false;
                ++seen;
            }
            if (!seen) return false;
            AdjustEnds();
            m_adjust = {true, id, now, shown, true};
        }
        m_adjust.now = now;
        for (auto& [key, tile] : m_tiles) tile.mixed = 0;
        return true;
    }

    void ViewRenderer::AdjustEnds()
    {
        m_adjust.on = false;
        for (auto& [key, tile] : m_tiles)
        {
            FreeAdjust(tile, false);
            if (!std::exchange(tile.adjusted, false)) continue;
            tile.later = tile.same = true;
            tile.stamp = ++m_stamp;
            m_repaint = true;
        }
    }

    void ViewRenderer::AdjustForget()
    {
        if (m_adjust.on) return;
        for (auto& [key, tile] : m_tiles) FreeAdjust(tile, true);
    }

    // Before a frame: the tiles that were in the last one.
    void ViewRenderer::DrawAdjusted()
    {
        if (!m_adjust.on) return;
        if (!m_onCard) return AdjustEnds();
        double const t0 = Now();
        bool drew = false;
        m_ctx->Flush();
        for (auto& [key, tile] : m_tiles)
        {
            if (key >> 62 != kAfterLayer || tile.lastFrame + 1 < m_frame || tile.knotsId != m_adjust.id || !tile.bitmap || (tile.adjusted && tile.mixed == tile.stamp)) continue;
            Piece p = PieceOf(key);
            if (!p.src) continue;
            if (m_way.ask) Asked(p);
            else p.move.bare = true;
            bool const moves = p.move.can && !p.Strokes(), onTop = !moves && !p.move.bare && !p.move.never;
            if (onTop && (tile.adjusted ? !tile.under || m_moving || !tile.later : !m_adjust.begins || m_moving || tile.gone || (tile.dirty.w > 0 && !(tile.later && tile.same))))
            {
                // Strokes, and a slider of Touch-up as well, or a stroke is new or gone, or the tile has come since (parts of it may be of the new value already): the
                // processor, from the "after" picture as it is.
                if (std::exchange(tile.adjusted, false)) FreeAdjust(tile, false);
                continue;
            }
            bool const fresh = !tile.shown;
            if (!Ready(p, tile, false, false))
            {
                m_passFailed = true;
                break;
            }
            if (fresh) m_ctx->Flush(); // (its pixels were copied)
            size_t const pixels = p.Count();
            if (onTop && !tile.under)
            {
                tile.under = m_pass->Copy(tile.shown);
                if (!tile.under)
                {
                    m_passFailed = true;
                    break;
                }
                tile.bytes += pixels * 4, m_cacheBytes += pixels * 4;
            }
            if (moves && p.move.was && !tile.plain) MakePlain({&p});
            if (!moves) p.parts.clear();
            SliderPass::Mix const mix{tile.knots, m_adjust.now, m_adjust.shown, onTop};
            SourceRect const on = moves ? m_way.on(*p.src, p.region, LevelOf(key), p.tile) : SourceRect{0, 0, 1, 1};
            auto const draw = [&](CardMove const& move, PixelRect const& at) {
                return at.w <= 0 || m_pass->Draw(move, on, uint32_t(p.tile.w), uint32_t(p.tile.h), tile.under, tile.plain && move.was ? &tile.plain : nullptr, tile.shown,
                                                 {at.x - p.tile.x, at.y - p.tile.y, at.w, at.h}, &mix);
            };
            drew = true;
            if (!(p.parts.empty() ? draw(p.move, p.tile) : std::all_of(p.parts.begin(), p.parts.end(), [&](CardPart const& c) { return draw(c.move, Both(c.at, p.tile)); })))
            {
                m_passFailed = true;
                break;
            }
            tile.adjusted = true, tile.byCard = false;
            tile.gone = tile.old = tile.halfLaid = false;
            tile.dirty = p.tile, tile.fresh = tile.valid = {}; // the exact pixels are still to come
            tile.later = tile.same = true;
            tile.mixed = tile.stamp = ++m_stamp;
            m_stats.painted += pixels, m_stats.onCard += pixels, m_stats.adjusted += pixels;
        }
        m_adjust.begins = false;
        if (drew) m_pass->Done();
        m_stats.paintMs += Now() - t0;
        if (m_passFailed) m_onCard = false, AdjustEnds();
    }

    // `whole`: all of its pixels will be drawn now; else those that are shown stay.
    bool ViewRenderer::Ready(Piece const& p, Tile& tile, bool whole, bool own)
    {
        uint32_t const w = uint32_t(p.tile.w), h = uint32_t(p.tile.h);
        size_t const bytes = size_t(w) * h * 4;
        auto const grown = [&] { tile.bytes += bytes, m_cacheBytes += bytes; };
        if (own && !tile.own)
        {
            HostImage const& lv = p.src->levels[size_t(LevelOf(p.key))];
            double const t0 = Now();
            tile.own = m_pass->Pixels(w, h, lv.Row(uint32_t(p.tile.y)) + size_t(p.tile.x) * 4, lv.stride);
            if (!tile.own) return false;
            ++m_stats.uploads;
            m_stats.uploadMs += Now() - t0;
            grown();
        }
        if (tile.shown) return true;
        SliderPass::Picture shown = m_pass->Target(w, h);
        if (!shown) return false;
        auto const surface = shown.texture.try_as<IDXGISurface>();
        auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET, kFormat);
        winrt::com_ptr<ID2D1Bitmap1> bitmap;
        if (!surface || FAILED(m_ctx->CreateBitmapFromDxgiSurface(surface.get(), &props, bitmap.put()))) return false;
        if (tile.bitmap && !whole && FAILED(bitmap->CopyFromBitmap(nullptr, tile.bitmap.get(), nullptr))) return false;
        if (!tile.bitmap) grown(), tile.gone = true; // (nothing is in it yet.) Else it takes the place of that
        tile.bitmap = std::move(bitmap);
        tile.shown = std::move(shown);
        return true;
    }

    // The photo below tiles that were made with sliders, for the threads to share. It is made once, and good for all moves.
    void ViewRenderer::MakePlain(std::vector<Piece*> const& pieces)
    {
        // Some tiles at a time, in the same memory: all of a large window would be some hundred MB.
        constexpr size_t kTogether = 8;
        constexpr size_t kMost = size_t(kTile + 2 * kBorder) * (kTile + 2 * kBorder) * 4;
        struct Rows
        {
            size_t of;
            int32_t y, h;
        };
        std::unique_ptr<uint16_t[]> pixels[kTogether];
        for (size_t from = 0; from < pieces.size(); from += kTogether)
        {
            size_t const count = std::min(kTogether, pieces.size() - from);
            std::atomic<bool> failed[kTogether]{};
            std::vector<Rows> rows;
            for (size_t i = 0; i < count; ++i)
            {
                if (!pixels[i]) pixels[i].reset(new (std::nothrow) uint16_t[kMost]);
                if (!pixels[i]) continue;
                for (int32_t y = 0; y < pieces[from + i]->tile.h; y += kRows) rows.push_back({i, y, std::min(kRows, pieces[from + i]->tile.h - y)});
            }
            m_painters.Run(rows.size(), [&](size_t i) {
                Rows const& r = rows[i];
                Piece const& p = *pieces[from + r.of];
                thread_local std::vector<float> rgb;
                size_t const row = size_t(p.tile.w), all = row * size_t(r.h);
                if (!m_way.plain(*p.src, p.region, LevelOf(p.key), {p.tile.x, p.tile.y + r.y, p.tile.w, r.h}, rgb) || rgb.size() < all * 3) failed[r.of] = true;
                else SliderPass::Halves(rgb.data(), all, pixels[r.of].get() + row * size_t(r.y) * 4);
            });
            for (size_t i = 0; i < count; ++i)
            {
                if (!pixels[i] || failed[i]) continue; // Paint does without it as well then
                Tile& tile = m_tiles.at(pieces[from + i]->key);
                PixelRect const& r = pieces[from + i]->tile;
                tile.plain = m_pass->Plain(uint32_t(r.w), uint32_t(r.h), pixels[i].get());
                if (!tile.plain) continue;
                tile.ahead.reset();
                size_t const bytes = size_t(r.w) * size_t(r.h) * SliderPass::kPlainBytes;
                tile.bytes += bytes, m_cacheBytes += bytes;
            }
        }
    }

    // Nobody waits for it, but a click may come at any time: on a full processor other threads may take long, and all of a tile is some 40 ms for this one.
    bool ViewRenderer::MakePlainAhead(Piece const& p, Tile& tile)
    {
        constexpr int32_t kSome = 32;
        size_t const row = size_t(p.tile.w);
        if (!tile.ahead)
        {
            auto ahead = std::make_shared<Tile::Ahead>();
            ahead->pixels.reset(new (std::nothrow) uint16_t[row * size_t(p.tile.h) * 4]);
            if (!ahead->pixels) return true;
            tile.ahead = std::move(ahead);
        }
        std::vector<float> rgb;
        for (bool first = true; tile.ahead->rows < p.tile.h; first = false)
        {
            if (!first && (Now() - m_portionFrom >= 2 * m_portion || HIWORD(GetQueueStatus(QS_INPUT)) != 0)) return false;
            int32_t const y = tile.ahead->rows, h = std::min(kSome, p.tile.h - y);
            size_t const all = row * size_t(h);
            if (!m_way.plain(*p.src, p.region, LevelOf(p.key), {p.tile.x, p.tile.y + y, p.tile.w, h}, rgb) || rgb.size() < all * 3)
            {
                tile.ahead.reset(); // Paint does without it as well then
                return true;
            }
            SliderPass::Halves(rgb.data(), all, tile.ahead->pixels.get() + row * size_t(y) * 4);
            tile.ahead->rows += h;
        }
        tile.plain = m_pass->Plain(uint32_t(p.tile.w), uint32_t(p.tile.h), tile.ahead->pixels.get());
        tile.ahead.reset();
        if (!tile.plain) return true;
        size_t const bytes = p.Count() * SliderPass::kPlainBytes;
        tile.bytes += bytes, m_cacheBytes += bytes;
        return true;
    }

    // Where nothing but the sliders is to change the card does it: every pixel anew from the tile's own, whatever is shown. What it cannot do stays for Paint.
    void ViewRenderer::MovePieces(std::vector<Piece>& pieces)
    {
        if (!m_onCard || !m_moving) return;
        double const t0 = Now();
        std::vector<Piece*> some, plain;
        for (Piece& p : pieces)
        {
            if (p.hidden || !Asked(p)) continue;
            auto it = m_tiles.find(p.key);
            bool const is = it != m_tiles.end();
            if (!is)
            {
                Tile tile;
                tile.bordered = D2D1::RectF(float(p.tile.x), float(p.tile.y), float(p.tile.x + p.tile.w), float(p.tile.y + p.tile.h));
                tile.dirty = p.tile;
                tile.lastFrame = m_frame;
                it = m_tiles.emplace(p.key, std::move(tile)).first;
            }
            if (!Ready(p, it->second, !is || Within(p.tile, p.at)))
            {
                m_passFailed = true; // no memory: all by the processor from now on
                if (!is) m_cacheBytes -= it->second.bytes, m_tiles.erase(it);
                break;
            }
            some.push_back(&p);
            if (p.move.was && !it->second.plain) plain.push_back(&p);
        }
        if (some.empty()) return;
        if (!plain.empty()) MakePlain(plain);
        DrawOnCard(some);
        std::vector<Piece> rest; // under strokes
        for (Piece const* const p : some)
            for (CardPart const& part : p->parts)
                if (PixelRect const at = Both(part.at, p->at); p->done && part.strokes && at.w > 0)
                {
                    Piece one;
                    one.src = p->src, one.region = p->region, one.key = p->key, one.tile = p->tile, one.at = at, one.rest = true;
                    rest.push_back(std::move(one));
                }
        pieces.insert(pieces.end(), std::make_move_iterator(rest.begin()), std::make_move_iterator(rest.end()));
        m_stats.paintMs += Now() - t0;
    }

    // Whether the card can paint it; then `move.was` says whether it needs the photo below, and `parts` which places are to be drawn with which positions, if not all alike.
    bool ViewRenderer::Asked(Piece& p) const
    {
        ViewLayer const layer = ViewLayer(p.key >> 62);
        p.move = m_way.ask(layer, *p.src, p.region, LevelOf(p.key), p.at);
        p.parts.clear();
        if (p.move.can || p.move.never || !m_way.parts) return p.move.can;
        p.parts = m_way.parts(layer, *p.src, p.region, LevelOf(p.key), p.at);
        bool any = false;
        for (CardPart const& part : p.parts)
        {
            if (part.strokes) continue;
            if (!any || part.move.was) p.move = part.move; // (`can` is the same in all)
            any = true;
        }
        return p.move.can;
    }

    bool ViewRenderer::DrawOnCard(std::vector<Piece*> const& some)
    {
        m_ctx->Flush();
        for (Piece* const p : some)
        {
            Tile& tile = m_tiles.at(p->key);
            SourceRect const on = m_way.on(*p->src, p->region, LevelOf(p->key), p->tile);
            auto const draw = [&](CardMove const& move, PixelRect const& at) {
                PixelRect const part{at.x - p->tile.x, at.y - p->tile.y, at.w, at.h};
                return at.w <= 0 || m_pass->Draw(move, on, uint32_t(p->tile.w), uint32_t(p->tile.h), tile.own, tile.plain && move.was ? &tile.plain : nullptr, tile.shown, part);
            };
            bool const drawn = p->parts.empty() ? draw(p->move, p->at)
                                                : std::all_of(p->parts.begin(), p->parts.end(), [&](CardPart const& c) { return c.strokes || draw(c.move, Both(c.at, p->at)); });
            if (!drawn)
            {
                m_passFailed = true;
                break;
            }
            p->done = tile.byCard = true;
            if (m_moving) Done(tile, p->at);
            size_t pixels = p->Count();
            for (CardPart const& c : p->parts)
                if (PixelRect const at = Both(c.at, p->at); c.strokes && at.w > 0) pixels -= size_t(at.w) * size_t(at.h);
            m_stats.painted += pixels, m_stats.onCard += pixels;
        }
        m_pass->Done();
        return !m_passFailed;
    }

    bool ViewRenderer::ShowsAll() const
    {
        return !m_other && std::none_of(m_tiles.begin(), m_tiles.end(), [&](auto const& t) { return t.second.lastFrame == m_frame && !t.second.bitmap; });
    }

    std::vector<ViewRenderer::Piece> ViewRenderer::Lacking() const
    {
        std::vector<Piece> pieces;
        for (auto const& [key, tile] : m_tiles)
        {
            if (tile.lastFrame != m_frame || !tile.bitmap || (tile.own && tile.plain)) continue;
            Piece p = PieceOf(key);
            if (!p.src || tile.adjusted) continue;
            if (Hidden(key >> 62, *p.src, p.region, p.src->levels[size_t(LevelOf(key))], p.at) || BeingLaid(key, p.at)) continue;
            Asked(p);
            if (!p.move.never && (!tile.own || !tile.shown || p.move.was)) pieces.push_back(std::move(p));
        }
        return pieces;
    }

    // Before the first move of a drag: the textures of the tiles in view, or that move would wait for all of them.
    bool ViewRenderer::PrepareTiles(bool ahead)
    {
        if (ahead && std::any_of(m_tiles.begin(), m_tiles.end(), [](auto const& t) { return t.second.knotsId != 0; })) return true; // their room is not to be taken
        for (Piece& p : Lacking())
        {
            Tile& tile = m_tiles.at(p.key);
            size_t const bytes = p.Count() * (4 + 4 + (p.move.was ? SliderPass::kPlainBytes : 0));
            if (ahead && (m_cacheBytes + bytes > m_budget || !RoomOnCard(bytes))) return true;
            if (Spent()) return false;
            if (!Ready(p, tile, false)) return true; // (the first move will find out)
            if (!p.move.was || tile.plain) continue;
            if (!ahead) MakePlain({&p});
            else if (!MakePlainAhead(p, tile)) return false;
        }
        return true;
    }

    void ViewRenderer::Trim()
    {
        if (m_cacheBytes <= m_budget) return;
        std::vector<std::pair<uint64_t, uint64_t>> byAge; // last frame, key
        for (auto const& [key, tile] : m_tiles)
            if (tile.lastFrame != m_frame) byAge.emplace_back(tile.lastFrame, key);
        std::sort(byAge.begin(), byAge.end());
        for (auto const& [frame, key] : byAge)
        {
            if (m_cacheBytes <= m_budget * 3 / 4) break;
            auto it = m_tiles.find(key);
            m_cacheBytes -= it->second.bytes;
            m_tiles.erase(it);
        }
    }

    void ViewRenderer::DrawLayer(ImagePyramid const& src, SourceRect const& region, uint64_t layer, D2D1_INTERPOLATION_MODE enlarge,
                                 D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible)
    {
        double const ax = m_displayW / region.w, ay = m_displayH / region.h; // displayed pixels per source pixel
        double const perSource = std::min(ax, ay) * targetScale;                 // target pixels per source pixel
        int level = LevelFor(perSource, src.levels.size());
        bool const all = m_onCard && !m_beside && !m_down; // the card does not need it
        if (m_moving && !all && size_t(level) + 1 < src.levels.size() && std::ldexp(perSource, level) < 0.7071) ++level, m_stats.lighter = m_onCard && !m_beside;
        if (m_moving && m_down && size_t(level) + 1 < src.levels.size() && std::ldexp(perSource, level) < 1.001) ++level, m_stats.lighter = true;
        m_stats.level = level;

        // Where a level lies on the target, and which of its tiles cover what is visible.
        struct Cover
        {
            D2D1_MATRIX_3X2_F toTarget;
            uint32_t tx0, tx1, ty0, ty1;
            PixelRect seen;
        };
        auto const cover = [&](int of) -> std::optional<Cover> {
            HostImage const& lv = src.levels[size_t(of)];
            double const lx = double(src.Width()) / lv.w, ly = double(src.Height()) / lv.h; // source pixels per level pixel
            Cover c{};
            c.toTarget = D2D1::Matrix3x2F::Scale(float(lx), float(ly)) * D2D1::Matrix3x2F::Translation(float(-region.x), float(-region.y)) *
                         D2D1::Matrix3x2F::Scale(float(ax), float(ay)) * displayToTarget;
            D2D1_MATRIX_3X2_F inverse = c.toTarget;
            if (!D2D1InvertMatrix(&inverse)) return {};
            D2D1_POINT_2F const a = Apply(inverse, targetVisible.left, targetVisible.top);
            D2D1_POINT_2F const b = Apply(inverse, targetVisible.right, targetVisible.bottom);
            auto tileRange = [](float lo, float hi, uint32_t size, uint32_t& first, uint32_t& last) {
                float const l = std::max(0.0f, std::min(lo, hi)), h = std::min(float(size), std::max(lo, hi));
                if (h <= l) return false;
                first = static_cast<uint32_t>(l) / kTile;
                last = std::min((size - 1) / kTile, static_cast<uint32_t>(h) / kTile);
                return true;
            };
            if (!tileRange(a.x, b.x, lv.w, c.tx0, c.tx1) || !tileRange(a.y, b.y, lv.h, c.ty0, c.ty1)) return {};
            // (As much around it as the filter reaches.)
            int32_t const x0 = int32_t(std::floor(std::min(a.x, b.x))) - int32_t(kBorder), y0 = int32_t(std::floor(std::min(a.y, b.y))) - int32_t(kBorder);
            int32_t const x1 = int32_t(std::ceil(std::max(a.x, b.x))) + int32_t(kBorder), y1 = int32_t(std::ceil(std::max(a.y, b.y))) + int32_t(kBorder);
            c.seen = {x0, y0, x1 - x0, y1 - y0};
            return c;
        };
        // Draws, or only looks at, those of its tiles that have something to show. `before`: the level was drawn before, and a tile of the state before does not count, unless that is still seen.
        // false: there is a gap.
        auto const draw = [&](int of, Cover const& c, bool before, bool paints) {
            bool complete = true;
            HostImage const& lv = src.levels[size_t(of)];
            if (paints) m_ctx->SetTransform(c.toTarget);
            for (uint32_t ty = c.ty0; ty <= c.ty1; ++ty)
                for (uint32_t tx = c.tx0; tx <= c.tx1; ++tx)
                {
                    auto const tile = m_tiles.find(KeyOf(layer, of, tx, ty));
                    if (tile == m_tiles.end() || !tile->second.bitmap || tile->second.gone || (before && !m_stateFrom && tile->second.dirty.w > 0 && !tile->second.later))
                    {
                        complete = complete && Covered(layer, src, region, lv, TileRect({lv.w, lv.h}, tx, ty), c.toTarget);
                        continue;
                    }
                    int32_t const x = int32_t(tx * kTile), y = int32_t(ty * kTile);
                    PixelRect core{x, y, std::min(int32_t(lv.w) - x, int32_t(kTile)), std::min(int32_t(lv.h) - y, int32_t(kTile))};
                    if (PixelRect const& valid = tile->second.valid; valid.w > 0) // a slider was moved, and has not reached all of it
                    {
                        PixelRect const need = Both(core, c.seen);
                        for (PixelRect const& rest : Without(need, valid)) complete = complete && Covered(layer, src, region, lv, rest, c.toTarget);
                        core = Both(core, valid);
                        if (core.w <= 0) continue;
                    }
                    if (!paints) continue;
                    tile->second.lastFrame = m_frame;
                    m_ctx->PushAxisAlignedClip(D2D1::RectF(float(core.x), float(core.y), float(core.x + core.w), float(core.y + core.h)), D2D1_ANTIALIAS_MODE_ALIASED);
                    m_ctx->DrawBitmap(tile->second.bitmap.get(), &tile->second.bordered, 1.0f, perSource < 1 || of > 0 ? D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC : enlarge,
                                      nullptr, nullptr);
                    m_ctx->PopAxisAlignedClip();
                    ++m_stats.tilesDrawn;
                }
            return complete;
        };

        // Only the displayed image (a crop shows part of the source).
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PushAxisAlignedClip(D2D1::RectF(0, 0, float(m_displayW), float(m_displayH)), D2D1_ANTIALIAS_MODE_ALIASED);
        if (auto const c = cover(level))
        {
            FindPieces(src, region, layer, level, c->tx0, c->ty0, c->tx1, c->ty1, c->seen, c->toTarget);
            if (!m_finding)
            {
                MakePieces();
                int& last = m_complete[layer];
                if (m_moving || draw(level, *c, false, false)) last = level;
                else
                {
                    // Below what is there already: the level that was complete last. Where it has gaps too, one of so few pixels that they are painted here and now.
                    auto const old = last >= 0 && last != level && size_t(last) < src.levels.size() ? cover(last) : std::nullopt;
                    if (!old || !draw(last, *old, true, false))
                    {
                        int few = level;
                        std::optional<Cover> least = c;
                        while (least && size_t(few) + 1 < src.levels.size() && size_t(least->seen.w) * size_t(least->seen.h) > kFew) least = cover(++few);
                        if (least)
                        {
                            FindPieces(src, region, layer, few, least->tx0, least->ty0, least->tx1, least->ty1, least->seen, least->toTarget);
                            std::vector<Piece> pieces = std::exchange(m_pieces, {});
                            // Only what is in view, and has nothing to show yet, or pixels from before a part of the upscale came. (At the level itself what waits to
                            // change as one keeps what it has.)
                            bool const before = m_stateFrom && m_shownPaint && (m_shownPaint->nothing || m_shownPaint->paint) && (layer != kAfterLayer || m_shownKnows);
                            std::erase_if(pieces, [&](Piece& p) {
                                if (Within(p.tile, p.at)) p.at = Both(p.at, least->seen);
                                if (p.at.w <= 0 || Covered(layer, src, region, src.levels[size_t(few)], p.at, least->toTarget)) return true;
                                auto const tile = m_tiles.find(p.key);
                                bool const strip = tile != m_tiles.end() && tile->second.valid.w > 0 && !Within(p.at, tile->second.valid);
                                return !p.missing && !strip && (before || few == level || p.same);
                            });
                            if (before) MakeAsBefore(pieces);
                            else MakeNow(pieces);
                            if (few != level) draw(few, *least, false, true);
                        }
                    }
                    if (old) draw(last, *old, true, true);
                }
                draw(level, *c, false, true);
                m_drew = true;
            }
        }
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PopAxisAlignedClip();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
    }

    // The source, then the upscaled side over it in `afterPart`. Where the upscaled side is transparent (not computed yet) the source shows, in
    // its colours to come when they are known.
    void ViewRenderer::DrawBoth(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible, D2D1_RECT_F const& afterPart)
    {
        if (m_streamBefore)
        {
            DrawStream(displayToTarget, targetScale, afterPart);
            return;
        }
        // First all that is to be painted, of every picture, for the threads to share: one picture after the other they would wait for the last of each.
        if (!m_finding && m_paint && (m_moving || m_repaint))
        {
            m_repaint = false;
            m_finding = true;
            DrawBoth(displayToTarget, targetScale, targetVisible, afterPart);
            m_finding = false;
            MakePieces();
        }
        bool const after = m_after && !m_after->levels.empty();
        bool const afterSource = m_afterSource && !m_afterSource->levels.empty() && m_afterSourceRegion.w > 0 && m_afterSourceRegion.h > 0;
        bool const two = (after || afterSource) && afterPart.left < afterPart.right;
        // Below the source with its colors to come the source itself is not needed, but for one pixel at the divider.
        D2D1_RECT_F rest = targetVisible;
        auto const hidden = [&] { // nor is it below the upscale, where that is complete
            D2D1_MATRIX_3X2_F inverse = displayToTarget;
            if (!after || !D2D1InvertMatrix(&inverse)) return false;
            D2D1_POINT_2F const a = Apply(inverse, afterPart.left, afterPart.top), b = Apply(inverse, afterPart.right, afterPart.bottom);
            return AfterHides({a.x / m_displayW, a.y / m_displayH, (b.x - a.x) / m_displayW, (b.y - a.y) / m_displayH});
        };
        bool const below = two && !afterSource && hidden();
        m_coveredPart.reset();
        if (below) // (an edge of the target is none)
        {
            float const beyond = 1e9f;
            m_coveredPart = {afterPart.left > targetVisible.left ? afterPart.left : -beyond, -beyond, afterPart.right < targetVisible.right ? afterPart.right : beyond, beyond};
        }
        if (two && (afterSource || ((m_moving || m_prepare) && below)))
        {
            if (afterPart.left > targetVisible.left) rest.right = std::min(rest.right, afterPart.left + 1);
            else if (afterPart.right < targetVisible.right) rest.left = std::max(rest.left, afterPart.right - 1);
            else rest.right = rest.left;
        }
        if (rest.left < rest.right)
        {
            m_ctx->PushAxisAlignedClip(rest, D2D1_ANTIALIAS_MODE_ALIASED);
            DrawLayer(*m_source, m_region, kSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale, rest);
            m_ctx->PopAxisAlignedClip();
        }
        if (!two) return;
        m_ctx->PushAxisAlignedClip(afterPart, D2D1_ANTIALIAS_MODE_ALIASED);
        if (afterSource)
            DrawLayer(*m_afterSource, m_afterSourceRegion, kAfterSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale,
                      afterPart);
        if (after)
            DrawLayer(*m_after, {0, 0, double(m_after->levels[0].w), double(m_after->levels[0].h)}, kAfterLayer, D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
                      displayToTarget, targetScale, afterPart);
        m_ctx->PopAxisAlignedClip();
    }

    bool ViewRenderer::ReadTarget(HostImage& out)
    {
        winrt::com_ptr<ID2D1Bitmap1> copy;
        auto const props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_CPU_READ | D2D1_BITMAP_OPTIONS_CANNOT_DRAW, kFormat);
        D2D1_MAPPED_RECT px{};
        if (!out.Allocate(m_width, m_height) || FAILED(m_ctx->CreateBitmap(D2D1::SizeU(m_width, m_height), nullptr, 0, &props, copy.put())) ||
            FAILED(copy->CopyFromBitmap(nullptr, m_target.get(), nullptr)) || FAILED(copy->Map(D2D1_MAP_OPTIONS_READ, &px)))
            return false;
        for (uint32_t y = 0; y < m_height; ++y) std::memcpy(out.Row(y), px.bits + size_t(y) * px.pitch, size_t(m_width) * 4);
        copy->Unmap();
        return true;
    }

    // No picture was drawn in this frame: what no tile waits for goes, or a frame would be asked for it again and again.
    void ViewRenderer::NothingDrawn()
    {
        DropLate(false);
        if (m_late.empty()) m_stateFrom = 0;
    }

    bool ViewRenderer::Render(ViewState const& view, double dividerX, Sides sides)
    {
        // The "after" side of a target, with the divider at `divider` (target x).
        auto const afterPart = [sides](D2D1_RECT_F part, float divider) {
            if (sides == Sides::BeforeAfter) part.left = std::max(part.left, divider);
            else if (sides == Sides::AfterBefore) part.right = std::min(part.right, divider);
            else if (sides == Sides::Before) part.right = part.left;
            return part;
        };
        double const t0 = Now();
        ++m_frame;
        m_stats = {};
        m_more = m_soon = m_looked = m_drew = false;
        m_waker->wanted = false;
        m_portionFrom = 0;
        m_framePaint.reset();
        if (!m_ctx && !CreateDevice())
        {
            ReleaseDevice();
            NothingDrawn();
            return true; // no device to lose: asking again at once would only loop
        }
        if (!m_target)
        {
            NothingDrawn();
            return true;
        }
        m_cardPace.Choose(m_choice, m_software);
        if (MovesOnCard() && !m_pass)
        {
            m_pass = SliderPass::Make(m_d3d.get(), m_way.numbers);
            m_passFailed = !m_pass;
        }
        m_onCard = MovesOnCard() && m_pass;
        m_ctx->SetTarget(m_target.get());
        m_ctx->BeginDraw();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        m_ctx->Clear(m_background);
        DrawAdjusted();

        ViewState v = view;
        bool const content = m_streamBefore ? true : m_source && !m_source->levels.empty() && m_region.w > 0 && m_region.h > 0;
        if (content && HasImage(v))
        {
            double const z = v.zoom;
            if (z < 1 - 1e-9)
            {
                D2D1_MATRIX_3X2_F const m = D2D1::Matrix3x2F::Scale(float(z), float(z)) * D2D1::Matrix3x2F::Translation(float(v.ox), float(v.oy));
                D2D1_RECT_F const all = D2D1::RectF(0, 0, float(m_width), float(m_height));
                DrawBoth(m, z, all, afterPart(all, float(dividerX)));
            }
            else
            {
                // The visible output pixels, drawn at output size, then enlarged with no smoothing.
                double const dx0 = std::max(0.0, -v.ox / z), dy0 = std::max(0.0, -v.oy / z);
                double const dx1 = std::min(m_displayW, (m_width - v.ox) / z), dy1 = std::min(m_displayH, (m_height - v.oy) / z);
                int const x0 = static_cast<int>(std::floor(dx0)), y0 = static_cast<int>(std::floor(dy0));
                int const x1 = static_cast<int>(std::ceil(dx1)), y1 = static_cast<int>(std::ceil(dy1));
                UINT32 const rw = x1 > x0 ? x1 - x0 : 0, rh = y1 > y0 ? y1 - y0 : 0;
                if (rw > 0 && rh > 0)
                {
                    if (!m_intermediate || m_intermediateSize.width < rw || m_intermediateSize.height < rh)
                    {
                        m_intermediate = nullptr;
                        m_intermediateSize = D2D1::SizeU(std::max(rw, m_intermediateSize.width), std::max(rh, m_intermediateSize.height));
                        auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET, kFormat);
                        m_ctx->CreateBitmap(m_intermediateSize, nullptr, 0, &props, m_intermediate.put());
                    }
                    if (m_intermediate)
                    {
                        m_ctx->SetTarget(m_intermediate.get());
                        m_ctx->Clear(D2D1::ColorF(0, 0, 0, 0));
                        D2D1_RECT_F const all = D2D1::RectF(0, 0, float(rw), float(rh));
                        DrawBoth(D2D1::Matrix3x2F::Translation(float(-x0), float(-y0)), 1.0, all, afterPart(all, float((dividerX - v.ox) / z - x0)));
                        m_ctx->SetTarget(m_target.get());
                        D2D1_RECT_F const dest = D2D1::RectF(float(v.ox + x0 * z), float(v.oy + y0 * z), float(v.ox + x1 * z), float(v.oy + y1 * z));
                        D2D1_RECT_F const from = D2D1::RectF(0, 0, float(rw), float(rh));
                        m_ctx->DrawBitmap(m_intermediate.get(), &dest, 1.0f, D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR, &from, nullptr);
                    }
                }
            }
        }

        m_other = false;
        if (m_prepare) // (a move makes the rest itself)
        {
            m_prepare = m_onCard && !m_streamBefore && !m_moving && !PrepareTiles();
            m_more = m_more || m_prepare;
        }
        else if (m_idle && m_onCard && !m_streamBefore && !m_moving && !m_more && m_late.empty()) m_more = !PrepareTiles(true);
        if (m_moving && m_stats.painted)
        {
            m_beside = m_stats.painted > 2 * m_stats.onCard;
            if (!m_stats.onCard) m_cardPace.ProcessorTook(m_stats.paintMs);
        }
        if (m_pass)
            while (m_pass->Took(m_stats.cardMs)) m_cardPace.CardTook(m_stats.cardMs);
        double const t1 = Now();
        HRESULT hr = m_ctx->EndDraw();
        m_stats.endMs = Now() - t1;
        if (HostImage* const shot = std::exchange(m_shot, nullptr); shot && (FAILED(hr) || !ReadTarget(*shot))) *shot = {};
        double const t2 = Now();
        if (SUCCEEDED(hr)) hr = m_swapChain->Present(1, 0);
        m_stats.presentMs = Now() - t2;
        bool presented = true;
        if (hr == D2DERR_RECREATE_TARGET || hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
        {
            ReleaseDevice(); // recreated on the next render
            m_more = m_soon = false; // (whether that is asked for is what Render returns)
            // The caller asks for that next render once; if the new device fails too, it is not asked again until a
            // frame has been presented.
            presented = m_deviceLostReported;
            m_deviceLostReported = true;
        }
        else if (SUCCEEDED(hr))
        {
            m_deviceLostReported = false;
        }
        Trim();
        if (!content || m_streamBefore) NothingDrawn();
        if (m_moving) m_shownPaint.reset();
        else if (!m_stateFrom && m_framePaint) m_shownPaint = std::move(m_framePaint), m_shownKnows = true;
        m_stats.cacheBytes = m_cacheBytes;
        m_stats.renderMs = Now() - t0;
        return presented;
    }
}
