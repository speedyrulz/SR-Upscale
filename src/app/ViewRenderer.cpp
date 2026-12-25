#include "pch.h"
#include "ViewRenderer.h"

#include <microsoft.ui.xaml.media.dxinterop.h>

#include <cfloat>

namespace srup_app
{
    namespace
    {
        constexpr uint32_t kTile = 512;                    // tile size on the graphics card, before its border
        constexpr uint32_t kBorder = 8;                    // neighbours' pixels around each tile, for filtering
        // The layers, bottom first: the top two bits of a cached tile's key.
        constexpr uint64_t kSourceLayer = 0, kAfterSourceLayer = 1, kAfterLayer = 2;
        constexpr size_t kCacheBudget = 256ull << 20;      // tiles kept on the graphics card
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
        m_tiles.clear();
        m_cacheBytes = 0;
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
        if (FAILED(hr))
            hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, flags, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION, m_d3d.put(),
                                   nullptr, nullptr);
        if (FAILED(hr)) return false;
        D2D1_FACTORY_OPTIONS options{};
        if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), &options, m_factory.put_void()))) return false;
        auto dxgi = m_d3d.as<IDXGIDevice>();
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
        m_source = std::move(source);
        m_tiles.clear();
        m_cacheBytes = 0;
    }

    void ViewRenderer::SetAfter(std::shared_ptr<ImagePyramid const> after)
    {
        m_after = std::move(after);
        DropLayer(kAfterLayer);
    }

    void ViewRenderer::ReplaceAfter(std::shared_ptr<ImagePyramid const> copy) { m_after = std::move(copy); }

    void ViewRenderer::SetAfterSource(std::shared_ptr<ImagePyramid const> source, SourceRect region)
    {
        m_afterSource = std::move(source);
        m_afterSourceRegion = region;
        DropLayer(kAfterSourceLayer);
    }

    void ViewRenderer::DropLayer(uint64_t layer)
    {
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

    void ViewRenderer::InvalidateAfter(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1)
    {
        for (auto it = m_tiles.begin(); it != m_tiles.end();)
        {
            uint64_t const key = it->first;
            if (key >> 62 == kAfterLayer)
            {
                int const level = static_cast<int>((key >> 48) & 0x3FFF);
                uint32_t const ty = static_cast<uint32_t>((key >> 24) & 0xFFFFFF), tx = static_cast<uint32_t>(key & 0xFFFFFF);
                // The tile's bordered area in level-0 pixels.
                uint64_t const f = 1ull << level;
                uint64_t const lx0 = (uint64_t(tx) * kTile > kBorder ? uint64_t(tx) * kTile - kBorder : 0) * f;
                uint64_t const ly0 = (uint64_t(ty) * kTile > kBorder ? uint64_t(ty) * kTile - kBorder : 0) * f;
                uint64_t const lx1 = (uint64_t(tx + 1) * kTile + kBorder) * f, ly1 = (uint64_t(ty + 1) * kTile + kBorder) * f;
                if (lx0 < x1 && x0 < lx1 && ly0 < y1 && y0 < ly1)
                {
                    m_cacheBytes -= it->second.bytes;
                    it = m_tiles.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }

    void ViewRenderer::SetGeometry(SourceRect region, double displayW, double displayH)
    {
        m_region = region;
        m_displayW = displayW;
        m_displayH = displayH;
    }

    ViewRenderer::Tile* ViewRenderer::GetTile(ImagePyramid const& src, uint64_t layer, int level, uint32_t tx, uint32_t ty)
    {
        uint64_t const key = (layer << 62) | (uint64_t(level) << 48) | (uint64_t(ty) << 24) | tx;
        if (auto it = m_tiles.find(key); it != m_tiles.end())
        {
            it->second.lastFrame = m_frame;
            return &it->second;
        }
        double const t0 = Now();
        HostImage const& lv = src.levels[level];
        uint32_t const x0 = tx * kTile, y0 = ty * kTile;
        uint32_t const x1 = std::min(lv.w, x0 + kTile), y1 = std::min(lv.h, y0 + kTile);
        uint32_t const bx0 = x0 > kBorder ? x0 - kBorder : 0, by0 = y0 > kBorder ? y0 - kBorder : 0;
        uint32_t const bx1 = std::min(lv.w, x1 + kBorder), by1 = std::min(lv.h, y1 + kBorder);
        Tile tile;
        auto props = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_NONE, kFormat);
        if (FAILED(m_ctx->CreateBitmap(D2D1::SizeU(bx1 - bx0, by1 - by0), lv.Row(by0) + size_t(bx0) * 4, static_cast<UINT32>(lv.stride), &props,
                                       tile.bitmap.put())))
            return nullptr;
        tile.bordered = D2D1::RectF(float(bx0), float(by0), float(bx1), float(by1));
        tile.lastFrame = m_frame;
        tile.bytes = size_t(bx1 - bx0) * (by1 - by0) * 4;
        m_cacheBytes += tile.bytes;
        ++m_stats.uploads;
        m_stats.uploadMs += Now() - t0;
        return &m_tiles.emplace(key, std::move(tile)).first->second;
    }

    void ViewRenderer::Trim()
    {
        if (m_cacheBytes <= kCacheBudget) return;
        std::vector<std::pair<uint64_t, uint64_t>> byAge; // last frame, key
        for (auto const& [key, tile] : m_tiles)
            if (tile.lastFrame != m_frame) byAge.emplace_back(tile.lastFrame, key);
        std::sort(byAge.begin(), byAge.end());
        for (auto const& [frame, key] : byAge)
        {
            if (m_cacheBytes <= kCacheBudget * 3 / 4) break;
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
        int level = 0;
        if (perSource < 1)
            level = std::clamp(static_cast<int>(std::floor(std::log2(1.0 / perSource))), 0, static_cast<int>(src.levels.size()) - 1);
        HostImage const& lv = src.levels[level];
        double const lx = double(src.Width()) / lv.w, ly = double(src.Height()) / lv.h; // source pixels per level pixel
        D2D1_MATRIX_3X2_F const levelToTarget = D2D1::Matrix3x2F::Scale(float(lx), float(ly)) *
                                                D2D1::Matrix3x2F::Translation(float(-region.x), float(-region.y)) *
                                                D2D1::Matrix3x2F::Scale(float(ax), float(ay)) * displayToTarget;
        m_stats.level = level;

        // Only the displayed image (a crop shows part of the source).
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PushAxisAlignedClip(D2D1::RectF(0, 0, float(m_displayW), float(m_displayH)), D2D1_ANTIALIAS_MODE_ALIASED);

        // The visible area in level pixels, then the tiles that cover it.
        D2D1_MATRIX_3X2_F inverse = levelToTarget;
        if (!D2D1InvertMatrix(&inverse))
        {
            m_ctx->PopAxisAlignedClip();
            return;
        }
        D2D1_POINT_2F const a = Apply(inverse, targetVisible.left, targetVisible.top);
        D2D1_POINT_2F const b = Apply(inverse, targetVisible.right, targetVisible.bottom);
        auto tileRange = [](float lo, float hi, uint32_t size, uint32_t& first, uint32_t& last) {
            float const l = std::max(0.0f, std::min(lo, hi)), h = std::min(float(size), std::max(lo, hi));
            if (h <= l) return false;
            first = static_cast<uint32_t>(l) / kTile;
            last = std::min((size - 1) / kTile, static_cast<uint32_t>(h) / kTile);
            return true;
        };
        uint32_t tx0, tx1, ty0, ty1;
        if (tileRange(a.x, b.x, lv.w, tx0, tx1) && tileRange(a.y, b.y, lv.h, ty0, ty1))
        {
            m_ctx->SetTransform(levelToTarget);
            for (uint32_t ty = ty0; ty <= ty1; ++ty)
                for (uint32_t tx = tx0; tx <= tx1; ++tx)
                {
                    Tile* tile = GetTile(src, layer, level, tx, ty);
                    if (!tile) continue;
                    D2D1_RECT_F const core = D2D1::RectF(float(tx * kTile), float(ty * kTile), float(std::min(lv.w, (tx + 1) * kTile)),
                                                         float(std::min(lv.h, (ty + 1) * kTile)));
                    m_ctx->PushAxisAlignedClip(core, D2D1_ANTIALIAS_MODE_ALIASED);
                    m_ctx->DrawBitmap(tile->bitmap.get(), &tile->bordered, 1.0f, perSource < 1 ? D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC : enlarge,
                                      nullptr, nullptr);
                    m_ctx->PopAxisAlignedClip();
                    ++m_stats.tilesDrawn;
                }
        }
        m_ctx->SetTransform(displayToTarget);
        m_ctx->PopAxisAlignedClip();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
    }

    // The source everywhere, then the upscaled side over it in `afterPart`. Where the upscaled side is transparent (not
    // computed yet) the source shows, in its colours to come when they are known.
    void ViewRenderer::DrawBoth(D2D1_MATRIX_3X2_F const& displayToTarget, double targetScale, D2D1_RECT_F const& targetVisible, D2D1_RECT_F const& afterPart)
    {
        if (m_streamBefore)
        {
            DrawStream(displayToTarget, targetScale, afterPart);
            return;
        }
        DrawLayer(*m_source, m_region, kSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale, targetVisible);
        bool const after = m_after && !m_after->levels.empty();
        bool const afterSource = m_afterSource && !m_afterSource->levels.empty() && m_afterSourceRegion.w > 0 && m_afterSourceRegion.h > 0;
        if ((!after && !afterSource) || afterPart.left >= afterPart.right) return;
        m_ctx->PushAxisAlignedClip(afterPart, D2D1_ANTIALIAS_MODE_ALIASED);
        if (afterSource)
            DrawLayer(*m_afterSource, m_afterSourceRegion, kAfterSourceLayer, D2D1_INTERPOLATION_MODE_HIGH_QUALITY_CUBIC, displayToTarget, targetScale,
                      targetVisible);
        if (after)
            DrawLayer(*m_after, {0, 0, double(m_after->Width()), double(m_after->Height())}, kAfterLayer, D2D1_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
                      displayToTarget, targetScale, targetVisible);
        m_ctx->PopAxisAlignedClip();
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
        if (!m_ctx && !CreateDevice())
        {
            ReleaseDevice();
            return true; // no device to lose: asking again at once would only loop
        }
        if (!m_target) return true;
        m_ctx->SetTarget(m_target.get());
        m_ctx->BeginDraw();
        m_ctx->SetTransform(D2D1::Matrix3x2F::Identity());
        m_ctx->Clear(m_background);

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

        HRESULT hr = m_ctx->EndDraw();
        if (SUCCEEDED(hr)) hr = m_swapChain->Present(1, 0);
        bool presented = true;
        if (hr == D2DERR_RECREATE_TARGET || hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET)
        {
            ReleaseDevice(); // recreated on the next render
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
        m_stats.cacheBytes = m_cacheBytes;
        m_stats.renderMs = Now() - t0;
        return presented;
    }
}
