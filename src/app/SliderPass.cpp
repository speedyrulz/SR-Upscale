#include "SliderPass.h"

#include <DirectXPackedVector.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>

#include "srup.h"

#include "shaders/AdjustPs.h" // made of the .hlsl files by the build
#include "shaders/AroundAcross.h"
#include "shaders/AroundDown.h"
#include "shaders/AroundLine.h"
#include "shaders/AroundStart.h"
#include "shaders/TilePs.h"
#include "shaders/TileVs.h"

namespace srup_app
{
    // As shaders/Move.hlsli has them.
    struct SliderPass::Constants
    {
        float was[24], now[24];
        float steps[8]; // laid, tones, undo, lay, pale, strong, plain, 0: not quite those of srup_touch_numbers
        float placeWas[4], placeNow[4];
        float last[4];
        float ends[4];
        float mixNow[4], mixWas[4];
    };

    namespace
    {
        constexpr size_t kPlanes = 4, kPositions = 6; // kept: a drag has two positions, of one plane or two
        constexpr UINT kSlots = 9;                    // pictures that a shader reads

        D3D11_RECT All(uint32_t w, uint32_t h) { return {0, 0, LONG(w), LONG(h)}; }
    }

    SliderPass::SliderPass(ID3D11Device* device, MoveNumbers numbers) : m_numbers(std::move(numbers))
    {
        m_device.copy_from(device);
        m_device->GetImmediateContext(m_context.put());
    }

    std::unique_ptr<SliderPass> SliderPass::Make(ID3D11Device* device, MoveNumbers numbers)
    {
        if (!device || !numbers) return nullptr;
        std::unique_ptr<SliderPass> pass(new SliderPass(device, std::move(numbers)));
        return pass->Create() ? std::move(pass) : nullptr;
    }

    bool SliderPass::Create()
    {
        auto const pixels = [&](auto const& code, winrt::com_ptr<ID3D11PixelShader>& to) { return SUCCEEDED(m_device->CreatePixelShader(code, sizeof(code), nullptr, to.put())); };
        if (FAILED(m_device->CreateVertexShader(kTileVs, sizeof(kTileVs), nullptr, m_all.put()))) return false;
        if (!pixels(kTilePs, m_tile) || !pixels(kAdjustPs, m_adjust) || !pixels(kAroundStart, m_start) || !pixels(kAroundAcross, m_across) || !pixels(kAroundDown, m_down) || !pixels(kAroundLine, m_line)) return false;
        D3D11_BUFFER_DESC b{sizeof(Constants), D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
        if (FAILED(m_device->CreateBuffer(&b, nullptr, m_move.put()))) return false;
        b.ByteWidth = 16;
        if (FAILED(m_device->CreateBuffer(&b, nullptr, m_box.put()))) return false;
        D3D11_RASTERIZER_DESC r{};
        r.FillMode = D3D11_FILL_SOLID;
        r.CullMode = D3D11_CULL_NONE;
        r.DepthClipEnable = TRUE;
        r.ScissorEnable = TRUE;
        if (FAILED(m_device->CreateRasterizerState(&r, m_raster.put()))) return false;
        D3D11_QUERY_DESC const all{D3D11_QUERY_TIMESTAMP_DISJOINT, 0}, at{D3D11_QUERY_TIMESTAMP, 0};
        for (Clock& c : m_clocks)
            if (FAILED(m_device->CreateQuery(&all, c.all.put())) || FAILED(m_device->CreateQuery(&at, c.begin.put())) || FAILED(m_device->CreateQuery(&at, c.end.put())))
                c = {}; // then nothing is measured
        return true;
    }

    SliderPass::Picture SliderPass::Texture(uint32_t w, uint32_t h, DXGI_FORMAT format, bool target, void const* px, size_t stride) const
    {
        Picture p;
        D3D11_TEXTURE2D_DESC d{};
        d.Width = w;
        d.Height = h;
        d.MipLevels = d.ArraySize = 1;
        d.Format = format;
        d.SampleDesc.Count = 1;
        d.Usage = D3D11_USAGE_DEFAULT;
        d.BindFlags = D3D11_BIND_SHADER_RESOURCE | (target ? D3D11_BIND_RENDER_TARGET : 0);
        D3D11_SUBRESOURCE_DATA const from{px, UINT(stride), 0};
        if (FAILED(m_device->CreateTexture2D(&d, px ? &from : nullptr, p.texture.put()))) return {};
        if (FAILED(m_device->CreateShaderResourceView(p.texture.get(), nullptr, p.from.put()))) return {};
        if (target && FAILED(m_device->CreateRenderTargetView(p.texture.get(), nullptr, p.to.put()))) return {};
        return p;
    }

    SliderPass::Picture SliderPass::Pixels(uint32_t w, uint32_t h, void const* bgra, size_t stride) const { return Texture(w, h, DXGI_FORMAT_B8G8R8A8_UNORM, false, bgra, stride); }
    SliderPass::Picture SliderPass::Target(uint32_t w, uint32_t h) const { return Texture(w, h, DXGI_FORMAT_B8G8R8A8_UNORM, true, nullptr, 0); }

    SliderPass::Picture SliderPass::Plain(uint32_t w, uint32_t h, uint16_t const* halves) const
    {
        return Texture(w, h, DXGI_FORMAT_R16G16B16A16_FLOAT, false, halves, size_t(w) * kPlainBytes);
    }

    SliderPass::Picture SliderPass::Knot(uint32_t w, uint32_t h, uint32_t const* packed) const { return Texture(w, h, DXGI_FORMAT_R10G10B10A2_UNORM, false, packed, size_t(w) * 4); }

    SliderPass::Picture SliderPass::Copy(Picture const& of) const
    {
        D3D11_TEXTURE2D_DESC d{};
        of.texture->GetDesc(&d);
        Picture p = Pixels(d.Width, d.Height, nullptr, 0);
        if (p) m_context->CopyResource(p.texture.get(), of.texture.get());
        return p;
    }

    void SliderPass::Halves(float const* rgb, size_t pixels, uint16_t* to)
    {
        using namespace DirectX::PackedVector;
        for (int c = 0; c < 3; ++c) XMConvertFloatToHalfStream(to + c, kPlainBytes, rgb + c, 3 * sizeof(float), pixels);
        for (size_t i = 0; i < pixels; ++i) to[4 * i + 3] = 0; // (nobody reads it)
    }

    bool SliderPass::Write(ID3D11Buffer* buffer, void const* from, size_t bytes)
    {
        D3D11_MAPPED_SUBRESOURCE m{};
        if (FAILED(m_context->Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, &m))) return false;
        std::memcpy(m.pData, from, bytes);
        m_context->Unmap(buffer, 0);
        return true;
    }

    // All that Direct2D may have left another way, once for a frame.
    void SliderPass::Begin()
    {
        if (std::exchange(m_begun, true)) return;
        for (Clock& c : m_clocks)
        {
            if (!c.end || c.asked) continue;
            m_context->Begin(c.all.get());
            m_context->End(c.begin.get());
            c.runs = true;
            break;
        }
        ID3D11Buffer* const buffers[] = {m_move.get(), m_box.get()};
        m_context->IASetInputLayout(nullptr);
        m_context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        m_context->VSSetShader(m_all.get(), nullptr, 0);
        m_context->GSSetShader(nullptr, nullptr, 0);
        if (m_device->GetFeatureLevel() >= D3D_FEATURE_LEVEL_11_0)
        {
            m_context->HSSetShader(nullptr, nullptr, 0);
            m_context->DSSetShader(nullptr, nullptr, 0);
        }
        m_context->PSSetConstantBuffers(0, 2, buffers);
        m_context->RSSetState(m_raster.get());
        m_context->OMSetBlendState(nullptr, nullptr, ~0u);
        m_context->OMSetDepthStencilState(nullptr, 0);
        m_context->SetPredication(nullptr, FALSE);
    }

    void SliderPass::Done()
    {
        if (!std::exchange(m_begun, false)) return;
        ID3D11ShaderResourceView* const none[kSlots] = {};
        m_context->PSSetShaderResources(0, kSlots, none);
        m_context->OMSetRenderTargets(0, nullptr, nullptr);
        for (Clock& c : m_clocks)
        {
            if (!std::exchange(c.runs, false)) continue;
            m_context->End(c.end.get());
            m_context->End(c.all.get());
            c.asked = true;
        }
    }

    bool SliderPass::Took(double& ms)
    {
        for (Clock& c : m_clocks)
        {
            D3D11_QUERY_DATA_TIMESTAMP_DISJOINT all{};
            uint64_t begin = 0, end = 0;
            auto const get = [&](auto const& query, auto& to) { return m_context->GetData(query.get(), &to, sizeof(to), D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK; };
            if (!c.asked || !get(c.all, all) || !get(c.begin, begin) || !get(c.end, end)) continue;
            c.asked = false;
            if (all.Disjoint || !all.Frequency || end < begin) continue;
            ms = double(end - begin) * 1000 / double(all.Frequency);
            return true;
        }
        return false;
    }

    void SliderPass::Pass(ID3D11PixelShader* shader, ID3D11RenderTargetView* to, uint32_t w, uint32_t h, std::initializer_list<ID3D11ShaderResourceView*> from, D3D11_RECT const& part)
    {
        ID3D11ShaderResourceView* pictures[kSlots] = {};
        m_context->PSSetShaderResources(0, kSlots, pictures); // (what was drawn into is read next)
        m_context->OMSetRenderTargets(1, &to, nullptr);
        std::copy(from.begin(), from.end(), pictures);
        m_context->PSSetShaderResources(0, kSlots, pictures);
        m_context->PSSetShader(shader, nullptr, 0);
        D3D11_VIEWPORT const view{0, 0, float(w), float(h), 0, 1};
        m_context->RSSetViewports(1, &view);
        m_context->RSSetScissorRects(1, &part);
        m_context->Draw(3, 0);
    }

    // What there is of a position; the one that nobody has asked for the longest gives its place.
    SliderPass::Ready* SliderPass::Of(SliderPositionPtr const& position)
    {
        auto it = std::find_if(m_ready.begin(), m_ready.end(), [&](Ready const& r) { return r.of == position; });
        if (it == m_ready.end())
        {
            if (m_ready.size() < kPositions) it = m_ready.insert(m_ready.end(), Ready());
            else it = std::min_element(m_ready.begin(), m_ready.end(), [](Ready const& a, Ready const& b) { return a.used < b.used; });
            Picture around = std::move(it->around); // its texture is good for the next one
            uint32_t const w = it->w, h = it->h;
            *it = {};
            it->of = position;
            it->around = std::move(around);
            it->w = w, it->h = h;
        }
        it->used = ++m_uses;
        return &*it;
    }

    bool SliderPass::Around(Ready& ready, float const (&end)[24], srup_touch_plane const& plane)
    {
        uint32_t const w = uint32_t(plane.width), h = uint32_t(plane.height);
        auto light = std::find_if(m_planes.begin(), m_planes.end(), [&](Plane const& p) { return p.light == plane.light; });
        if (light == m_planes.end())
        {
            Picture picture = Texture(w, h, DXGI_FORMAT_R32_FLOAT, false, plane.light, size_t(w) * sizeof(float));
            if (!picture) return false;
            if (m_planes.size() == kPlanes) m_planes.erase(m_planes.begin());
            light = m_planes.insert(m_planes.end(), {ready.of, plane.light, std::move(picture)});
        }
        if (!m_between[0] || m_betweenW != w || m_betweenH != h)
        {
            for (Picture& p : m_between) p = Texture(w, h, DXGI_FORMAT_R32G32_FLOAT, true, nullptr, 0);
            if (!m_between[0] || !m_between[1]) return false;
            m_betweenW = w, m_betweenH = h;
        }
        if (!ready.around || ready.w != w || ready.h != h)
        {
            ready.around = Texture(w, h, DXGI_FORMAT_R32G32_FLOAT, true, nullptr, 0);
            if (!ready.around) return false;
            ready.w = w, ready.h = h;
        }
        Constants c{};
        std::copy(std::begin(end), std::end(end), c.now);
        int32_t const box[4] = {plane.width - 1, plane.height - 1, plane.radius, 0};
        if (!Write(m_move.get(), &c, sizeof(c)) || !Write(m_box.get(), box, sizeof(box))) return false;
        Picture const &a = m_between[0], &b = m_between[1];
        Pass(m_start.get(), a.to.get(), w, h, {light->picture.from.get()}, All(w, h));
        Pass(m_across.get(), b.to.get(), w, h, {nullptr, a.from.get()}, All(w, h));
        Pass(m_line.get(), a.to.get(), w, h, {nullptr, b.from.get()}, All(w, h));
        Pass(m_across.get(), b.to.get(), w, h, {nullptr, a.from.get()}, All(w, h));
        Pass(m_down.get(), ready.around.to.get(), w, h, {nullptr, b.from.get()}, All(w, h));
        return true;
    }

    bool SliderPass::Draw(CardMove const& move, SourceRect const& on, uint32_t w, uint32_t h, Picture const& own, Picture const* plain, Picture const& to, PixelRect const& part,
                          Mix const* mix)
    {
        srup_touch_numbers n{};
        bool const moves = !mix || (move.can && !mix->onTop);
        auto const position = [](SliderPositionPtr const& p) { return p ? p->ready.get() : nullptr; };
        if (moves && !m_numbers(position(move.was), position(move.now), move.laid, n)) return false;
        Begin();
        if (n.gamut && !m_gamut)
        {
            m_gamut = Texture(uint32_t(n.gamut_width), uint32_t(n.gamut_height), DXGI_FORMAT_R32_FLOAT, false, n.gamut, size_t(n.gamut_width) * sizeof(float));
            if (!m_gamut) return false;
        }
        // (Both stay where they are: there is room for more than two.)
        m_ready.reserve(kPositions);
        Ready* ends[2] = {moves && move.was ? Of(move.was) : nullptr, moves && move.now ? Of(move.now) : nullptr};
        for (int i = 0; i < 2; ++i)
        {
            srup_touch_plane const& plane = i ? n.now_plane : n.was_plane;
            if (!ends[i] || !plane.light || ends[i]->made) continue;
            if (!Around(*ends[i], i ? n.now : n.was, plane)) return false;
            ends[i]->made = true;
        }
        if (n.back && !ends[0]->back)
        {
            ends[0]->back = Texture(uint32_t(n.back_count), 1, DXGI_FORMAT_R32G32B32A32_FLOAT, false, n.back, size_t(n.back_count) * 4 * sizeof(float));
            if (!ends[0]->back) return false;
        }
        for (Plane& p : m_planes) // the one that is there now keeps the plane's memory
            if (n.now_plane.light && p.light == n.now_plane.light) p.of = move.now;

        Constants c{};
        std::memcpy(c.was, n.was, sizeof(c.was));
        std::memcpy(c.now, n.now, sizeof(c.now));
        std::memcpy(c.steps, n.steps, sizeof(c.steps));
        if (n.steps[6] == 0 && !plain) c.steps[4] = c.steps[5] = 0; // Saturation and Vibrance stay; but a pixel that is taken from `plain` has to get them
        c.steps[6] = plain ? 1.0f : 0.0f;
        auto const place = [&](srup_touch_plane const& p, float* cells, float* last) {
            double const across = on.w / w * p.across, down = on.h / h * p.down;
            cells[0] = float(on.x * p.across - 0.5), cells[1] = float(on.y * p.down - 0.5);
            cells[2] = float(across), cells[3] = float(down);
            last[0] = float(p.width - 1), last[1] = float(p.height - 1);
        };
        if (n.was_plane.light) place(n.was_plane, c.placeWas, c.last);
        if (n.now_plane.light) place(n.now_plane, c.placeNow, c.last + 2);
        c.ends[0] = float(n.back_count - 1);
        if (mix)
        {
            std::copy(mix->now.begin(), mix->now.end(), c.mixNow);
            std::copy(mix->was.begin(), mix->was.end(), c.mixWas);
            c.mixNow[3] = moves ? 1.0f : 0.0f, c.mixWas[3] = mix->onTop ? 1.0f : 0.0f;
        }
        if (!Write(m_move.get(), &c, sizeof(c))) return false;
        auto const around = [](Ready const* r) { return r && r->made ? r->around.from.get() : nullptr; };
        auto const knot = [&](int i) { return mix ? mix->knots[i].from.get() : nullptr; };
        Pass(mix ? m_adjust.get() : m_tile.get(), to.to.get(), w, h,
             {own.from.get(), plain ? plain->from.get() : nullptr, ends[0] ? ends[0]->back.from.get() : nullptr, m_gamut.from.get(), around(ends[0]), around(ends[1]), knot(0), knot(1), knot(2)},
             {part.x, part.y, part.x + part.w, part.y + part.h});
        return true;
    }
}
