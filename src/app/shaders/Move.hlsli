// The sliders of Touch-up on the graphics card (SliderPass.h): the arithmetic of the engine's touch_lanes.inl for one pixel, for feature level 10.0.
// The curve and the gain are calculated, not looked up; only the way back along the curve and the strongest colors come from tables.
#pragma warning(disable : 4000) // (fxc takes what an early return leaves out for a variable that is not set)

struct End {        // one position of the sliders, as srup_touch_numbers has it
    float4 a;       // power, contrast, levels, curved
    float4 b;       // lo, mid, hi, at_lo
    float4 c;       // to_lo, to_mid, to_hi, at_mid
    float4 d;       // at_hi, highlights and shadows in stops, local: one of them is not 0
    float4 e;       // what is added to a* and b*
    float4 f;       // Saturation and Vibrance: gain, more, less
};
cbuffer Move : register(b0) {
    End was, now;
    float4 flags;       // laid, tones, undo, lay
    float4 flags2;      // pale, strong, there is a plain picture
    float4 place_was;   // of the plane that `was` was made from: cells = pixel * zw + xy
    float4 place_now;
    float4 last;        // the last column and row of the one, of the other
    float4 ends;        // the last step of the way back
    float4 mix_now;     // AdjustPs.hlsl: how much of each picture, and whether a slider of Touch-up is moved as well
    float4 mix_was;     // and as the tile's own pixels have it: they are to be changed by the difference then
};
Texture2D<float4> t_back : register(t2);    // srup_touch_numbers.back
Texture2D<float> t_gamut : register(t3);
Texture2D<float2> t_was : register(t4);     // how light it is around: a, b (Around.hlsli)
Texture2D<float2> t_now : register(t5);

static const float kFloor = 0.0005, kMost = 8.0, kDark = 0.0044;

float Fade(float x) { float u = saturate(x); return u * u * (3.0 - 2.0 * u); }
float Lin(float c) { return c > 0.04045 ? pow(max((c + 0.055) / 1.055, 1e-6), 2.4) : c / 12.92; }
float Srgb(float l) { return l > 0.0031308 ? 1.055 * pow(max(l, 1e-6), 1.0 / 2.4) - 0.055 : 12.92 * l; }
float F(float v) { return v > 0.008856 ? pow(max(v, 1e-6), 1.0 / 3.0) : 7.787 * v + 16.0 / 116.0; }
float Finv(float f) { return f > 0.206893 ? f * f * f : (f - 16.0 / 116.0) / 7.787; }
float Lightness(float y) { return 116.0 * F(y) - 16.0; }
float LightOf(float l) { return Finv((l + 16.0) / 116.0); }
float Light(float3 c) { return dot(c, float3(0.212671, 0.715160, 0.072169)); }
float Top(float3 c) { return max(max(c.r, c.g), c.b); }
float Cbrt(float v) { return pow(max(v, 1e-12), 1.0 / 3.0); }

float Levels(End p, float l) {
    float lo = p.b.x, mid = p.b.y, hi = p.b.z, to_lo = p.c.x, to_mid = p.c.y, to_hi = p.c.z;
    float below = lo <= 0 || l <= 0 ? l + (lo <= 0 ? to_lo - lo : 0) : l * (to_lo / lo);
    float above = hi >= 100 || l >= 100 ? l + (hi >= 100 ? to_hi - hi : 0) : 100 - (100 - l) * ((100 - to_hi) / (100 - hi));
    bool dark = l <= mid;
    float a = dark ? lo : mid, w = dark ? mid - lo : hi - mid, u = (l - a) / w, v = 1 - u;
    float inside = (1 + 2 * u) * v * v * (dark ? to_lo : to_mid) + u * v * v * w * (dark ? p.b.w : p.c.w) + u * u * (3 - 2 * u) * (dark ? to_mid : to_hi) -
           u * u * v * w * (dark ? p.c.w : p.d.x);
    return l < lo ? below : l > hi ? above : inside;
}
float Curve(End p, float l) {
    [branch] if (p.a.z != 0) l = Levels(p, l);
    if (p.a.x != 1 && l > 0) {
        float x = l / 100.0;
        l = 100.0 * (x <= 1 ? pow(max(x, 1e-12), p.a.x) : 1 + p.a.x * (x - 1));
    }
    if (p.a.y != 0) {
        float u = (l - 50) / 50, v = abs(u), k = 2 * abs(p.a.y);
        float up = v <= 1 ? v * (1 + k) / (1 + k * v) : 1 + (v - 1) / (1 + k), down = v <= 1 ? v / (1 + k - k * v) : 1 + (v - 1) * (1 + k);
        l = 50 + 50 * (u < 0 ? -1 : 1) * (p.a.y > 0 ? up : down);
    }
    return l;
}
float Gain(End p, float around) {
    float l = clamp(around, 0, 100);
    return exp2(p.d.y * Fade((l - 50) / 40) + p.d.z * Fade((60 - l) / 50));
}
float2 Cells(Texture2D<float2> t, float2 at, float2 end) {  // linear between the middles of the cells
    float2 held = clamp(at, 0, end);
    int2 i = int2(held), j = min(i + 1, int2(end));
    float2 p = held - i;
    return lerp(lerp(t.Load(int3(i, 0)), t.Load(int3(j.x, i.y, 0)), p.x), lerp(t.Load(int3(i.x, j.y, 0)), t.Load(int3(j, 0)), p.x), p.y);
}
float2 Back(float light) {
    float at = min(sqrt(max(light, 0)) * 1024.0, ends.x);
    int i = int(at);
    float4 b = t_back.Load(int3(i, 0, 0));
    return b.xz + (at - i) * b.yw;
}

struct Lab {
    float f, a, b;
};
Lab LabOf(float3 c, float y) {
    Lab p;
    p.f = F(y);
    p.a = 500 * (F(dot(c, float3(0.412453, 0.357580, 0.180423) / 0.95047)) - p.f);
    p.b = 200 * (p.f - F(dot(c, float3(0.019334, 0.119193, 0.950227) / 1.08883)));
    return p;
}
float3 RgbOf(Lab p, float y) {
    if (abs(p.a) < 0.01 && abs(p.b) < 0.01) return y;
    float x = 0.95047 * Finv(p.f + p.a / 500), z = 1.08883 * Finv(p.f - p.b / 200);
    return float3(3.240481343 * x - 1.537151516 * y - 0.498536326 * z, -0.969254950 * x + 1.875990001 * y + 0.041555927 * z,
                  0.055646639 * x - 0.204041338 * y + 1.057311070 * z);
}
float Share(Lab p) {
    float l = 116 * p.f - 16;
    return Fade(l / 20) * Fade((100 - l) / 20);
}

// Saturation and Vibrance.
struct Chroma {
    float l, chroma, more, dark, ca, cb;
};
Chroma ChromaOf(End s, Lab p) {
    Chroma c;
    c.l = 116 * p.f - 16, c.chroma = sqrt(p.a * p.a + p.b * p.b);
    float one = 1 / max(c.chroma, 1e-6);
    c.ca = p.a * one, c.cb = p.b * one;
    const float none = 0.70710678;
    c.more = s.f.y > 0 ? s.f.y * (1 - 0.5 * Fade((c.ca * 0.57357644 + c.cb * 0.81915204 - none) / (1 - none))) : 0;
    c.dark = Fade(c.l / 12);
    return c;
}
float Asked(End s, Chroma p, float c, out float falls) {
    float k = s.f.x, to = c * k;
    falls = 0;
    if (s.f.y > 0) {
        float v = to * to / 900 + 1;
        k *= 1 + p.more / v, falls = 2 * (v - 1) * p.more / (v * (v + p.more));
    }
    if (s.f.z > 0) {
        float v = to * to / 1600, left = 1 + (1 - s.f.z) * v;
        k = k * left / (1 + v), falls = 2 * s.f.z * v / ((1 + v) * left);
    }
    return k;
}
float GamutEnd(Chroma p) {
    float j = clamp(p.l, 0, 100) * 4, u = p.cb / max(abs(p.ca) + abs(p.cb), 1e-6);
    float turn = (p.ca < 0 ? 2 - u : p.cb < 0 ? 4 + u : u) * 128;
    int j0 = int(min(j, 399)), i0 = int(min(turn, 511));
    float up = lerp(t_gamut.Load(int3(i0, j0, 0)), t_gamut.Load(int3(i0 + 1, j0, 0)), turn - i0);
    float down = lerp(t_gamut.Load(int3(i0, j0 + 1, 0)), t_gamut.Load(int3(i0 + 1, j0 + 1, 0)), turn - i0);
    return p.l > 0 && p.l < 100 ? lerp(up, down, j - j0) : 0;
}
float Stronger(End s, Lab lab) {
    Chroma p = ChromaOf(s, lab);
    float falls, k = Asked(s, p, p.chroma, falls);
    if (k > 1) {
        float held = 1 + p.dark * (k - 1), x = min(p.chroma / max(GamutEnd(p), 1e-3), 1), cube = x * x * x;
        k = 1 / Cbrt(cube + (1 - cube) / (held * held * held));
    }
    return p.chroma < 0.01 ? min(s.f.x, 1) : k;
}
float Weaker(End s, Lab lab, out float apart) {
    const float least = 0.05;
    Chroma p = ChromaOf(s, lab);
    float c = p.chroma, by = 1, cube = 1;
    if (s.f.x * (1 + s.f.y) > 1) {
        float x = min(p.chroma / max(GamutEnd(p), 1e-3), 1);
        cube = x * x * x;
    }
    apart = 1;
    [unroll] for (int i = 0; i < 2; ++i) {
        float falls, k = max(Asked(s, p, c, falls), least);
        bool up = k > 1;
        float held = 1 + p.dark * (k - 1), own = held * held * held * (1 - cube), all = own + cube;
        float to = p.chroma * (up ? 1 / Cbrt(all) : 1 / k), rest = 1 - falls * (up ? own / all * p.dark * k / held : 1);
        apart = (up ? 1 + (held * held * held - 1) * cube / all : 1) / rest;
        c = max(c + (to - c) / rest, 0.25 * c);
    }
    by = p.chroma < 0.01 ? 1 / (s.f.x < least ? least : min(s.f.x, 1)) : c / max(p.chroma, 1e-6);
    apart *= by;
    return by;
}
void Color(inout Lab p) {
    [branch] if (flags2.y != 0) {
        float by = Stronger(now, p);
        p.a *= by, p.b *= by;
    }
    [branch] if (flags.w != 0) {
        float share = Share(p);
        p.a += share * now.e.x, p.b += share * now.e.y;
    }
}

float Forward(float light, float seen_y, float2 at) {
    if (now.a.w != 0 || now.d.w != 0) light = min(light, 1);  // a picture can be brighter than the photo's white: there the processor's table ends
    float to = light, l = Lightness(light);
    [branch] if (now.a.w != 0) l = Curve(now, l), to = LightOf(l);
    [branch] if (now.d.w != 0) {
        float own = flags2.z != 0 ? Lightness(seen_y) : Lightness(light);  // of the photo
        if (flags2.z != 0) l = Curve(now, own);
        float2 ab = Cells(t_now, at, last.zw);
        to *= Gain(now, ab.x * l + ab.y);
    }
    return to;
}

// Linear light in and out. `seen`: the same pixel without any sliders (flags2.z).
float3 Moved(float3 c, float3 seen, float2 at_was, float2 at_now) {
    bool laid = flags.x != 0, tones = flags.y != 0, undo = flags.z != 0, lay = flags.w != 0, pale = flags2.x != 0, plain = flags2.z != 0;
    bool off = undo || pale, on = lay || flags2.y != 0, curved = was.a.w != 0, local = was.d.w != 0;
    float y = Light(c), faint = 0, lost = 0, seen_y = plain ? Light(seen) : 0;
    [branch] if (plain && (curved || local || undo)) {
        lost = Fade((Top(c) - 0.93) / 0.07);
        if (undo || laid) lost = max(lost, Fade(1 - min(min(c.r, c.g), c.b) / 0.0009));
    }
    Lab lab = (Lab)0;
    [branch] if (laid || off || !tones) {
        lab = LabOf(c, y);
        [branch] if (undo) {
            float share = Share(lab);
            lab.a -= share * was.e.x, lab.b -= share * was.e.y;
        }
        [branch] if (pale) {
            float apart, by = Weaker(was, lab, apart);
            if (plain) faint = Fade((apart - 2) / 3);
            else by = min(by, 4);
            lab.a *= by, lab.b *= by;
        }
        if (!tones && max(lost, faint) <= 0) {
            if (on) Color(lab);
            return RgbOf(lab, y);
        }
        if (!laid && off) c = RgbOf(lab, y);
    }
    float before = y, apart = 1;
    [branch] if (local) {
        float2 ab = Cells(t_was, at_was, last.xy);
        float by = 1;
        if (plain) by = Gain(was, ab.x * Curve(was, Lightness(seen_y)) + ab.y);
        else
            for (int k = 0; k < 4; ++k) by = 0.5 * (by + Gain(was, ab.x * Lightness(y / by) + ab.y));
        before /= by, apart = sqrt(1 / by);
    }
    [branch] if (curved) {
        float2 b = Back(before);
        before = b.x, apart *= b.y;
    }
    if (plain) lost = max(lost, Fade((apart - 2) / 3));
    bool some = plain && lost > 0, paler = plain && faint > 0;
    if (some && laid) before += lost * (seen_y - before);
    [branch] if (laid) {
        float after = Forward(before, seen_y, at_now);
        if (some || paler) {
            Lab s = LabOf(seen, seen_y);
            float share = max(lost, faint);
            lab.a += share * (s.a - lab.a), lab.b += share * (s.b - lab.b);
        }
        lab.f = F(after);
        if (on) Color(lab);
        return RgbOf(lab, after);
    }
    float back = (max(y, 0) + kFloor) / (max(before, 0) + kFloor);
    if (back > kMost) {
        float k = kMost / kDark, half_ = 0.5 * k * before;
        back = min(back, clamp(half_ + sqrt(half_ * half_ + k * max(Top(c) - y, 0)), kMost, 4 * kMost));
    }
    if (some || paler) {
        c = before + (c - y) / back;
        if (paler) c = lerp(c, before + (seen - seen_y) * min((max(before, 0) + kFloor) / (max(seen_y, 0) + kFloor), 4), faint);
        if (some) c = lerp(c, seen, lost);
        y = before = Light(c);
        back = 1;
    }
    bool flat_ = c.r == c.g && c.g == c.b;
    float after = Forward(before, seen_y, at_now);
    float by = (max(after, 0) + kFloor) / (max(before, 0) + kFloor);
    if (by > kMost) by = min(by, kMost * clamp((before + (Top(c) - y) / back) / kDark, 1, 4));
    c = flat_ ? after : after + (c - y) * (by / back);
    if (on) {
        Lab p = LabOf(c, after);
        Color(p);
        c = RgbOf(p, after);
    }
    return c;
}

// From a pixel of a tile to one: premultiplied sRGB, cut to a byte as TouchLive.cpp does it (1/64 early).
float4 Pixel(float4 px, float3 seen, float2 at) {
    if (px.a <= 0) return 0;
    float3 s = min(px.rgb / px.a, 1);
    float3 c = Moved(float3(Lin(s.r), Lin(s.g), Lin(s.b)), seen, at * place_was.zw + place_was.xy, at * place_now.zw + place_now.xy);
    s = saturate(float3(Srgb(c.r), Srgb(c.g), Srgb(c.b)));
    return float4(min(floor(s * px.a * 255 + 1.0 / 64), px.a * 255) / 255, px.a);
}
