// A tile of the viewer with a slider of the options pane elsewhere: a mixture of pictures made with it at two or three places (Knots.h), then the sliders of Touch-up.
#include "Move.hlsli"
Texture2D<float4> t_px : register(t0);    // its own pixels, if strokes lie over them
Texture2D<float4> t_plain : register(t1); // the same without any sliders, linear light
Texture2D<float4> t_first : register(t6);
Texture2D<float4> t_second : register(t7);
Texture2D<float4> t_third : register(t8);
float3 Mixed(int3 i, float3 w) {
    float3 sum = t_first.Load(i).rgb * w.x + t_second.Load(i).rgb * w.y + t_third.Load(i).rgb * w.z;
    return saturate(sum * 1.5 - 0.25 * (w.x + w.y + w.z)); // PackKnot
}
float4 main(float4 at : SV_Position) : SV_Target {
    int3 i = int3(at.xy, 0);
    float3 c = Mixed(i, mix_now.xyz);
    [branch] if (mix_was.w != 0) {
        float4 px = t_px.Load(i);
        return float4(min(floor(max(px.rgb + px.a * (c - Mixed(i, mix_was.xyz)), 0) * 255 + 0.5), px.a * 255) / 255, px.a);
    }
    float a = t_first.Load(i).a;
    float4 px = float4(min(floor(c * a * 255 + 1.0 / 64), a * 255) / 255, a); // cut to a byte, as the processor's are
    [branch] if (mix_now.w != 0) return Pixel(px, flags2.z != 0 ? t_plain.Load(i).rgb : 0, at.xy);
    return px;
}
