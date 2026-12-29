// A tile of the viewer with other sliders.
#include "Move.hlsli"
Texture2D<float4> t_px : register(t0);    // its own pixels
Texture2D<float4> t_plain : register(t1); // the same without any sliders, linear light
float4 main(float4 at : SV_Position) : SV_Target {
    int3 i = int3(at.xy, 0);
    return Pixel(t_px.Load(i), flags2.z != 0 ? t_plain.Load(i).rgb : 0, at.xy);
}
