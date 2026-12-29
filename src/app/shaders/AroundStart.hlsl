#include "Around.hlsli"
Texture2D<float> t_light : register(t0);
float2 main(float4 at : SV_Position) : SV_Target {
    float q = Curve(now, t_light.Load(int3(at.xy, 0)));
    return float2(q, q * q);
}
