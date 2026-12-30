#include "Around.hlsli"
float2 main(float4 at : SV_Position) : SV_Target {
    float2 m = Down(at);
    float variance = max(0, m.y - m.x * m.x), a = variance / (variance + 20);
    return float2(a, m.x - a * m.x);
}
