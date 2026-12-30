#include "Around.hlsli"
float2 main(float4 at : SV_Position) : SV_Target { return Down(at); }
