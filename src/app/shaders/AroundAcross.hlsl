#include "Around.hlsli"
float2 main(float4 at : SV_Position) : SV_Target { return Mean(int2(at.xy), int2(1, 0), box.x, int(at.x)); }
