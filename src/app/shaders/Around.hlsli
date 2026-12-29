// How light it is around each place, for Highlights and Shadows (the engine's touch_surroundings): the photo's reduced plane after the curve, smoothed
// but not across clear edges, a guided filter with itself. Five passes: AroundStart, Across, Line, Across, Down.
#include "Move.hlsli"
Texture2D<float2> t_in : register(t1);
cbuffer Box : register(b1) { int4 box; };  // the last column and row, the radius

float2 Mean(int2 at, int2 step, int end, int here) {
    int a = max(-box.z, -here), b = min(box.z, end - here);
    float2 sum = 0;
    [loop] for (int k = a; k <= b; ++k) sum += t_in.Load(int3(at + k * step, 0));
    return sum / (b - a + 1);
}
float2 Down(float4 at) { return Mean(int2(at.xy), int2(0, 1), box.y, int(at.y)); }
