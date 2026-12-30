// Resource names of the viewer's cursors (SRUpscale.rc), as InputDesktopNamedResourceCursor takes them.
#pragma once

#define IDC_SRUP_HAND_OPEN HANDOPEN
#define IDC_SRUP_HAND_CLOSED HANDCLOSED
#define IDC_SRUP_ZOOM_IN ZOOMIN
#define IDC_SRUP_CROSS TOOLCROSS
#define IDC_SRUP_PICK TOOLPICK
#define SRUP_WIDEN2(x) L##x
#define SRUP_WIDEN(x) SRUP_WIDEN2(#x)
