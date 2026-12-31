#!/usr/bin/env bash
# Linux: fetches the FFmpeg that the video module is built with and ships: the package of fetch-ffmpeg.ps1 (which says where
# it comes from and where its source is), as built for Linux x64. Checked against its SHA-256; a GPL or nonfree build, or one
# without an encoder that the module needs, is refused (its filter, bwdif, is looked for by tests/unit/test_video_job.cpp). Nothing in the package is run.
#
# Usage: fetch-ffmpeg.sh [folder]   (default: build/ffmpeg-linux)
# Afterwards <folder>/include and <folder>/lib (the shared libraries) exist, and <folder>/PACKAGE.txt says what they are.
# CMake finds the folder as SRUP_FFMPEG_DIR (cmake/ffmpeg.cmake).
set -euo pipefail

url=https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-11-30-12-45/ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-shared-8.1.tar.xz
sha256=179ac9ed630bb93420b17fd21a4c790cf32e10e6a171ea40decff096d103f727
here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dest=${1:-$here/build/ffmpeg-linux}

if grep -qs "$sha256" "$dest/PACKAGE.txt"; then
    echo "FFmpeg is already in $dest"
    exit 0
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
echo "Downloading $url"
curl -fsSL --retry 3 -o "$work/package.tar.xz" "$url"
echo "$sha256  $work/package.tar.xz" | sha256sum -c --quiet
mkdir "$work/unpacked"
tar -xJf "$work/package.tar.xz" -C "$work/unpacked" --strip-components=1

# the configure line, a text inside the library
avcodec=$(readlink -f "$work/unpacked/lib/libavcodec.so")
configure=$(LC_ALL=C grep -aoE -m1 -e '--prefix=[ -~]+' "$avcodec" | head -n 1)
[ -n "$configure" ] || { echo "no configure line found in $avcodec" >&2; exit 1; }
for bad in --enable-gpl --enable-nonfree; do
    case " $configure " in *" $bad "*) echo "the package was configured with $bad" >&2; exit 1 ;; esac
done
for name in h264_nvenc hevc_nvenc; do  # (a name may be the end of a longer text: linkers keep such texts once)
    LC_ALL=C grep -aqP "$name\\x00" "$avcodec" || { echo "the package has no $name encoder" >&2; exit 1; }
done
licence=LGPL-2.1-or-later
case " $configure " in *" --enable-version3 "*) licence=LGPL-3.0-or-later ;; esac

rm -rf "$work/out"
mkdir -p "$work/out/lib"
cp -r "$work/unpacked/include" "$work/out/include"
cp "$work/unpacked/LICENSE.txt" "$work/out/FFMPEG-LICENSE.txt"
# each library once, under the name that programs ask for (libavcodec.so.62)
for lib in avutil swresample swscale avcodec avformat avfilter; do
    file=$(readlink -f "$work/unpacked/lib/lib$lib.so")
    cp "$file" "$work/out/lib/$(basename "$file" | cut -d. -f1-3)"
done
{
    echo "url: $url"
    echo "sha256: $sha256"
    echo "source: https://github.com/FFmpeg/FFmpeg/tree/945159fc5ba05803b630b64bfe62ace6d50b85ad"
    echo "build scripts: https://github.com/BtbN/FFmpeg-Builds/tree/autobuild-2026-11-30-12-45"
    echo "licence: $licence"
    echo "configure: $configure"
} > "$work/out/PACKAGE.txt"
if [ -e "$dest" ] && [ ! -e "$dest/PACKAGE.txt" ]; then
    echo "$dest is there already and is no FFmpeg of this script's" >&2
    exit 1
fi
rm -rf "$dest"
mkdir -p "$(dirname "$dest")"
mv "$work/out" "$dest"
echo "FFmpeg unpacked into $dest ($licence)"
