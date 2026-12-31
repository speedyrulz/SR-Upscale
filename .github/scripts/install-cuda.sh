#!/usr/bin/env bash
# The parts of the CUDA Toolkit that the engine build needs, on Linux, into one folder laid out like a toolkit
# installation: install-cuda.ps1 for Windows says which and why. No package manager and no root.
#
# The archive list (redistrib_<version>.json) is checked against a pinned SHA-256, and every archive against the
# SHA-256 that the list gives for it, so the toolkit is exactly the pinned release.
#
# Usage: install-cuda.sh <version> <SHA-256 of the list> <folder>     (needs curl, python3 and xz)
# Afterwards <folder>/bin/nvcc is the compiler; the build is pointed at it with CUDACXX and CUDAToolkit_ROOT.
set -euo pipefail

version=$1 manifest_sha256=$2 destination=$3
base=https://developer.download.nvidia.com/compute/cuda/redist

if [ -x "$destination/bin/nvcc" ]; then
    echo "CUDA $version is already in $destination"
    exit 0
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fetch() { curl --fail --silent --show-error --location --retry 3 --output "$2" "$1"; }

fetch "$base/redistrib_$version.json" "$work/list.json"
echo "$manifest_sha256  $work/list.json" | sha256sum --check --quiet
# "path sha256" of each part
python3 -I - "$work/list.json" > "$work/parts" <<'PY'
import json, sys
parts = json.load(open(sys.argv[1], encoding="utf-8"))
for name in ("cuda_nvcc", "cuda_crt", "libnvvm", "cuda_cudart", "cccl", "libcurand"):
    archive = parts[name]["linux-x86_64"]
    print(archive["relative_path"], archive["sha256"])
PY
# Unpacked beside the destination and moved there at the end: a folder that is there is whole.
mkdir -p "$(dirname "$destination")"
new=$(mktemp -d "$destination.XXXXXX")
trap 'rm -rf "$work" "$new"' EXIT
while read -r path sha256; do
    echo "$path"
    fetch "$base/$path" "$work/part.tar.xz"
    echo "$sha256  $work/part.tar.xz" | sha256sum --check --quiet
    # each archive holds one top folder with bin, include, lib and so on
    tar --extract --xz --file "$work/part.tar.xz" --directory "$new" --strip-components=1
done < "$work/parts"
[ -e "$new/lib64" ] || ln -s lib "$new/lib64"  # where nvcc has the linker look
chmod 755 "$new"
mv -T "$new" "$destination"
"$destination/bin/nvcc" --version
