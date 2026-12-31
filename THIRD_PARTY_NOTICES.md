# Third-party notices

This project includes or is built from the third-party software listed below. Each component keeps its own licence; the full texts follow. The pinned sources live as git submodules under `third_party/`; files copied from them and modified live under `src/engine/vendor/` and keep their original headers together with a line stating what was changed.

## CUTLASS

Source: https://github.com/NVIDIA/cutlass (submodule `third_party/cutlass`). Used for every matrix multiply of the engine (the linear layers and the VAE's attention), for the BF16 implicit-GEMM convolution kernels of the VAE, for the memory-efficient attention kernel (`examples/41_fused_multi_head_attention`, compiled unmodified from the submodule) and through FlashAttention and comfy-kitchen. Only the C++ template library and that example are used; the `python/CuTeDSL` directory, which is under a separate NVIDIA licence, is not used.

```
Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
this list of conditions and the following disclaimer in the documentation
and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

```

## FlashAttention

Source: https://github.com/Dao-AILab/flash-attention, version 2.7.4 (submodule `third_party/flash-attention`). The forward attention kernels are compiled from its headers; `src/engine/vendor/flash2_fwd_hdim128_bf16.cu` is adapted from its launch template. The AUTHORS file names: Tri Dao.

```
BSD 3-Clause License

Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## comfy-kitchen

Source: https://github.com/Comfy-Org/comfy-kitchen, version 0.2.44 (submodule `third_party/comfy-kitchen`). Its CUDA compatibility headers and INT8 kernels are compiled into this program. It is licensed under the Apache License, Version 2.0; its NOTICE file is reproduced in full below, followed by the licence text.

### comfy-kitchen NOTICE

```
ComfyKitchen

Copyright (c) 2025 Comfy Org. All rights reserved.

This product includes software developed at NVIDIA CORPORATION.

================================================================================

This software uses the following third-party libraries:

--------------------------------------------------------------------------------
NVIDIA CUDA Runtime (cudart)
--------------------------------------------------------------------------------
Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
License: NVIDIA CUDA Toolkit End User License Agreement (EULA)
Website: https://developer.nvidia.com/cuda-toolkit

This software statically links and redistributes the NVIDIA CUDA Runtime library
(cudart_static) in accordance with the NVIDIA CUDA Toolkit EULA. The full license
is available at: https://docs.nvidia.com/cuda/eula/index.html

NVIDIA permits redistribution of the CUDA runtime libraries as part of applications
that use the CUDA toolkit, provided that proper attribution is included.

--------------------------------------------------------------------------------
PyTorch
--------------------------------------------------------------------------------
Copyright (c) 2016-present, Meta Platforms, Inc. and PyTorch contributors
License: BSD-3-Clause
Website: https://pytorch.org/

PyTorch is used as a runtime dependency for tensor operations.

--------------------------------------------------------------------------------
nanobind
--------------------------------------------------------------------------------
Copyright (c) 2022 Wenzel Jakob <wenzel.jakob@epfl.ch>
License: BSD-3-Clause
Website: https://github.com/wjakob/nanobind

nanobind is used at build time to create Python bindings for C++/CUDA code.

--------------------------------------------------------------------------------
FlashAttention
--------------------------------------------------------------------------------
Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
License: BSD-3-Clause
Website: https://github.com/Dao-AILab/flash-attention

The fixed-cache decode kernel uses FlashAttention 2.7.4.

--------------------------------------------------------------------------------
PyTorch AO (torchao)
--------------------------------------------------------------------------------
Copyright (c) Meta Platforms, Inc. and affiliates.
License: BSD-3-Clause
Website: https://github.com/pytorch/ao

Portions of the following files are derived from PyTorch AO:

- comfy_kitchen/backends/eager/quantization.py
  Source: https://github.com/pytorch/ao/blob/main/torchao/prototype/mx_formats/nvfp4_tensor.py

- comfy_kitchen/float_utils.py (_f32_to_floatx_unpacked, _floatx_unpacked_to_f32)
  Source: https://github.com/pytorch/ao/blob/main/torchao/prototype/mx_formats/custom_cast.py

BSD 3-Clause License:

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

--------------------------------------------------------------------------------
SageAttention
--------------------------------------------------------------------------------
Copyright (c) 2024 by SageAttention team.
License: Apache-2.0
Website: https://github.com/thu-ml/SageAttention

Portions of the CUDA attention and quantization kernels under
comfy_kitchen/backends/cuda/sage_attention/ are derived from SageAttention
commit d1a57a546c3d395b1ffcbeecc66d81db76f3b4b5.

================================================================================

For full license texts of these dependencies, please refer to their respective
project repositories or installation directories.
```

### Apache License, Version 2.0

```

                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Support. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright (c) 2025 Comfy Org. All rights reserved.

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

## libwebp

Source: https://github.com/webmproject/libwebp (submodule `third_party/libwebp`, release v1.6.0). Used to write lossless WebP results, and by the application to pack pictures for a rented machine; built from the submodule unmodified and linked statically into the engine (`srupengine.dll` and `srupscale-cli.exe`) and the application (`SRUpscale.App.exe`).

```
Copyright (c) 2010, Google Inc. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

  * Redistributions of source code must retain the above copyright
    notice, this list of conditions and the following disclaimer.

  * Redistributions in binary form must reproduce the above copyright
    notice, this list of conditions and the following disclaimer in
    the documentation and/or other materials provided with the
    distribution.

  * Neither the name of Google nor the names of its contributors may
    be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### libwebp PATENTS

```
Additional IP Rights Grant (Patents)
------------------------------------

"These implementations" means the copyrightable works that implement the WebM
codecs distributed by Google as part of the WebM Project.

Google hereby grants to you a perpetual, worldwide, non-exclusive, no-charge,
royalty-free, irrevocable (except as stated in this section) patent license to
make, have made, use, offer to sell, sell, import, transfer, and otherwise
run, modify and propagate the contents of these implementations of WebM, where
such license applies only to those patent claims, both currently owned by
Google and acquired in the future, licensable by Google that are necessarily
infringed by these implementations of WebM. This grant does not include claims
that would be infringed only as a consequence of further modification of these
implementations. If you or your agent or exclusive licensee institute or order
or agree to the institution of patent litigation or any other patent
enforcement activity against any entity (including a cross-claim or
counterclaim in a lawsuit) alleging that any of these implementations of WebM
or any code incorporated within any of these implementations of WebM
constitute direct or contributory patent infringement, or inducement of
patent infringement, then any patent rights granted to you under this License
for these implementations of WebM shall terminate as of the date such
litigation is filed.
```

## libjpeg-turbo

Source: https://github.com/libjpeg-turbo/libjpeg-turbo (submodule `third_party/libjpeg-turbo`, release 3.2.2). Used for the results that a rented machine sends as JPEG; its libjpeg library is built from the submodule unmodified, without the TurboJPEG library, the programs and the SIMD code, and linked statically into the application (`SRUpscale.App.exe`) and the worker (`srup-worker`).

This software is based in part on the work of the Independent JPEG Group.

From its `README.ijg`:

```
In legalese:

The authors make NO WARRANTY or representation, either express or implied,
with respect to this software, its quality, accuracy, merchantability, or
fitness for a particular purpose.  This software is provided "AS IS", and you,
its user, assume the entire risk as to its quality and accuracy.

This software is copyright (C) 1991-2020, Thomas G. Lane, Guido Vollbeding.
All Rights Reserved except as specified below.

Permission is hereby granted to use, copy, modify, and distribute this
software (or portions thereof) for any purpose, without fee, subject to these
conditions:
(1) If any part of the source code for this software is distributed, then this
README file must be included, with this copyright and no-warranty notice
unaltered; and any additions, deletions, or changes to the original files
must be clearly indicated in accompanying documentation.
(2) If only executable code is distributed, then the accompanying
documentation must state that "this software is based in part on the work of
the Independent JPEG Group".
(3) Permission for use of this software is granted only if the user accepts
full responsibility for any undesirable consequences; the authors accept
NO LIABILITY for damages of any kind.

These conditions apply to any software derived from or based on the IJG code,
not just to the unmodified library.  If you use our work, you ought to
acknowledge us.

Permission is NOT granted for the use of any IJG author's name or company name
in advertising or publicity relating to this software or products derived from
it.  This software may be referred to only as "the Independent JPEG Group's
software".

We specifically permit and encourage the use of this software as the basis of
commercial products, provided that all warranty or liability claims are
assumed by the product vendor.
```

## FFmpeg

Source: https://ffmpeg.org ; the code these files were built from is https://github.com/FFmpeg/FFmpeg/tree/945159fc5ba05803b630b64bfe62ace6d50b85ad (n8.1.3-1018-g945159fc5b, release branch 8.1). Used by the video functions only: reading a video (demuxing, decoding, deinterlacing), encoding the result with the NVIDIA or the Windows encoder, and writing MP4 and MKV files. SR Upscale does not compile any FFmpeg source into its own programs: it links FFmpeg dynamically and ships it unmodified, as `avcodec-62.dll`, `avfilter-11.dll`, `avformat-62.dll`, `avutil-60.dll`, `swresample-6.dll` and `swscale-9.dll` in `res\`. They are loaded when the first video is opened.

The DLLs come from the prebuilt package `ffmpeg-n8.1.3-1018-g945159fc5b-win64-lgpl-shared-8.1.zip` (SHA-256 `ee25bbe9f737686b2184ff119cada3f3db3371e73d9a5839c63feaee84537d4e`) of https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2026-11-30-12-45 , made with the build scripts at https://github.com/BtbN/FFmpeg-Builds/tree/autobuild-2026-11-30-12-45 . `cmake/fetch-ffmpeg.ps1` downloads the package and checks that SHA-256. It is the LGPL variant: configured with `--enable-version3` and without `--enable-gpl` or `--enable-nonfree`, so FFmpeg here is under the GNU Lesser General Public License, version 3 or later. Its text is shipped as `licenses\FFmpeg-LICENSE.txt`; it builds on the GNU General Public License, version 3: https://www.gnu.org/licenses/gpl-3.0.txt .

The command-line program for Linux comes with the same FFmpeg, built for Linux: `libavcodec.so.62`, `libavfilter.so.11`, `libavformat.so.62`, `libavutil.so.60`, `libswresample.so.6` and `libswscale.so.9` in `lib`, unmodified, from `ffmpeg-n8.1.3-1018-g945159fc5b-linux64-lgpl-shared-8.1.tar.xz` (SHA-256 `179ac9ed630bb93420b17fd21a4c790cf32e10e6a171ea40decff096d103f727`) of the same release. `cmake/fetch-ffmpeg.sh` downloads it. What is said here about the DLLs holds for these files too; the licence is beside them as `FFMPEG-LICENSE.txt`.

You may replace these DLLs with your own build of the same FFmpeg library versions (the same file names): SR Upscale uses FFmpeg's public interface only.

The package's maker compiled further libraries into these DLLs, each under its own licence: iconv, zlib, libxml2, libvmaf, HarfBuzz, FreeType, FriBidi, the Vulkan and OpenCL headers, shaderc, dav1d, libvorbis, rav1e, librsvg, liblzma, the LCEVC decoder, AMF, libaom, nv-codec-headers, Game Music Emu, Kvazaar, aribb24, libaribcaption, libass, libbluray, libjxl, LAME, Opus, libplacebo, librist, libssh, Theora, libvpx, libwebp, ZeroMQ, libvpl, OpenAPV, OpenCORE AMR, OpenH264, OpenJPEG, libopenmpt, SDL2, Snappy, the SoX resampler, SRT, SVT-AV1, TwoLAME, uavs3d, VA-API, VVenC and zimg. Their versions, sources and build recipes are in the build scripts named above. An FFmpeg built for SR Upscale alone, without them, is planned.

## libpng, zlib, libjpeg-turbo, libtiff and LittleCMS (Linux)

The command-line program for Linux reads and writes picture files with the libraries of these names that are installed on the system. It links them dynamically and does not come with them. The Windows programs do not use them.

## NVIDIA CUDA Runtime

This program statically links the NVIDIA CUDA Runtime library (cudart_static). Copyright (c) NVIDIA CORPORATION & AFFILIATES. All rights reserved. This library is redistributed under the terms of the NVIDIA CUDA Toolkit End User License Agreement: https://docs.nvidia.com/cuda/eula/index.html

## Colour-restoration models

The colour-restoration models in `res\color` are used by Restore colors in the desktop application and, in builds with the earlier color methods, by `srupscale-cli color`. Faded prints (`faded-prints-1.safetensors`) was trained partly on photographs by Aurel Manea, from the Aurel Manea archive, whose terms allow free use except selling; so were the three looks fine-tuned from it (`kodachrome-1`, `print-film-1` and `stock-photo-1`). Faded prints 2 (`faded-prints-2.safetensors`) uses none of his photographs.

The models' weights contain no pictures.

## DDColor (colourisation models)

Source: https://github.com/piddnad/DDColor (commit 2adb63f), "DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders", Xiaoyang Kang, Tao Yang, Wenqi Ouyang, Peiran Ren, Lingzhi Li and Xuansong Xie, ICCV 2023. Copyright the DDColor authors; licensed under the Apache License, Version 2.0 (the text is reproduced in full under comfy-kitchen above).

The colouriser of `srupscale-cli colorize` and of the engine's colourisation interface (`src/engine/colorize.*`) is a new implementation, in C++ and CUDA, of DDColor's network architecture (ConvNeXt-L encoder, U-Net pixel decoder, multi-scale colour decoder); no DDColor source code is included. Its colour models are DDColor's released weights (the "artistic" and the ModelScope weights), changed by converting them to safetensors, folding their spectral normalisations into plain weights and storing the matrices in BF16; models fine-tuned from them by this project carry the same notice. The weights contain no pictures. No colorizer weights ship with the release for now; the notice covers the implementation and any weights used with it.

## MediaPipe (the network that finds skin)

Source: https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter , the model "SelfieMulticlass (256 x 256)" (`selfie_multiclass_256x256.tflite`, SHA-256 `c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0`). Copyright Google LLC; licensed under the Apache License, Version 2.0 (the text is reproduced in full under comfy-kitchen above).

`res\skin\skin-1.safetensors` holds this model's weights for Skin tones in the desktop application, changed by converting them to safetensors, folding its fixed linear steps into the convolutions beside them and storing the numbers in half precision. The code that runs it (`src/engine/skin_finder*`) is a new implementation in C++ and CUDA; no MediaPipe source code is included. The weights contain no pictures.

## YuNet (the network that finds faces)

Source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet , the file `face_detection_yunet_2026may.onnx` (SHA-256 `ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0`), "YuNet: A Tiny Millisecond-level Face Detector", Wei Wu, Hanyang Peng and Shiqi Yu, Machine Intelligence Research, 2023. Licensed under the MIT License:

```
MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`res\faces\faces-1.safetensors` holds this model's weights for Small face fix in the desktop application and the command-line tool, changed by converting them to safetensors with other names, putting its three answers together and leaving out the one for eyes, nose and mouth. The code that runs it (`src/app/FaceFinder*`, `src/app/FaceLanes*`) is a new implementation in C++; no source code of YuNet or OpenCV is included. The weights contain no pictures.

## SAM 2.1 (the network that finds an object)

Source: https://github.com/facebookresearch/sam2 , the model "SAM 2.1 (Segment Anything Model 2.1), Hiera tiny", "SAM 2: Segment Anything in Images and Videos", Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma, Haitham Khedr, Roman Rädle, Chloe Rolland, Laura Gustafson, Eric Mintun, Junting Pan, Kalyan Vasudev Alwala, Nicolas Carion, Chao-Yuan Wu, Ross Girshick, Piotr Dollár and Christoph Feichtenhofer, arXiv 2408.00714, 2024. Copyright (c) Meta Platforms, Inc. and affiliates; licensed under the Apache License, Version 2.0 (the text is reproduced in full under comfy-kitchen above).

`res\selection\selection-1.safetensors` holds this model's weights for Touch-up in the desktop application, where it finds the object under a click of Fill or a stroke (made from the `model.safetensors` of the model's Hugging Face page, SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`), changed by converting them to safetensors with other names, folding fixed linear steps into the weights beside them, storing the matrices in half precision and leaving out the parts for video. The code that runs it (`src/engine/selection_net*`) is a new implementation in C++ and CUDA; no SAM 2 source code is included. The weights contain no pictures.

## Sky-Segmentation-and-Post-processing (the network that finds the sky)

Source: https://github.com/xiongzhu666/Sky-Segmentation-and-Post-processing , the model `skysegsmall_sim-opt-fp16` (`skysegsmall_sim-opt-fp16.bin`, SHA-256 `ff1e18f71dc0a0cf8a56b634c59f68d296deffd015cbed27a6d5e302f991faf2`), a small U2-Net. Copyright (c) 2021 xiongzhu666; licensed under the MIT License, reproduced below.

`res\selection\sky-1.safetensors` holds this model's weights for Fill, a tool of Touch-up in the desktop application, changed by converting them to safetensors with other names and in another order, and folding the last convolution into the ones before it. The code that runs it (`src/engine/sky_net*`) is a new implementation in C++ and CUDA; no source code of the project is included. The weights contain no pictures.

```
MIT License

Copyright (c) 2021 xiongzhu666

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Desktop application (SR Upscale)

The components below are used by the desktop application (`res\SRUpscale.App.exe`, started through `SRUpscale.exe` at the top of the folder) and, where stated, shipped beside it in the `res` folder.

### Windows App SDK (WinUI 3, DWriteCore, MRT Core and the Windows App SDK runtime)

The desktop application is built with the Windows App SDK NuGet packages (Microsoft.WindowsAppSDK.Base, .Foundation, .InteractiveExperiences, .WinUI, .DWrite and .Runtime) and ships their runtime files beside it in the `res` folder (self-contained deployment). Copyright (c) Microsoft Corporation. These files are redistributed under the Microsoft Software License Terms for the Microsoft Windows App SDK, whose full text is shipped as `licenses/WindowsAppSDK-LICENSE.txt` at the top of the folder and is available at https://www.nuget.org/packages/Microsoft.WindowsAppSDK. The notices for the third-party material that Microsoft incorporates in the runtime are shipped as `licenses/WindowsAppSDK-NOTICE.txt`.

### Microsoft Edge WebView2 SDK

The Windows App SDK brings in the Microsoft.Web.WebView2 package, and its `Microsoft.Web.WebView2.Core.dll` is shipped in the `res` folder; the application itself does not display web content. Copyright (C) Microsoft Corporation. All rights reserved. Its licence follows; its third-party notices are shipped as `licenses/WebView2-NOTICE.txt`.

```
Copyright (C) Microsoft Corporation. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   * Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above
copyright notice, this list of conditions and the following disclaimer
in the documentation and/or other materials provided with the
distribution.
   * The name of Microsoft Corporation, or the names of its contributors 
may not be used to endorse or promote products derived from this
software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### C++/WinRT

Source: https://github.com/microsoft/cppwinrt, used through the Microsoft.Windows.CppWinRT NuGet package; its generated headers are compiled into the desktop application.

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE
```

### Windows SDK build tools

The Microsoft.Windows.SDK.BuildTools and Microsoft.Windows.SDK.BuildTools.MSIX NuGet packages are used only while building the desktop application (metadata, the resource compiler and the XAML compiler); nothing from them is shipped. Copyright (c) Microsoft Corporation. They are used under the Microsoft Software License Terms for the Windows Software Development Kit, included in each package.
