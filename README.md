# pixtreme

[![PyPI](https://img.shields.io/pypi/v/pixtreme.svg)](https://pypi.org/project/pixtreme/)
![Python](https://img.shields.io/badge/Python-%E2%89%A53.12-3776AB.svg)
![Backends](https://img.shields.io/badge/Backends-CUDA%2013.x%20%7C%20Metal%20%7C%20CPU-76B900.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/sync-dev-org/pixtreme/blob/main/LICENSE)

GPU-first image processing for C, C++ and Python on NVIDIA GPUs and Apple silicon, with a CPU backend for Linux, Windows and macOS.

**[API reference and documentation](https://sync-dev-org.github.io/pixtreme/docs/)** — the complete public API with per-function contracts, plus the full performance report.

## Why pixtreme

pixtreme passes images between operations as `Frame` objects. A `Frame` keeps HWC pixels on the selected device
along with their colorspace, transfer function, channels, and YCbCr matrix. Each operation can use this information
directly from the image.

Frame and `px.NDArray` provide `view()` to share pixels with an independent description,
and `clone(stream=None)` to duplicate pixels. Python `copy.copy` and `copy.deepcopy`
also duplicate pixels; use `view()` when sharing is intended.

DLPack exchanges arrays on CPU, CUDA and Metal. Install CuPy, PyTorch or MLX separately if your application uses
them. Use `torch.from_dlpack(frame)` on CPU, CUDA or supported PyTorch MPS builds, `cupy.from_dlpack(frame)` on CUDA,
or `mlx.core.from_dlpack(frame, copy=False)` on Metal. For Metal, finish external writes before importing and
use contiguous shared storage. See [DLPack exchange](https://sync-dev-org.github.io/pixtreme/reference/core/#metal-storage-exchange)
for examples and CPU copies.
Read shape and dtype through `frame.shape` and `frame.dtype`. To replace the pixel storage,
construct a new `px.core.Frame` and copy its colorspace, gamma, channels, matrix, range, and bit_depth.

- Native C++, CUDA and Metal implementations process pixels without a GPU array library dependency.
- Color conversion, format conversion, channel routing, and affine numeric transforms fuse work into a single pass
  where their contracts allow it.
- Floating-point working values are not clipped to `[0, 1]`: negative values, highlights above 1.0, and filter
  overshoot remain valid scene data until an explicit quantization or clipping boundary.
- The package root exposes focused public modules, including `core`, and `__version__`. Named tokens match
  case-insensitively and separator-insensitively (`Rec.709`, `rec 709`, and `REC_709` name the same token; see the
  [token reference](https://sync-dev-org.github.io/pixtreme/tokens/)), are validated immediately, and have no
  environment-dependent defaults.
- `Frame` is the working currency; device arrays and encoded/file formats cross explicit `from_*`, `to_*`,
  `read`/`write`, and `decode`/`encode` boundaries.

## Performance

These benchmarks use the CUDA backend. The table compares pixtreme's median time with a widely used CPU library
doing the same work on the same machine, measured in two ways:

- **A**: from a GPU `Frame` to a GPU `Frame`. The CPU library's time includes copying the image from the GPU and
  back; file reads end in a GPU `Frame`, and file writes start from one.
- **B**: the CPU library starts and ends with host arrays and makes no GPU copies, while pixtreme still starts and
  ends with GPU `Frame`s.

VMAF is the exception: in both ways, both libraries finish with the scores on the host.

Each speed-up is the CPU library's median time divided by pixtreme's. This summary lists the conditions where
pixtreme is at least 1.5 times as fast in both ways.

| Operation | Compared with | Input and settings | Speed-up (A) | Speed-up (B) |
|---|---|---|---:|---:|
| Gaussian blur | OpenCV, 24 threads | FHD float32 RGB, σ = 1 | 36.02× | 4.45× |
| Lens blur | OpenCV `filter2D`, 24 threads | FHD float32 RGB, disk radius 4 | 30.01× | 6.63× |
| Resize | OpenCV, 24 threads | FHD float32 RGB to 960×540, area | 46.44× | 4.35× |
| JPEG read | Pillow with libjpeg-turbo, 1 thread | FHD uint8 RGB, quality 75, 4:2:0 | 24.00× | 21.12× |
| JPEG write | Pillow with libjpeg-turbo, 1 thread | FHD uint8 RGB, quality 75, 4:2:0 | 8.31× | 7.65× |
| PNG read | Pillow with zlib, 1 thread | FHD uint8 RGB, level 6 | 2.99× | 2.64× |
| PNG write | Pillow with zlib, 1 thread | FHD uint8 RGB, level 6 | 63.60× | 55.33× |
| EXR read | OpenEXR, 1 thread | FHD HALF RGB, DWAB level 45 | 7.43× | 6.65× |
| EXR write | OpenEXR, 1 thread | FHD HALF RGB, ZIP | 17.21× | 16.96× |
| JPEG 2000 read | OpenJPEG through imagecodecs, 1 thread | FHD 12-bit RGB, lossless | 27.21× | 27.10× |
| JPEG 2000 write | OpenJPEG through imagecodecs, 1 thread | FHD 12-bit RGB, lossless | 19.03× | 18.96× |
| HTJ2K read | OpenJPH through imagecodecs, 1 thread | FHD 12-bit RGB, lossless | 24.67× | 22.52× |
| HTJ2K write | OpenJPH through imagecodecs, 1 thread | FHD 12-bit RGB, lossless | 3.40× | 3.40× |
| ACES 2.0 output transform | OpenColorIO, 1 thread | FHD float32 RGB, ACEScg to Rec.709 100 nit | 7397.27× | 7116.69× |
| 3D LUT | OpenColorIO, 1 thread | FHD float32 RGB, 33³ tetrahedral | 450.69× | 394.82× |
| VMAF, per frame | libvmaf with AVX, 1 thread | FHD float32 RGB, 48 frames, `vmaf_v0.6.1` | 134.55× | 120.63× |

FHD is 1920×1080. Measured on an NVIDIA GeForce RTX 5090 and an Intel Xeon w5-3425 with NVIDIA driver 617.42 and
CUDA runtime 13.2, under WSL2 on Windows, from 2026-11-17 to 2026-11-22, with pixtreme development builds after
2.26.0. Results depend on the workload and the comparison method. The
[performance report](https://sync-dev-org.github.io/pixtreme/performance/#library-comparisons) keeps every measured
condition, including those where the CPU library is faster, with library versions, thread counts and output checks.
Its [full results](https://sync-dev-org.github.io/pixtreme/performance/#full-results) give pixtreme's own timings,
including operations without a CPU comparison.
A separate [EXR comparison](https://sync-dev-org.github.io/pixtreme/performance/#exr-comparison-with-openexr) in the report
runs OpenEXR on 24 threads, with pixtreme 3.10.1.

## Requirements

pixtreme runs on standard CPython 3.12 or newer. Free-threaded builds are not supported.

| Platform | Wheel platform tag | Backends |
|---|---|---|
| Linux x86_64, including WSL2 | `manylinux_2_28_x86_64` | CUDA (primary), CPU |
| Windows x86_64 | `win_amd64` | CUDA (primary), CPU |
| macOS 26 or newer on Apple silicon | `macosx_26_0_arm64` | CPU (primary), Metal |

On macOS, pass `device="metal"` to read or create an image on the GPU. Pass `device="cpu"` to use the CPU
on any supported platform. When you omit both device and stream and have no input image, pixtreme uses
the primary backend reported by `px.core.backend_default()`. The macOS wheel keeps CPU as the default.
On Linux and Windows, the default is CUDA.
Operations on existing images follow the input device. If the default device is unavailable, pixtreme
reports an error and explains how to select an available device.

The CUDA backend requires an NVIDIA GPU with compute capability 7.5 or higher and NVIDIA driver R580
or newer for CUDA 13.x. Under WSL2, use the Linux wheel and install the NVIDIA driver on Windows for CUDA.
WSL2 may place `nvidia-smi` at `/usr/lib/wsl/lib/nvidia-smi` outside the default `PATH`.

Each platform has one `cp312-abi3` wheel. Installing a wheel requires no compiler or CUDA toolkit.
On Windows, `import pixtreme` registers the package's DLL directory before loading native modules.

Source builds use Conan for C and C++ dependencies and require a C++20 compiler (GCC 14 on Linux,
MSVC with the Windows SDK on Windows, or Apple Clang 21 on macOS). Builds that include CUDA also use
CUDA 13 build dependencies from Conan. For a CPU-only source build, set both `PIXTREME_PRIMARY_BACKEND`
and `PIXTREME_BACKENDS` to `cpu` before building. For CUDA and CPU on Linux or Windows, set
`PIXTREME_PRIMARY_BACKEND=cuda` and `PIXTREME_BACKENDS="cuda;cpu"`. For Metal and CPU on macOS,
set `PIXTREME_PRIMARY_BACKEND=cpu` and `PIXTREME_BACKENDS="cpu;metal"` to match the macOS wheel.
Metal source builds require Xcode with the Metal Toolchain installed.

## Installation

Install the wheel for your platform with pip:

```console
python -m pip install pixtreme
```

With uv:

```console
uv add pixtreme
```

Upgrading from 0.x? The 1.x series is a ground-up rewrite — see the [changelog](https://sync-dev-org.github.io/pixtreme/changelog/) for the migration summary.

## Release packages

Download wheels, prebuilt SDK archives, and `SHA256SUMS` for Linux, Windows, and macOS from
[GitHub Releases](https://github.com/sync-dev-org/pixtreme/releases). PyPI also hosts all three wheels.
SDK archive names include `cuda-cpu` on Linux and Windows and `cpu-metal` on macOS.
The [C and C++ SDK guide](https://sync-dev-org.github.io/pixtreme/cpp/) explains how to use the headers,
shared library, and CMake package supplied in each platform's SDK archive and wheel.
The Windows SDK includes `pixtreme-3.dll` and the `pixtreme.lib` import library.

## Quickstart

Read an image on the primary device, work in scene-linear ACEScg, and quantize only at the file boundary:

```python
import pixtreme as px

frame = px.io.read_image("input.png")
working = px.color.convert(frame, colorspace="ACEScg", gamma="linear")
working = px.filter.sharpen(working, amount=0.5)
output = px.color.convert(working, colorspace="sRGB", gamma="sRGB")
px.io.write_png("output.png", px.color.convert(output, dtype="uint8", bit_depth=8, range="full"))
```

To run this example on the CPU on any supported platform, use `px.io.read_image("input.png", device="cpu")`.
The following operations use the input Frame's device. Processing stays in float32 with unclipped values.
The call to `px.color.convert(..., dtype="uint8")` converts normalized floats to integers for PNG.

## API tour

The package root exposes the feature modules, `Lut1D`, `Lut3D`, `NDArray`, `PixelBuffer`, `PixelBufferLayout` and `__version__`.
Operations live under their feature modules. Device values identify a backend and index, for example
`px.core.Device("cuda", 0)` or `device="cpu"`.
The [device and stream reference](https://sync-dev-org.github.io/pixtreme/tokens/#backend-and-device-values)
defines availability, omitted arguments and reserved backend names. Common stream arguments accept pixtreme
Streams; CUDA operations also accept CuPy/PyTorch stream protocol objects. Wrap native integers with
`px.cuda.stream_borrow` before passing them to an operation.
`Frame` methods manage storage, views and synchronization. Use the same
[graph recording and replay API](https://sync-dev-org.github.io/pixtreme/reference/core/#graph-recording-and-replay)
on CUDA, Metal and CPU.

Packed pixels use [`px.PixelBuffer`](https://sync-dev-org.github.io/pixtreme/reference/io/#pixelbuffer), which holds bytes on the selected device together with
format, dimensions, plane offsets and pitches, and color declarations. The `px.core.to_frame` and `px.core.to_pixel_buffer` functions exchange
pixels between a PixelBuffer and a Frame, optionally converting color in the same call.

For JPEG and JPEG 2000, `px.io.read_image` and `px.io.decode_image` accept
`output_type=px.PixelBuffer` to retain native component samples. The format-specific
JPEG and JPEG 2000 readers accept the same selector. Omit `output_type` to get a
`px.core.Frame`. The shared names `px.io.write_jpeg`, `px.io.encode_jpeg`,
`px.io.write_jpeg2000` and `px.io.encode_jpeg2000` accept either a Frame or a PixelBuffer.

| Namespace | Public members | Responsibility |
|---|---|---|
| `px.core` | `Device`, `backend_default`, `backend_is_available`, `device_is_available`, `Frame`, `Lut3D`, `Lut1D`, `Stream`, `Event`, `Graph`, `capture_begin`, `capture_end`, `channels`, `relabel`, `cast`, `to_frame`, `to_pixel_buffer`, `bit_depths`, `value_domain`, and the named-token `Literal` aliases | Core types and declarations, literal casting, image-type exchange, value-scale queries, graph recording and replay, channel normalization, and closed vocabulary |
| `px.cuda` | `stream_borrow`, `stream_get_native`, `stream_create`, `pixel_buffer_borrow` | CUDA native resource exchange and stream creation flags |
| `px.io` | `read_image`, `read_<format>`, `write_<format>`, `write_exr_channels`, `encode_exr_channels`, `read_header`, `read_lut`, `decode_lut`, `write_lut`, `decode_image`, `decode_<format>`, `encode_<format>`, `from_tensor`, `to_tensor` | File, byte, device-array, and LUT I/O; typed Frame and PixelBuffer image I/O |
| `px.color` | `apply_lut`, `convert`, `equalize_histogram`, `clahe`, `chromatic_adaptation`, `white_balance`, `white_point_simulation`, `grade` | Colorimetry, transfer functions, YCbCr/HSV, LUTs, histogram operations, white-point adaptation, per-channel Lift / Gamma / Gain, and explicit tonemapping |
| `px.filter` | `gaussian_blur`, `box_blur`, `median_blur`, `bilateral_blur`, `directional_blur`, `zoom_blur`, `spin_blur`, `vector_blur`, `lens_blur`, `sobel`, `laplacian`, `difference_of_gaussians`, `canny`, `sharpen`, `unsharp_mask`, `convolve_box` | Blur, derivatives, edges, sharpening, and convolution |
| `px.transform` | `resize`, `warp_affine`, `stack` | Geometry and multi-image layout |
| `px.draw` | `Path`, `Drawing`, `add_*`, `transform`, `round_corners`, `dash`, `group`, `render`, `text`, `Font` | Immutable shape construction, rendering, and text |
| `px.generate` | `ramp`, `grid`, `checkerboard`, `color_bars`, `fractal_noise`, `turbulent_noise`, `grain` | Procedural frames, test patterns, and noise |
| `px.morphology` | `erosion`, `dilation`, `opening`, `closing`, `morphological_gradient`, `white_tophat`, `black_tophat` | Morphological image operations |
| `px.metrics` | `psnr`, `ssim`, `ssim_map`, `vmaf` | Image and video quality scores and response maps |
| `px.feature` | `corner_harris`, `match_template` | Image-feature response maps |
| `px.channel` | `shuffle` | Channel routing and assembly without implicit color meaning changes |
| `px.composite` | `merge` | Transform-aware multi-image compositing |
| `px.fonts` | `font_path`, `available` | Bundled and installed font-file discovery |

Render the Quickstart's scene-linear `working` frame through the analytic ACES 2.0 Output Transform:

```python
display = px.color.convert(
    working,
    colorspace="sRGB",
    gamma="sRGB",
    tonemap="ACES-2.0",
)
```

The bytes boundary mirrors the file boundary without inventing a host-array API:

```python
png_bytes = px.io.encode_png(
    px.color.convert(display, dtype="uint8", bit_depth=8, range="full"),
    compression_level=4,
)
round_trip = px.io.decode_image(png_bytes)
```

For an RGB Frame, build shapes as immutable values, attach paint, and render them into a new Frame:

```python
path = px.draw.add_rectangle(px.draw.Path(), (10, 10), (240, 120))
path = px.draw.round_corners(path, radius=12)
drawing = px.draw.add_fill(path, color=(0.1, 0.4, 0.8))
drawing = px.draw.add_stroke(drawing, color=(1.0, 1.0, 1.0), width=2)
outlined = px.draw.render(frame, drawing, aa="distance")
```

Geometry construction uses host values. `render` evaluates the graph on the selected stream and preserves the input
Frame. See the [drawing tokens](https://sync-dev-org.github.io/pixtreme/docs/tokens/#draw-path-commands) for fill
rules, stroke styles, modes, edits, and paint order.

Text uses the same native Path and Drawing graph. Choose a catalog family name or load a user font with
`px.draw.Font.from_file(path)`. Catalog fonts are downloaded to the user's cache when first needed; no font files
are bundled in the package. To download them explicitly, call `px.fonts.download()`.

```python
text_path = px.draw.add_text(px.draw.Path(), "極彩", size=64, font="noto-sans-cjk-jp")
text_path = px.draw.transform(text_path, translate=(48, 96))
captioned = px.draw.render(display, px.draw.add_fill(text_path, color=(1.0, 0.8, 0.2)), aa="supersample")
```

## Image formats

`px.io` reads and writes PNG, JPEG, TIFF, JPEG 2000, HTJ2K, WebP, BMP, PNM / PAM, EXR, TGA, HDR and DPX images as
files or bytes. See [backend support by operation](https://sync-dev-org.github.io/pixtreme/reference/backends/#image-file-and-encoded-byte-operations)
for formats and options. Read with `device="metal"` to get a Metal Frame, which the writers accept directly.
Read and write pixels outside Metal graph recording.

EXR reads support scanline and tiled, single- and multipart files across all ten compression tokens; writes produce
single-part scanline files for the same ten tokens. Every path uses a pixtreme-owned implementation, with no OpenEXR
runtime dependency or fallback. On the CUDA backend, NONE uses the native read path.
ZIP, ZIPS, and PXR24 use custom CPU reads.
The remaining reads and all writes use GPU paths. DWA reads decode entropy streams on the CPU and reconstruct
dense color blocks on the selected CUDA stream.
A float32 Frame written without `dtype` stores HALF by default; pass `dtype="float32"` for explicit FLOAT storage.

WebP file reads and decoding from bytes produce a Frame on the selected device (VP8, VP8L, and alpha).
Still-image I/O supports RGBA with alpha. Malformed WebP input identified under RFC 6386
or RFC 9649 is rejected with a reason and a remedy. Encoding uses statically linked libwebp on the CPU and accepts
`method` and `quality`.

## Color management

Color processing is explicit, metadata-aware, and designed to preserve scene values until a declared output boundary.

- The closed vocabulary carries 31 colorspace tokens and 37 transfer (gamma) tokens: the sRGB, Rec.709, Rec.2020,
  P3, Rec.601-525, Rec.601-625, Adobe RGB, ProPhoto RGB, and ACES families plus the Sony, ARRI, Blackmagic Design, DaVinci, RED, Canon, Panasonic, DJI,
  Fujifilm, Nikon, Leica, Apple, and Samsung camera encodings, plus `CIE-XYZ` and `DCDM`. Each token is derived from its published
  specification and documented with its provenance and domain-extension rules in the
  [token reference](https://sync-dev-org.github.io/pixtreme/tokens/).
- The analytic ACES 2.0 SDR 100-nit Output Transform evaluates the complete AP1 limit, Hellwig JMh, tone, chroma,
  gamut-compression, limiting-RGB, reference-range, and display-encoding chain in one fused pass on CUDA. Its 363-record
  hue table is an algorithm parameter, not an RGB-grid output approximation; runtime evaluation uses no LUT
  interpolation and matches direct OpenColorIO 2.5.2 reference evaluation with `rtol=0`, `atol=2e-4`.
- ACES 1.3 is also available as a formula-based one-pass transform. Both ACES generations are exposed only through
  their analytic tonemap tokens.
- BT.2408 direct mapping places SDR reference white at 203 cd/m2 for Rec.2020 HLG or PQ output.
- RGB/YCbCr conversion, legal/full-range code positions, and chroma siting follow H.273-aligned contracts, with the
  matrix basis carried in `Frame` metadata.
- Broadcast test-pattern generation covers ARIB STD-B28, SMPTE RP 219-1, and ITU-R BT.2111-2 HLG/PQ variants,
  including exact 10-bit code output.

## Status & license

The Python API uses the native C++ library on Linux, Windows, and macOS.
The 1.x series accepts bug fixes only. The 1.x implementation
is a ground-up rewrite and does not connect to the 0.x codebase. The
final 0.x release remains available as [pixtreme 0.9.0 on PyPI](https://pypi.org/project/pixtreme/0.9.0/). See the [changelog](https://sync-dev-org.github.io/pixtreme/changelog/) for the
1.0 migration-impact summary.

pixtreme is released under the [MIT License](https://github.com/sync-dev-org/pixtreme/blob/main/LICENSE).
JPEG decoding includes libjpeg-turbo components under the IJG License. This software is based in part on
the work of the Independent JPEG Group. The wheel includes the complete third-party license texts in its
distribution metadata.
