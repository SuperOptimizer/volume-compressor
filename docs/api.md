# volcomp C API and modes in detail

This is the detailed API material that used to be the repository README (moved here on 2026-09-30 when the
README became the project front page; the text is unchanged apart from link paths). The front page is
[../README.md](../README.md); the normative format is [../spec/format.md](../spec/format.md).

Single-header compressor for `uint8` volumetric data (micro-CT), built for the
Vesuvius Challenge scrolls. One knob (`q`), one format, no state, no threads,
no dependencies beyond libc/libm.

`q` picks the mode:

| `q` | mode | error | use it for |
|---|---|---|---|
| **0** (`VOLCOMP_Q_LOSSLESS`) | predictive, exact | none — decoded bytes are the source bytes | class maps, masks, valid/occupancy flags, anything whose values *are* the data (a wrong label is not a "small" error), and archival copies |
| **1..255** | 3-D DCT + dead-zone quantiser | P99 ≈ 2.5 q on scroll data | greyscale CT and model probability maps, where 20–200× at a controlled error is the point |

Volumes of other element types (`uint16`, `int16`, `uint32`, `int32`,
`float32`) have their own pair of modes, exact and error-bounded:
[Typed volumes](#typed-volumes-modes-7-to-10) below.

There are also two further modes for **binary masks** (below):
`volcomp_mask_encode`, where half the spatial resolution costs 30× less than
storing the mask exactly, and `volcomp_mask_encode_lossless`, which stores the
mask itself, voxel for voxel, for 4× that. A **surface** mode,
`volcomp_surface_encode`, is for probability maps that consumers threshold: the
DCT codec plus a refinement that keeps the 0.5 threshold exact for every voxel
(below and [`docs/surface_mode.md`](surface_mode.md)).

Both modes share the geometry, the entropy coder, the API and the stream
header, so a reader does not need to know which one produced a chunk;
`volcomp_stream_q()` tells it, and `volcomp_decode_block()` works either way.
Rule of thumb: lossless gets 60–250× on label and mask volumes and 3–4× on a
smooth u8 field; lossy gets 20–200× on greyscale CT. Lossless never exceeds
the raw chunk plus 8 bytes, so it is always safe to reach for.

- **block** 16³ (transform + random access), **chunk** 128³ (independently
  decodable, = one zarr chunk), **shard** 1024³ (zarr v3 `sharding_indexed`).
- Lossy (`q >= 1`): 3-D DCT-16, dead-zone quantiser, 2-lane tANS with per-chunk tables; no
  in-format post-filter (blocks and chunks reconstruct independently, no
  seams). Optional `volcomp_deblock()` for callers who assemble a region and
  want block edges smoothed.
- Lossless (`q = 0`): per-block prediction one step back along z (y, then x, at
  the block edges), zigzag residuals, and per block a choice of CONST (a flat
  block costs a token and a byte), SPARSE (run/level), DENSE (a token per
  voxel) or RAW; same 2-lane tANS. An all-flat chunk is 9 bytes.
- Mask (`volcomp_mask_encode`): a 128³ binary mask, 2×2×2 majority-pooled to a
  64³ grid, stored exactly with an adaptive binary range coder over the 12
  causal neighbours (4096 contexts), and decoded **trilinearly interpolated**
  back to 128³. **0.0057 bits per voxel** on the PHercParis4 recto surface
  prediction — 11× smaller than packbits + zstd-19 of the same mask, 350 000× the
  raw chunk.
- Mask, spatially lossless (`volcomp_mask_encode_lossless`): the same coder and
  the same context model over the **full 128³** mask, no pool and no
  interpolation, decoding to 0/255 voxel for voxel. **0.0255 bits per voxel** on
  the same data — 4.5× mode 4, still 2.4× smaller than packbits + zstd-19.
- Labels (`volcomp_labels_encode`): a `uint8` volume of few values, exactly, with the
  masks' range coder asking for each voxel which neighbour's label it has. See
  [Label volumes](#label-volumes-mode-11) below.
- Format: [`spec/format.md`](../spec/format.md). Header byte 5 records the mode,
  and volcomp 1.0 rejects a nonzero value there, so old readers cannot
  misread a lossless chunk; `q >= 1` streams are byte-identical to 1.0's.
- Decoding a 16³ block touches one substream (≤ 16 blocks) and is
  bit-identical to the same region of the full decode.

## Use

```c
#include "volcomp.h"

uint8_t *enc = malloc(VOLCOMP_ENCODE_BOUND);
size_t n;
volcomp_status st = volcomp_encode(src /* 128^3 z-major */, 8.0f, enc, VOLCOMP_ENCODE_BOUND, &n);
st = volcomp_encode(src, VOLCOMP_Q_LOSSLESS, enc, VOLCOMP_ENCODE_BOUND, &n);  /* exact */
st = volcomp_decode(enc, n, dst, VOLCOMP_CHUNK_VOXELS);   /* same call for either mode */
float q; st = volcomp_stream_q(enc, n, &q);               /* 0 => the stream is exact */
st = volcomp_decode_block(enc, n, bz, by, bx, block, VOLCOMP_BLOCK_VOXELS);
volcomp_deblock(volume, nz, ny, nx, 8.0f);   /* optional, after assembling decoded chunks */
```

## Binary masks

```c
st = volcomp_mask_encode(mask /* 128^3, nonzero = set */, enc, VOLCOMP_ENCODE_BOUND, &n);
st = volcomp_decode(enc, n, dst, VOLCOMP_CHUNK_VOXELS);   /* the same call as any other chunk */
st = volcomp_mask_info(enc, n, &dim);                     /* OK iff a mask chunk; dim = 64 or 128 */
st = volcomp_mask_decode_stored(enc, n, grid, VOLCOMP_MASK_VOXELS);  /* the 64^3 grid itself */

st = volcomp_mask_encode_lossless(mask, enc, VOLCOMP_ENCODE_BOUND, &n);  /* exact: dim = 128 */
st = volcomp_decode(enc, n, dst, VOLCOMP_CHUNK_VOXELS);   /* 0/255, voxel for voxel */
```

A mask chunk stores the 2×2×2 **majority** pool of the mask — a 64³ grid — and
nothing else; there is no knob. `volcomp_decode` returns that grid trilinearly
interpolated back to 128³ as `u8` 0..255, so a stored block centre comes back 0
or 255 exactly and the boundary carries a two-voxel ramp: a continuous training
target, not a staircase, from 1/8 of the bits a full-resolution mask would cost.
Every existing reader — `volcomp_decode_block`, `python/volcomp_zarr`, the shard
readers — works unchanged. `volcomp_is_lossless` is false for a mask chunk, and
a mask chunk is never larger than 32 777 bytes. The stored grid of one rung is
exactly the mask of the next coarser rung, so a mask pyramid is built by reading
grids, not by pooling pixels.

`volcomp_mask_encode_lossless` is the same thing without the pool: the whole
128³ mask coded with the same 12-neighbour model, so `volcomp_decode` gives back
0 and 255 exactly where the source was zero and nonzero. It costs 4.5× mode 4
(0.0255 bits per voxel on the recto) and is never larger than
`VOLCOMP_MASK_LL_BOUND` = 262 153 bytes. `volcomp_mask_info` reports a stored
edge of 128 for it and 64 for mode 4, which is how a reader tells them apart;
`volcomp_is_lossless` is false for both (a nonzero source voxel comes back 255,
not its own value).

Everything is `static`; include the header in the translation unit that uses
it. No arch flags are needed: on x86-64 the AVX2+FMA kernels are compiled with
a target attribute and chosen at runtime when the CPU has them, and every
target has plain C kernels (arm64, x86-64 without AVX2, or `-DVOLCOMP_NO_AVX2`
to force them). `volcomp_kernels()` reports `"avx2"` or `"c"`. The two agree to
±1 LSB on decode; with clang and GCC on x86-64 they produce identical bytes.
The C kernels run at 40–60 % of the AVX2 speed (see [BENCHMARKS.md](BENCHMARKS.md)).
`q` is 0 (lossless) or the quantiser step in voxel units, 1..255 (typical
2..32); error percentiles scale with q (P99 ≈ 2.5q on scroll data). The
lossless path is plain C on every target — it has no float math, so its
streams are identical on every build. Define `VOLCOMP_MALLOC` / `VOLCOMP_FREE`
to override the one scratch allocation in `volcomp_encode`.

## Surface predictions (mode 6)

```c
st = volcomp_surface_encode(prob /* 128^3, u8 = 255 p */, 64.0f /* q */, 128 /* thr */,
                            enc, VOLCOMP_SURFACE_ENCODE_BOUND, &n);
st = volcomp_decode(enc, n, dst, VOLCOMP_CHUNK_VOXELS);   /* the same call as any other chunk */
st = volcomp_surface_info(enc, n, &thr, &margin);         /* OK iff a surface chunk */
```

For smooth probability volumes: the recto and m7 surface-teacher predictions.
The chunk has two parts:

- A DCT base with a **flat** step law, where every AC step is q. It is
  reconstructed bit-exactly on every build by strict IEEE kernels, with no FMA
  and the same result from AVX2 and C.
- One context-coded bit for each voxel near the threshold, saying whether the
  base put it on the wrong side.

`(source >= thr) == (decoded >= thr)` holds for every voxel. The thresholded
mask, its skeleton and its distance field are therefore exactly the source's;
only the soft values carry the DCT error.

Measured on 201 M voxels of fresh float predictions per teacher from PHercParis4:

- **Surface q64** is 0.78× (recto) and 0.71× (m7) the size of plain q8. Its mask
  is exact, where q8 flips 0.66 % / 0.18 % of voxels and has a skeleton F1 of
  0.52 / 0.64. Its band MAE is 3.5/255, against 2.2-2.6 at q8.
- **Surface q32** matches q8's soft error at 1.0-1.17× q8's size.
- **Decode** runs at 0.96-1.5 GB/s single-thread, against 3.5-4.2 GB/s for q8.

q is the flat-law step, from 2 to 255; surface q48 is about the size of mode-0
q16. Details and the full candidate study: [`docs/surface_mode.md`](surface_mode.md).
Format: [`spec/format.md`](../spec/format.md) §13. A revision-3 reader refuses these
chunks cleanly.

## Label volumes (mode 11)

```c
st = volcomp_labels_encode(src, enc, 8 + VOLCOMP_CHUNK_VOXELS, &n);   /* exact */
st = volcomp_decode(enc, n, dst, VOLCOMP_CHUNK_VOXELS);               /* the same call as ever */
```

For `uint8` volumes whose values are names: segmentations, kinds of voxel, bit flags.
Any chunk is taken, with up to all 256 values. Each voxel is coded with a few yes/no
questions to an adaptive range coder: is it the label one plane back, else the nearest
other label among the 12 causal neighbours, else the next one, else which. A chunk of one
label is 9 bytes. One that would take more than 2 bits a voxel is written as
`volcomp_encode` writes it at `q = 0`, so the stream never exceeds raw + 8 bytes.

| data | `q = 0` | labels | mode 5 |
|---|--:|--:|--:|
| kinds of a dense winding volume, 85 values, 174 chunks | 46 632 689 | 17 085 248 | |
| the 256³ PHercParis4 recto mask, 0/255, 8 chunks | 165 081 | 49 063 | 53 459 |

Label chunks like the first decoded at some 100 MB/s a core, a fifth to a seventh of the speed of
`q = 0` (the mask at 300, against 370 in mode 5), when the mode was made; the decoder has since become
1.3 to 1.8 times as fast ([measured.md](measured.md), 2026-12-31). `volcomp_decode_block` decodes the
chunk down to the block's last plane: for random access to single blocks, `q = 0` is the better form.
`volcomp_encode` never writes mode 11, so programs that call it keep serving readers older
than 1.5.0, which refuse label chunks. Format: [`spec/format.md`](../spec/format.md) §16.

## Typed volumes (modes 7 to 10)

```c
size_t cap = volcomp_typed_encode_bound(VOLCOMP_DTYPE_U16);   /* 10 + 128^3 * 2 */
st = volcomp_encode_typed(src /* 128^3 uint16_t, z-major */, VOLCOMP_DTYPE_U16, 0.0f, enc, cap, &n); /* exact */
st = volcomp_encode_typed(src, VOLCOMP_DTYPE_U16, 16.0f, enc, cap, &n);  /* |x - x_hat| <= 8 everywhere */
st = volcomp_decode_typed(enc, n, dst, 128 * 128 * 128 * sizeof(uint16_t), VOLCOMP_DTYPE_U16);
st = volcomp_decode_block_typed(enc, n, bz, by, bx, blk, 4096 * sizeof(uint16_t), VOLCOMP_DTYPE_U16);
volcomp_dtype dt; st = volcomp_chunk_dtype(enc, n, &dt);   /* VOLCOMP_DTYPE_U8 for the u8 modes */
```

For volumes whose elements are not bytes: `VOLCOMP_DTYPE_U16`, `I16`, `U32`, `I32`
and `F32` (IEEE binary32), 128³ elements per chunk in host byte order (the stream
is little-endian). The chunk keeps the u8 lossless mode's geometry and coder,
widened to the element: 16³ blocks, 32 substreams, prediction one step back along
z, CONST / SPARSE / DENSE / RAW blocks, the same tANS. DENSE residuals are coded
under the class of the residual one plane back and the sign of the drift seen
one row back, which is what makes a smooth field cheap. A float is coded as its
order-preserving bit pattern.

- **`q = 0`, mode 7: exact.** Every element comes back bit for bit, every NaN
  payload, -0 and both infinities included. The chunk is never larger than
  `volcomp_typed_encode_bound(dt)` = `10 + 128³ · size` bytes, i.e. raw + 10.
  `VOLCOMP_TYPED_ENCODE_BOUND` (8 388 618) covers every dtype.
- **`q > 0`, mode 8: error-bounded.** The chunk stores `k = round(x / q)` per
  element and decodes `k · q` in the element type, and **`|x - x_hat| <= q/2` for
  every element**, guaranteed:
  - Integer dtypes use the step `floor(q)`, an integer, because a fractional step
    cannot keep a bound below 1 for every integer (at `q = 1.6`, `x = 1` is 1 from
    every reconstruction). `k · q` is clamped to the type's range, which only
    moves it closer. `floor(q) < 2` is exact.
  - Float32 stores a step slightly below `q`: `q` less two binary32 ulps of the
    chunk's largest magnitude. The binary32 rounding of `k · q` can then never
    push an element past `q/2`; at `q` itself it could, by up to one ulp.
  - **NaN and infinity:** a float32 chunk containing any is written as mode 7.
    It is kept exactly and the call does not fail.
  - **Range:** a chunk that mode 8 cannot represent within the bound is written
    as mode 7 too. That covers a float32 chunk whose largest magnitude is about
    `2^22 · q` or more (the binary32 grid there is too coarse for any step) and a
    `k` outside i32 (only u32 at `floor(q) = 2` and `x = 2^32 - 1`). So does a
    chunk whose mode-8 form would not be smaller than raw.
  - `volcomp_stream_q()` reports the stored step (≤ `q`), or 0 when the chunk
    is mode 7, and `volcomp_is_lossless()` tells the two apart.
- A chunk of bit-identical elements is 10 + size bytes at any `q`. A mode-8
  chunk whose `k` is the same everywhere is 18 bytes.

`volcomp_decode`, `volcomp_decode_block` and `volcomp_decode_smooth` refuse a
typed chunk with `VOLCOMP_ERR_ARG`. `volcomp_decode_typed` refuses a dtype other
than the chunk's, also with `VOLCOMP_ERR_ARG`, and accepts `VOLCOMP_DTYPE_U8` for
the u8 modes, where it is `volcomp_decode`. `volcomp_encode_typed` with
`VOLCOMP_DTYPE_U8` is the u8 lossless mode and takes `q = 0` only. Encoding makes
one `VOLCOMP_MALLOC`: about 21 MB of scratch for 4-byte elements, 17 MB for
2-byte ones. Decoding a coded typed chunk makes one, about 290 KB of tables. The
typed coder is integer arithmetic, plus the IEEE binary32/binary64 operations of
mode 8's float reconstruction. Its streams and decodes are therefore identical
on every build.

Measured on a smooth winding-like `uint16` chunk: `W · 256`, a radial ramp of one
turn per 30 voxels around an axis outside the chunk, plus waves. Raw is
4 194 304 bytes; `tests/test_typed.c` prints this table.

| `q` | mode | bytes | ratio | max error |
|--:|--:|--:|--:|--:|
| 0 | 7 | 371 352 | 11.3x | 0 |
| 2 | 8 | 331 989 | 12.6x | 1 |
| 4 | 8 | 308 272 | 13.6x | 2 |
| 8 | 8 | 224 826 | 18.7x | 4 |
| 16 | 8 | 194 644 | 21.5x | 8 |
| 32 | 8 | 114 396 | 36.7x | 16 |
| 64 | 8 | 63 920 | 65.6x | 32 |

For comparison, zstd-19 of the raw chunk is 959 110 bytes, byte shuffle + zstd-19
is 746 136, and z-deltas + byte shuffle + zstd-19 is 361 041.

Throughput on this field: mode 7 encodes at about 100 MB/s and decodes at
230-280 MB/s per core, counting u16 bytes. Mode 8 decodes at 430-580 MB/s from
`q = 16` up. These are release builds on a Core Ultra 9 275HX that was shared
with other jobs, so the timings are noisy.

The same field in other dtypes:

- **32-bit integers with 20 fractional bits of W, or float32 with every mantissa
  bit live:** about 2x exact.
- **Mode 8 at a step of 1/256 of W (u32/i32):** 22x.
- **Mode 8 at 1/100 of W (float32):** 27x.

Format: [`spec/format.md`](../spec/format.md) §14. A revision-4 reader refuses
these chunks cleanly.

### A predictor a block (modes 9 and 10)

```c
st = volcomp_encode_typed_pred(src, VOLCOMP_DTYPE_I32, 0.0f, enc, cap, &n);   /* exact; q > 0 as above */
```

`volcomp_encode_typed` predicts along z only, which leaves a field's slope along the
other axes in the residuals. This call takes the same arguments, keeps the same bounds
and is read by the same calls, but chooses for every 16³ block the best of eight linear
predictors, all but the first exact on a sloping plane (z + x − zx and its two sisters,
their means, the 7-neighbour Lorenzo form, a 13-neighbour smoother). Where that does not
pay, it writes the stream `volcomp_encode_typed` writes.

| data, exact unless said | mode 7 / 8 | mode 9 / 10 |
|---|--:|--:|
| dense winding volume, `int32` in 1/256 turn, 174 chunks | 111 489 707 | 81 793 216 |
| the same at `q = 2` | 83 239 350 | 65 190 836 |
| `W · 256` as above with the axis tilted, `uint16` | 376 651 | 272 515 |
| `W` as `float32`, every mantissa bit live | 4 350 758 | 1 412 430 |
| `W` as `int32` with 20 fractional bits | 4 152 735 | 1 191 489 |
| CT values × 257, `uint16` | 3 073 950 | 3 073 950 (mode 7) |

When it was made it decoded at 0.5 to 0.6 of mode 7's speed (440 to 600 MB/s a core against 740 to
1000 on the winding volume, counting `int32` bytes); with AVX2 it has since become 2.5 times as fast
([measured.md](measured.md), 2026-12-31). It encodes at about half of mode 7's speed. A single block
still decodes from its one substream. Readers older than 1.5.0 refuse both modes.
Format: [`spec/format.md`](../spec/format.md) §15.

## Decode-side deblocking (optional, any existing stream)

```c
volcomp_decode_smooth(enc, n, dst, VOLCOMP_CHUNK_VOXELS, 2.0f,
                      VOLCOMP_SMOOTH_GATED | VOLCOMP_DEBLOCK_ZERO_GUARD);   /* CT, q >= 4 */
volcomp_decode_smooth(enc, n, dst, VOLCOMP_CHUNK_VOXELS, 0.6f, VOLCOMP_DEBLOCK_ZERO_GUARD);  /* probability maps */
```

How it works:

1. Smooth the chunk's interior block faces.
2. Project every block back onto the quantisation cells its coefficients were
   decoded from.

The result is still a reconstruction the stream allows. Exact zeros (masked air)
stay 0 with the guard, and a surface chunk keeps its exact threshold.

- **Masked CT, q ≥ 4:** +0.1 to +0.6 dB PSNR, with no chunk worse than no filter.
  Cost: about 5 ms per chunk.
- **m7 q16:** the iso-surface shift drops from 0.095 to 0.075 voxel.

`volcomp_deblock` (region-level) now skips any face position that touches an
exact zero. The old filter blurred masked CT's chunk-aligned air edges at q ≥ 16.

The stream and `volcomp_decode` are unchanged. Readers opt in:
`volcomp_zarr.set_read_smoothing(2)`, or `volcomp decode --smooth`. Numbers and
the encoder-side alternatives that were rejected:
[`docs/deblocking.md`](deblocking.md).

## CLI

```sh
cmake --preset release && cmake --build --preset release && ctest --preset release
./build/release/volcomp encode chunk.u8 chunk.volc --q=8      # --q=0 for lossless
./build/release/volcomp encode prob.u8 prob.volc --q=64 --surface   # surface chunk, threshold 128
./build/release/volcomp encode kinds.u8 kinds.volc --labels         # label volume, exact
./build/release/volcomp verify chunk.volc chunk.u8
./build/release/volcomp shard-pack chunks/ shard.bin --q=8     # chunks/z_y_x.u8
tools/fetch_corpus.sh fetch tune && ./build/release/volcomp-bench --corpus=corpus/tune
```

Presets: `dev` (asan+ubsan), `release`, `bench` (`-march=native`), `fuzz`
(libFuzzer targets `fuzz_d_chunk`, `fuzz_rt_chunk`, `fuzz_rt_mask`, `fuzz_rt_mask_ll`,
`fuzz_typed_decode`). Requires clang or GCC and
C23; Linux x86-64 is where it is measured, arm64 compiles and uses the C
kernels. `-DVOLCOMP_STATIC_AVX2=ON` adds `-mavx2 -mfma` (no runtime dispatch),
`-DVOLCOMP_NO_AVX2=ON` builds the C kernels only; `ctest` always runs the
golden and codec tests on both kernel sets (`test_golden_c`, `test_codec_c`).

## Numbers

See [`docs/BENCHMARKS.md`](BENCHMARKS.md). Side-by-side images of raw CT
against q = 1..32 on 512³ cubes from four ESRF scans (0.55 / 1.13 / 2.40 / 9.36 µm):
[`docs/comparison/`](comparison/README.md). Design decisions and the
measured graveyard of rejected ideas: [`docs/measured.md`](measured.md).
