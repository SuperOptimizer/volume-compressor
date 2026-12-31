# volcomp_zarr — Python binding and zarr v3 codec

- `volcomp_zarr._lib`: ctypes binding over `libvolcomp.so` (built from
  `volcomp_shim.c`; standard library only): `encode(bytes, q) -> bytes`,
  `decode(bytes) -> bytearray`, `decode_block(bytes, bz, by, bx)`,
  `stream_q(bytes) -> float`, `is_lossless(bytes) -> bool`,
  `deblock(buf, nz, ny, nx, q)`, and for binary masks
  `mask_encode(bytes) -> bytes`, `mask_encode_lossless(bytes) -> bytes`,
  `mask_info(bytes) -> 64 | 128 | None`,
  `mask_decode_stored(bytes) -> bytearray` (the stored grid: 64³ for the 2×
  mode, 128³ for the lossless one), and for probability maps
  `surface_encode(bytes, q, threshold=128) -> bytes`, `surface_info(bytes)`, and for
  label volumes `labels_encode(bytes) -> bytes`.
- typed chunks (format revisions 5 and 6): `encode_typed(buf, dtype, q=0, predict=False) -> bytes`,
  `decode_typed(bytes, dtype, out=None)`, `decode_block_typed(bytes, bz, by, bx, dtype)`,
  `chunk_dtype(bytes) -> "uint8" | "uint16" | ...`, `dtype_size(dtype)`,
  `typed_encode_bound(dtype)`; `dtype` is a numpy name, type or dtype.
- `volcomp_zarr.VolcompCodec`: zarr ≥ 3 array→bytes codec registered as `"volcomp"`
  (`{"name": "volcomp", "configuration": {"q": 8}}`, or
  `{"mode": "mask"}` / `{"mode": "mask-lossless"}` for the two mask modes,
  `{"mode": "labels"}` for label volumes, `{"mode": "predict", "q": 0}` for sloping typed fields),
  uint8 and (through the typed modes) uint16 / int16 / uint32 / int32 / float32,
  128³ inner chunks;
  all-zero chunks are stored as missing when the array's fill value is 0.
  Needs `zarr>=3` and `numpy`.

**`q = 0` (`volcomp_zarr.Q_LOSSLESS`) is the lossless mode**: `VolcompCodec(q=0)`
reconstructs every chunk byte for byte and never stores more than the raw chunk
plus 8 bytes. Use it for class maps, masks and valid/occupancy flags — anything
where a value *is* the datum — and `q` in 1..255 for greyscale CT and
probability maps. The same `decode`/`decode_block` calls serve both; ask
`stream_q()` which one a chunk used. `q` outside `{0} ∪ [1, 255]` is rejected.

```python
import numpy as np, zarr, volcomp_zarr
from volcomp_zarr import VolcompCodec
z = zarr.create_array(store, shape=(256, 512, 512), chunks=(128, 128, 128),
                      dtype="uint8", serializer=VolcompCodec(q=0), fill_value=0)
z[:] = labels
assert np.array_equal(z[:], labels)   # exact
```

```sh
cmake --preset release && cmake --build --preset release --target volcomp_shim   # build/release/libvolcomp.so
VOLCOMP_LIB=build/release/libvolcomp.so python3 python/test_ctypes.py            # stdlib self-test
cp build/release/libvolcomp.so python/volcomp_zarr/ && pip install ./python[zarr]  # codec for zarr users
```

```python
import zarr, volcomp_zarr
a = zarr.open("volcomp/PHerc0343P/volumes/<volume>.zarr/0", mode="r")
block = a[1024:1152, 2048:2176, 512:640]
```

**Mask mode** (`VolcompCodec(mode="mask")`) takes each chunk as a binary mask
(nonzero = set), stores its 2×2×2 majority pool exactly, and decodes it
trilinearly interpolated back to 128³ as a continuous 0..255 field — 0.0057 bits
per voxel on real surface predictions. `q` is ignored. Reading needs nothing
special: `decode` handles mask chunks like any other.

```python
z = zarr.create_array(store, shape=(256, 512, 512), chunks=(128, 128, 128),
                      dtype="uint8", serializer=VolcompCodec(mode="mask"), fill_value=0)
z[:] = surface_mask                      # 0/255
field = z[0:128, 0:128, 0:128]           # 0..255, 255 at the mask's block centres
```

**Surface mode** (`VolcompCodec(mode="surface", q=64)`, optional
`threshold=128`) is for probability maps: the DCT codec plus a refinement that
keeps `value >= threshold` exact for every voxel (spec §13,
`docs/surface_mode.md`). `surface_encode(bytes, q, threshold=128)` and
`surface_info(bytes) -> (threshold, margin) | None` are the bytes-level calls; q is
in 2..255 and uses a flat step law, so surface q 48 is about the size of `q=16`.

```python
z = zarr.create_array(store, shape=shape, chunks=(128,) * 3, shards=(1024,) * 3, dtype="uint8",
                      serializer=VolcompCodec(mode="surface", q=64), compressors=None, fill_value=0)
```

**Typed arrays.** For a `uint16`, `int16`, `uint32`, `int32` or `float32` array
the same codec writes typed chunks (spec §14). `q = 0` is exact, bit for bit,
float NaN payloads included. `q > 0` is in value units: every element comes back
within `q / 2` of its source, guaranteed. Integer arrays use the step `floor(q)`,
and `floor(q) < 2` is exact. A float32 chunk holding a NaN or infinity is stored
exactly. The mask and surface modes stay uint8 only, and a uint8 array still takes
`q` in `{0} ∪ [1, 255]`; that check now runs when the array is created, since the
codec cannot know the dtype before then.

```python
z = zarr.create_array(store, shape=shape, chunks=(128,) * 3, shards=(1024,) * 3, dtype="uint16",
                      serializer=VolcompCodec(q=16), compressors=None, fill_value=0)
z[:] = (winding * 256).astype("uint16")   # every element decodes within 8 of its source
```

**A predictor a block** (`VolcompCodec(mode="predict", q=0)`) is the same with one of
eight predictors chosen for every 16³ block (spec §15): the same bound on the error,
0.73 of the size on dense winding volumes in `int32`, about half the speed. For smooth
fields with a slope; where it does not pay, a chunk is stored as without it. uint8
arrays refuse it.

**Label mode** (`VolcompCodec(mode="labels")`) stores uint8 volumes of few values that
lie in regions, exactly (spec §16): segmentations, kinds, bit flags. `q` is ignored. On
the kinds of a dense winding volume it takes 0.37 of the bytes of `q=0`, and it decodes
some 100 MB/s a core. A fill value other than 0 works as well: chunks of it alone are
stored as missing.

```python
g = zarr.create_group("winding.zarr")
kw = dict(shape=shape, chunks=(128,) * 3, shards=(1024,) * 3, compressors=None)
g.create_array("winding", dtype="int32", fill_value=0, serializer=VolcompCodec(mode="predict", q=0), **kw)
g.create_array("kinds", dtype="uint8", fill_value=5, serializer=VolcompCodec(mode="labels"), **kw)
```

Reading either needs nothing but volcomp 1.5.0 or later; an older one refuses the chunks.

`python/test_zarr_roundtrip.py` exercises the codec class itself (zarr ≥ 3 and
numpy required): lossless round trips through both the bytes API and a zarr v3
array on an all-zero chunk, a 3-class mask, a smooth SDF-like chunk and random
noise, the mask, label and surface modes, and the typed modes for every dtype, exact and
error-bounded, in sharded arrays.

```sh
uv venv /tmp/vcvenv && uv pip install --python /tmp/vcvenv/bin/python './python[zarr]'
cp build/release/libvolcomp.so python/volcomp_zarr/
/tmp/vcvenv/bin/python python/test_zarr_roundtrip.py
```
