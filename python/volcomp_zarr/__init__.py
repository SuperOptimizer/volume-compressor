"""zarr v3 codec "volcomp" (array -> bytes) for 128^3 chunks: uint8, and through the typed
modes (format revisions 5 and 6) uint16, int16, uint32, int32 and float32.

    import volcomp_zarr            # registers the codec with zarr >= 3
    z = zarr.open("…/volume.zarr/0")   # sharding_indexed(1024^3) -> volcomp(q) inner 128^3 chunks

The low-level binding (encode/decode/decode_block/deblock over bytes) lives in
volcomp_zarr._lib and needs only the standard library; the codec class below
needs zarr >= 3 and numpy and is skipped if they are not installed.
"""
from ._lib import (BLOCK_VOXELS, CHUNK_DIM, CHUNK_VOXELS, DTYPES, ENCODE_BOUND, LABELS_BOUND, MASK_DIM, MASK_LL_BOUND,
                   MASK_LL_DIM, MASK_LL_VOXELS, MASK_VOXELS, Q_LOSSLESS, SURFACE_BOUND, SURFACE_THRESHOLD,
                   TYPED_ENCODE_BOUND, VERSION, VolcompError, chunk_dtype, deblock, decode, decode_block,
                   decode_block_typed, decode_smooth, decode_typed, dtype_size, encode, encode_typed,
                   is_lossless, labels_encode, mask_decode_stored, mask_encode, mask_encode_lossless, mask_info, stream_q,
                   surface_encode, surface_info, typed_encode_bound)

__all__ = ["set_read_smoothing", "encode", "decode", "decode_block", "decode_smooth", "deblock", "stream_q", "is_lossless", "mask_encode",
           "mask_encode_lossless", "mask_info", "mask_decode_stored", "VolcompError", "VERSION",
           "ENCODE_BOUND", "Q_LOSSLESS", "CHUNK_DIM", "CHUNK_VOXELS", "BLOCK_VOXELS", "MASK_DIM",
           "MASK_VOXELS", "MASK_LL_DIM", "MASK_LL_VOXELS", "MASK_LL_BOUND", "VolcompCodec",
           "surface_encode", "surface_info", "SURFACE_BOUND", "SURFACE_THRESHOLD",
           "encode_typed", "decode_typed", "decode_block_typed", "chunk_dtype", "dtype_size",
           "typed_encode_bound", "DTYPES", "TYPED_ENCODE_BOUND", "labels_encode", "LABELS_BOUND"]

import math as _math
import os as _os

# Reader-side deblocking (decode_smooth), off by default. It is a property of the
# reader, not of the array, so it never goes into the stored codec metadata:
# set_read_smoothing(2.0) or VOLCOMP_SMOOTH=2 in the environment turns it on for
# every volcomp array this process reads (lossy and surface chunks; exact zeros kept).
_READ_SMOOTH = float(_os.environ.get("VOLCOMP_SMOOTH", "0") or 0)


def set_read_smoothing(strength=2.0):
    """Decode lossy/surface chunks with volcomp_decode_smooth at this strength (the
    gated face filter at strength x q, projected onto the stream's quantisation cells,
    masked-air zeros kept); None or 0 turns it off. Returns the previous setting."""
    global _READ_SMOOTH
    prev, _READ_SMOOTH = _READ_SMOOTH, float(strength or 0)
    return prev


try:  # zarr v3 codec registration (optional dependency)
    from dataclasses import dataclass, replace

    import numpy as np
    from zarr.abc.codec import ArrayBytesCodec
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.common import JSON, parse_named_configuration
    from zarr.registry import register_codec

    def _native(dtype):
        """the numpy dtype of a zarr data type (zarr >= 3.1 wraps them), in host byte order"""
        dt = np.dtype(dtype.to_native_dtype() if hasattr(dtype, "to_native_dtype") else dtype)
        return dt.newbyteorder("=")

    @dataclass(frozen=True)
    class VolcompCodec(ArrayBytesCodec):
        """{"name": "volcomp", "configuration": {"q": 8}} — 128^3 chunks.

        The array's data_type picks the codec. uint8: q = 0 (Q_LOSSLESS) is the exact codec
        and q in 1..255 the lossy DCT codec. uint16 / int16 / uint32 / int32 / float32: the
        typed modes, where q = 0 is exact and q > 0 (in value units, any size) bounds the error,
        |x - decoded| <= q / 2 for every element (float32 NaN / infinity chunks are kept exact;
        spec/format.md §14). The modes below are uint8 only.
        {"mode": "mask"} instead selects the binary MASK mode: the chunk is taken
        as a mask (nonzero = 1), its 2x2x2 majority pool is stored exactly, and
        decoding returns that grid trilinearly interpolated back to 128^3 as a
        continuous 0..255 field. {"mode": "mask-lossless"} stores the whole mask
        exactly instead, with the same coder, and decodes to 0/255 voxel for
        voxel. `q` is ignored in both mask modes.
        {"mode": "surface", "q": 16} selects the SURFACE mode for probability
        maps that consumers threshold: the DCT codec at q plus a refinement layer
        that keeps `value >= threshold` (default 128, i.e. p >= 0.5) exact for
        every voxel; optional "threshold" in 1..255.
        {"mode": "labels"} is for uint8 volumes of few values that lie in regions
        (segmentations, kinds, bit flags): exact, `q` ignored, mostly far smaller than
        q = 0 and slower to read (spec §16).
        {"mode": "predict", "q": 0} is the typed modes with a predictor chosen for every
        block, for smooth fields with a slope (winding numbers, distances): the same
        bound on the error, smaller chunks (spec §15). uint8 arrays refuse it.
        Reading either needs volcomp 1.5.0 or later; an older one refuses the chunks.
        """

        q: float = 8.0
        mode: str = "q"
        threshold: int = SURFACE_THRESHOLD
        is_fixed_size = False

        @classmethod
        def from_dict(cls, data: dict[str, JSON]) -> "VolcompCodec":
            _, cfg = parse_named_configuration(data, "volcomp", require_configuration=False)
            cfg = cfg or {}
            return cls(q=float(cfg.get("q", 8.0)), mode=str(cfg.get("mode", "q")),
                       threshold=int(cfg.get("threshold", SURFACE_THRESHOLD)))

        def to_dict(self) -> dict[str, JSON]:
            if self.mode in ("mask", "mask-lossless", "labels"):
                return {"name": "volcomp", "configuration": {"mode": self.mode, "q": 0}}
            if self.mode == "surface":
                cfg = {"mode": "surface", "q": self.q}
                if self.threshold != SURFACE_THRESHOLD:
                    cfg["threshold"] = self.threshold
                return {"name": "volcomp", "configuration": cfg}
            if self.mode == "predict":
                return {"name": "volcomp", "configuration": {"mode": "predict", "q": self.q}}
            return {"name": "volcomp", "configuration": {"q": self.q}}

        def __post_init__(self) -> None:
            if self.mode not in ("q", "mask", "mask-lossless", "surface", "labels", "predict"):
                raise ValueError('volcomp: mode must be "q", "mask", "mask-lossless", "surface", "labels" '
                                 f'or "predict", got {self.mode!r}')
            if self.mode in ("mask", "mask-lossless", "labels"):
                object.__setattr__(self, "q", 0.0)  # these have no quantiser
            elif self.mode == "surface":
                if not 2.0 <= self.q <= 255.0:
                    raise ValueError(f"volcomp: surface mode needs q in 2..255, got {self.q}")
                if not 1 <= self.threshold <= 255:
                    raise ValueError(f"volcomp: threshold must be 1..255, got {self.threshold}")
            elif not (_math.isfinite(self.q) and self.q >= 0.0):
                # the range depends on the array's dtype: checked in validate()
                raise ValueError(f"volcomp: q must be 0 (lossless) or positive, got {self.q}")

        def _check_dtype(self, dt) -> None:
            if dt.name == "uint8":
                if self.mode == "predict":
                    raise ValueError('volcomp: mode "predict" is for the typed dtypes, the array is uint8')
                if self.mode == "q" and not (self.q == 0.0 or 1.0 <= self.q <= 255.0):
                    raise ValueError(f"volcomp: q must be 0 (lossless) or 1..255 for uint8, got {self.q}")
                return
            if dt.name not in DTYPES:
                raise ValueError(f"volcomp codec supports {', '.join(DTYPES)} data, got {dt}")
            if self.mode not in ("q", "predict"):
                raise ValueError(f'volcomp: mode "{self.mode}" is uint8 only, the array is {dt}')

        def validate(self, *, shape, dtype, chunk_grid) -> None:  # noqa: D401
            self._check_dtype(_native(dtype))
            cs = tuple(chunk_grid.chunk_shape)
            if cs != (CHUNK_DIM,) * 3:
                raise ValueError(f"volcomp codec requires 128^3 (inner) chunks, got {cs}")

        def evolve_from_array_spec(self, array_spec: ArraySpec) -> "VolcompCodec":
            self._check_dtype(_native(array_spec.dtype))
            return self

        def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
            dt = _native(chunk_spec.dtype)
            if dt.name != "uint8":
                return typed_encode_bound(dt.name)
            return SURFACE_BOUND if self.mode == "surface" else ENCODE_BOUND

        async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer | None:
            dt = _native(chunk_spec.dtype)
            arr = np.ascontiguousarray(chunk_array.as_numpy_array(), dtype=dt)
            if arr.shape != (CHUNK_DIM,) * 3:
                raise ValueError(f"volcomp: chunk must be 128^3, got {arr.shape}")
            if dt.name != "uint8":
                # all-zero bytes (no -0.0) under an all-zero-bytes fill value -> stored as missing
                fill_zero = not np.array([chunk_spec.fill_value], dtype=dt).view(np.uint8).any()
                if fill_zero and not arr.view(np.uint8).any():
                    return None
                enc = encode_typed(arr, dt.name, self.q, predict=self.mode == "predict")
                return chunk_spec.prototype.buffer.from_bytes(enc)
            if not arr.any() and not chunk_spec.fill_value:
                return None  # all-zero chunk -> stored as missing (fill value is 0 too)
            raw = arr.tobytes()
            if self.mode == "mask":
                enc = mask_encode(raw)
            elif self.mode == "mask-lossless":
                enc = mask_encode_lossless(raw)
            elif self.mode == "labels":
                enc = labels_encode(raw)
            elif self.mode == "surface":
                enc = surface_encode(raw, self.q, self.threshold)
            else:
                enc = encode(raw, self.q)
            return chunk_spec.prototype.buffer.from_bytes(enc)

        async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
            dt = _native(chunk_spec.dtype)
            raw = chunk_bytes.as_numpy_array().tobytes()
            if dt.name != "uint8":
                out = np.empty((CHUNK_DIM,) * 3, dtype=dt)
                decode_typed(raw, dt.name, out.reshape(-1).view(np.uint8))
                return chunk_spec.prototype.nd_buffer.from_numpy_array(out)
            out = np.empty((CHUNK_DIM,) * 3, dtype=np.uint8)
            if _READ_SMOOTH > 0:
                decode_smooth(raw, _READ_SMOOTH, out.reshape(-1).view(np.uint8), zero_guard=True, gated=True)
            else:
                decode(raw, out.reshape(-1).view(np.uint8))
            return chunk_spec.prototype.nd_buffer.from_numpy_array(out)

    register_codec("volcomp", VolcompCodec)
except ImportError:  # zarr / numpy not installed: the bytes-level API still works
    VolcompCodec = None
