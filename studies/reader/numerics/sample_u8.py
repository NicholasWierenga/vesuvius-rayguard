"""Exact byte trilinear sampling from local CT arrays with global float32 rays."""

import ctypes as ct
import os
from pathlib import Path
import numpy as np

LIB = (
    Path(__file__)
    .resolve()
    .with_name("sample_u8.dll" if os.name == "nt" else "sample_u8.so")
)
_native = ct.CDLL(str(LIB))
_ptr, _i = ct.c_void_p, ct.c_int64
_native.ray_u8.argtypes = [
    _ptr,
    _i,
    _i,
    _i,
    _ptr,
    _ptr,
    _ptr,
    _ptr,
    _ptr,
    _i,
    _i,
    _ptr,
    _ptr,
]
_native.ray_u8.restype = None


def _array(x, dtype):
    return np.require(x, dtype=dtype, requirements=["C", "A"])


def sample_u8(ct, origin_zyx, p, d, offsets, valid):
    """Return (byte layers, support mask), each of shape (D,H,W).

    The local CT block has integer global ZYX origin, the two ray arrays
    contain global XYZ values, and the signed depths are in native voxels.
    Pixels with partial footprint retain the in-bounds contribution but have
    false support. Geometrically invalid rays return zero and false.
    """
    vol = np.asarray(ct)
    if vol.ndim != 3 or vol.dtype != np.uint8 or not all(vol.shape):
        raise ValueError("Expected nonempty uint8 CT in ZYX order")
    vol = _array(vol, np.uint8)
    origin = np.asarray(origin_zyx)
    if (
        origin.shape != (3,)
        or origin.dtype.kind not in "iu"
        or any(abs(int(x)) > 2**40 for x in origin)
    ):
        raise ValueError("Expected three bounded integer origin values in ZYX")
    origin = _array(origin, np.int64)
    p, d = _array(p, np.float32), _array(d, np.float32)
    t = _array(offsets, np.float32)
    if p.ndim != 3 or p.shape[-1] != 3 or p.shape != d.shape:
        raise ValueError("Expected matched H by W by 3 XYZ rays")
    if t.ndim != 1 or not np.isfinite(t).all():
        raise ValueError("Expected finite signed offsets")
    ok = np.ones(p.shape[:-1], bool) if valid is None else _array(valid, np.bool_)
    if ok.shape != p.shape[:-1]:
        raise ValueError("Expected matching HW validity")
    out = np.empty((len(t), *ok.shape), dtype=np.uint8)
    support = np.empty_like(out, dtype=np.bool_)
    _native.ray_u8(
        vol.ctypes.data,
        *vol.shape,
        origin.ctypes.data,
        p.ctypes.data,
        d.ctypes.data,
        t.ctypes.data,
        ok.ctypes.data,
        ok.size,
        len(t),
        out.ctypes.data,
        support.ctypes.data,
    )
    return out, support
