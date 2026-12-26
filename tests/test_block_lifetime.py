"""Regression for retained per-block arrays during long streamed renders."""
import gc
import sys
import weakref

import numpy as np
import pytest

from rayguard.render import _read


@pytest.mark.skipif(sys.implementation.name != 'cpython', reason='Tests immediate CPython reference counting')
def test_read_releases_recursive_block_without_cyclic_gc():
    # A large virtual CT crop triggers recursive splitting without allocating it.
    ct = np.broadcast_to(np.uint8(7), (400,400,400))
    p = np.array([[[10,10,10],[390,10,10]], [[10,390,390],[390,390,390]]], 'f')
    d = np.zeros_like(p)
    d[...,2] = 1
    valid = np.ones(p.shape[:2], bool)
    offsets = np.arange(-1,2,dtype='f')
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        stack, inside = _read(ct, (0,0,0), p, d, valid, offsets)
        assert inside.all() and np.all(stack == 7)
        refs = weakref.ref(stack), weakref.ref(inside)
        del stack, inside
        assert all(ref() is None for ref in refs)
    finally:
        if was_enabled:
            gc.enable()
