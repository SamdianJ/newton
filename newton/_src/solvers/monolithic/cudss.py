# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional cuDSS 0.6 binding for a single, explicit FP32 SPD system."""

import ctypes
import sys
import weakref
from contextlib import ExitStack
from functools import lru_cache

import warp as wp


class CudssError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_cudss():
    """Return the supported CUDA 12 library, or None when unavailable."""
    name = "cudss64_0.dll" if sys.platform == "win32" else "libcudss.so.0"
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return None
    ptr, integer, size = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    output, dim = ctypes.POINTER(ptr), ctypes.c_int64
    lib.cudssGetProperty.argtypes = [integer, ctypes.POINTER(integer)]
    version = []
    for property_id in (0, 1):
        value = integer()
        if lib.cudssGetProperty(property_id, ctypes.byref(value)):
            return None
        version.append(value.value)
    # MatrixCreateCsr's index-type signature changed in later releases.
    if version != [0, 6]:
        return None
    signatures = {
        "Create": [output],
        "Destroy": [ptr],
        "SetStream": [ptr, ptr],
        "ConfigCreate": [output],
        "ConfigDestroy": [ptr],
        "DataCreate": [ptr, output],
        "DataDestroy": [ptr, ptr],
        "DataGet": [ptr, ptr, integer, ptr, size, ctypes.POINTER(size)],
        "DataSet": [ptr, ptr, integer, ptr, size],
        "MatrixCreateDn": [output, dim, dim, dim, ptr, integer, integer],
        "MatrixCreateCsr": [output, dim, dim, dim, ptr, ptr, ptr, ptr, integer, integer, integer, integer, integer],
        "MatrixDestroy": [ptr],
        "Execute": [ptr, integer, ptr, ptr, ptr, ptr, ptr],
    }
    for name, args in signatures.items():
        function = getattr(lib, f"cudss{name}")
        function.argtypes = args
        function.restype = integer
    return lib


def _check(status, operation):
    if status:
        raise CudssError(f"cuDSS {operation} failed with status {status}")


def _release(device, resources):
    with wp.ScopedDevice(device):
        resources.close()


class SparseCholesky:
    """Own one symbolic analysis and its matrix descriptors on the current Warp stream."""

    ANALYZE = 3
    FACTOR = 4
    REFACTOR = 8
    SOLVE = 112

    def __init__(self, library, offsets, columns, values, rhs, solution):
        self.lib = library
        self.device = rhs.device
        # cuDSS keeps the pointers stored in the matrix descriptors.
        self.arrays = (offsets, columns, values, rhs, solution)
        with ExitStack() as resources:

            def acquire(create, destroy, *before, after=()):
                handle = ctypes.c_void_p()
                _check(create(*before, ctypes.byref(handle), *after), create.__name__)
                resources.callback(destroy, *before, handle)
                return handle

            self.handle = acquire(library.cudssCreate, library.cudssDestroy)
            _check(library.cudssSetStream(self.handle, wp.get_stream(self.device).cuda_stream), "set stream")
            self.config = acquire(library.cudssConfigCreate, library.cudssConfigDestroy)
            self.data = acquire(library.cudssDataCreate, library.cudssDataDestroy, self.handle)
            # CUDA_R_32I, CUDA_R_32F, SPD, upper triangle, zero-based CSR.
            csr = (rhs.size, rhs.size, values.size, offsets.ptr, None, columns.ptr, values.ptr, 10, 0, 3, 2, 0)
            self.matrix = acquire(library.cudssMatrixCreateCsr, library.cudssMatrixDestroy, after=csr)
            self.rhs = acquire(
                library.cudssMatrixCreateDn, library.cudssMatrixDestroy, after=(rhs.size, 1, rhs.size, rhs.ptr, 0, 0)
            )
            self.solution = acquire(
                library.cudssMatrixCreateDn,
                library.cudssMatrixDestroy,
                after=(rhs.size, 1, rhs.size, solution.ptr, 0, 0),
            )
            self.close = weakref.finalize(self, _release, self.device, resources.pop_all())

    def execute(self, phase):
        status = self.lib.cudssExecute(self.handle, phase, self.config, self.data, self.matrix, self.solution, self.rhs)
        _check(status, f"phase {phase}")

    def valid(self):
        """Read asynchronous numerical status, clearing a failed factor before retry."""
        wp.synchronize_stream(wp.get_stream(self.device))
        value = ctypes.c_int()
        written = ctypes.c_size_t()
        _check(
            self.lib.cudssDataGet(
                self.handle, self.data, 0, ctypes.byref(value), ctypes.sizeof(value), ctypes.byref(written)
            ),
            "get info",
        )
        if value.value == 0:
            return True
        value.value = 0
        _check(
            self.lib.cudssDataSet(self.handle, self.data, 0, ctypes.byref(value), ctypes.sizeof(value)), "clear info"
        )
        return False
