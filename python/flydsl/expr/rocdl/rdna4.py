# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

from ..._mlir import ir
from ..._mlir.dialects import fly as mlir_fly
from ..._mlir.dialects import llvm as mlir_llvm
from ..._mlir.dialects import rocdl as mlir_rocdl
from ...runtime.device import get_rocm_arch
from ..meta import dsl_loc_tracing
from ..numeric import BFloat16, Float16, Int16, Int32, Int64
from ..typing import Vector
from .utils import _check_numeric_type, normalize_s_waitcnt_field

__all__ = [
    "global_load_tr_b64",
    "global_load_tr_b128",
    "s_waitcnt",
]


def _global_load_tr(what, op, result_type, elem_bytes, src, elem_offset):
    # get_rocm_arch() is the compile target (FLYDSL_GPU_ARCH when set), not necessarily the installed device.
    arch = get_rocm_arch() or ""
    if not arch.startswith("gfx120"):
        # LLVM aborts the process in instruction selection for any other target, so fail here instead.
        raise ValueError(f"{what} is only available on gfx120* (RDNA4); target arch is {arch!r}.")
    ptr_ty = ir.Type.parse("!llvm.ptr<1>")
    base = mlir_fly.extract_aligned_pointer_as_index(ptr_ty, src.__extract_to_ir_values__()[0])
    addr = Int64(mlir_llvm.ptrtoint(Int64.ir_type, base)) + Int64(elem_offset) * elem_bytes
    return result_type(op(result_type.ir_type, mlir_llvm.inttoptr(ptr_ty, addr.ir_value())))


@dsl_loc_tracing
def global_load_tr_b128(src, elem_offset, dtype=Float16):
    """Transposing global load of 16-bit elements (``global_load_tr_b128``, gfx120* wave32).

    The whole wave cooperates: every lane passes the address of a 16-byte row and gets back 8 elements
    taken from 8 different lanes' rows. Slot ``j`` of lane ``L`` is element ``L % 8`` of the row whose
    address lane ``8 * (L // 8) + j`` passed.

    The hardware runs this on all 32 lanes whatever the execution mask is. Call it only where every lane
    is active (not under a per-lane ``if``), and give every lane a readable address.

    Args:
        src:         Global tensor to read from.
        elem_offset: Per-lane offset of the row in ``src``, in 16-bit elements.
        dtype:       ``Float16``, ``BFloat16`` or ``Int16``.

    Returns:
        ``Vector[dtype, 8]``.
    """
    _check_numeric_type("global_load_tr_b128", dtype, (Float16, BFloat16, Int16))
    return _global_load_tr("global_load_tr_b128", mlir_rocdl.global_load_tr_b128, Vector[dtype, 8], 2, src, elem_offset)


@dsl_loc_tracing
def global_load_tr_b64(src, elem_offset):
    """Transposing global load of 8-bit elements (``global_load_tr_b64``, gfx120* wave32).

    Every lane passes the address of an 8-byte row and gets back 8 bytes packed in two ``Int32``. Byte
    ``j`` of lane ``L`` is byte ``L % 8`` of the row whose address lane
    ``16 * (L // 16) + 8 * (j // 4) + 4 * ((L // 8) % 2) + j % 4`` passed.

    The execution-mask rule of :func:`global_load_tr_b128` applies here too.

    Args:
        src:         Global tensor to read from.
        elem_offset: Per-lane offset of the row in ``src``, in bytes.

    Returns:
        ``Vector[Int32, 2]``.
    """
    return _global_load_tr("global_load_tr_b64", mlir_rocdl.global_load_tr_b64, Vector[Int32, 2], 1, src, elem_offset)


def s_waitcnt(vmcnt=None, lgkmcnt=None, expcnt=None):
    """Emit a RDNA4/GFX120-encoded s_waitcnt operation.

    expcnt: [2:0]
    lgkmcnt: [9:4]
    vmcnt: [15:10]
    """
    vmcnt = normalize_s_waitcnt_field("vmcnt", vmcnt, 63)
    lgkmcnt = normalize_s_waitcnt_field("lgkmcnt", lgkmcnt, 63)
    expcnt = normalize_s_waitcnt_field("expcnt", expcnt, 7)
    return mlir_rocdl.s_waitcnt(vmcnt << 10 | lgkmcnt << 4 | expcnt)
