#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 FlyDSL Project Contributors

"""``fx.rocdl.rdna4.global_load_tr_b64`` / ``global_load_tr_b128`` on the device: which lane's row each slot comes from."""

import pytest

try:
    import torch
except ImportError:
    torch = None

if torch is None or not torch.cuda.is_available():
    pytest.skip("CUDA/ROCm not available", allow_module_level=True)

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.rocdl import rdna4
from flydsl.runtime.device import get_rocm_arch

pytestmark = [pytest.mark.l2_device, pytest.mark.rocm_lower]

IS_GFX120 = (get_rocm_arch() or "").startswith("gfx120")
gfx120_only = pytest.mark.skipif(not IS_GFX120, reason="global_load_tr_b64/b128 are gfx120* instructions")

WAVE = 32
ROW_ELEMS = 8  # both instructions return 8 elements per lane and read 8 per row
ROW_PITCH = 24  # rows are padded and placed out of order, so each lane's address has to be used


def row_of_lane(lane):
    return (lane * 13 + 5) % WAVE


def src_lane_b128(lane, slot):
    return 8 * (lane // 8) + slot


def src_lane_b64(lane, slot):
    return 16 * (lane // 16) + 8 * (slot // 4) + 4 * ((lane // 8) % 2) + slot % 4


def run(kernel, torch_dtype, out_elems):
    """Run one wave; row ``row_of_lane(L)`` holds ``L * 8 + element`` so every value names its source."""
    src = torch.full((WAVE * ROW_PITCH,), -1, dtype=torch_dtype)
    for lane in range(WAVE):
        base = row_of_lane(lane) * ROW_PITCH
        src[base : base + ROW_ELEMS] = torch.arange(lane * 8, lane * 8 + ROW_ELEMS, dtype=torch_dtype)
    offs = torch.tensor([row_of_lane(lane) * ROW_PITCH for lane in range(WAVE)], dtype=torch.int32)
    out = torch.zeros((WAVE, out_elems), dtype=torch.int32, device="cuda")

    @flyc.jit
    def launch(a: fx.Tensor, o: fx.Tensor, r: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        kernel(a, o, r).launch(grid=(1, 1, 1), block=(WAVE, 1, 1), stream=stream)

    launch(src.cuda(), offs.cuda(), out, stream=torch.cuda.current_stream())
    torch.cuda.synchronize()
    return out.cpu()


@gfx120_only
def test_global_load_tr_b128_lane_map():
    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def kernel(a: fx.Tensor, offs: fx.Tensor, out: fx.Tensor):
        tid = fx.thread_idx.x
        v = rdna4.global_load_tr_b128(a, offs[tid], fx.Int16)
        for j in fx.range_constexpr(ROW_ELEMS):
            out[tid, j] = fx.Int32(v[j])

    got = run(kernel, torch.int16, ROW_ELEMS)
    want = torch.tensor([[src_lane_b128(lane, j) * 8 + lane % 8 for j in range(8)] for lane in range(WAVE)])
    assert torch.equal(got, want)


@gfx120_only
def test_global_load_tr_b64_lane_map():
    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def kernel(a: fx.Tensor, offs: fx.Tensor, out: fx.Tensor):
        tid = fx.thread_idx.x
        v = rdna4.global_load_tr_b64(a, offs[tid])
        out[tid, 0] = v[0]
        out[tid, 1] = v[1]

    got = run(kernel, torch.uint8, 2).numpy().astype("<i4").view("u1").reshape(WAVE, 8)
    want = [[src_lane_b64(lane, j) * 8 + lane % 8 for j in range(8)] for lane in range(WAVE)]
    assert got.tolist() == want


@gfx120_only
def test_global_load_tr_b128_rejects_other_widths():
    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def kernel(a: fx.Tensor, offs: fx.Tensor, out: fx.Tensor):
        out[fx.thread_idx.x, 0] = fx.Int32(rdna4.global_load_tr_b128(a, 0, fx.Float32)[0])

    with pytest.raises(ValueError, match="global_load_tr_b128 has no instruction for Float32"):
        run(kernel, torch.int16, ROW_ELEMS)


@pytest.mark.skipif(IS_GFX120, reason="checks the error raised for other targets")
def test_global_load_tr_rejected_off_gfx120():
    @flyc.kernel(known_block_size=[WAVE, 1, 1])
    def kernel(a: fx.Tensor, offs: fx.Tensor, out: fx.Tensor):
        out[fx.thread_idx.x, 0] = rdna4.global_load_tr_b64(a, 0)[0]

    with pytest.raises(ValueError, match="only available on gfx120"):
        run(kernel, torch.uint8, 2)
