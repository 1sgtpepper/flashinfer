# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX, compile-time, and SASS structural contract tests for SM120 Sparse MLA sync.

Verifies without relying on undocumented SASS control-word bitfields:
  1. Official PTX ISA: ``AsyncBulkRing::Free::publish`` and
     ``AsyncSlotRelease::release`` emit ``fence.proxy.async...`` strictly before
     ``mbarrier.arrive`` / ``barrier.cta.arrive``, while generic-to-generic
     ``SlotRelease::release`` emits ``barrier.cta.arrive`` without a proxy fence.
  2. Compile-time ``AsyncBulkRing`` ``static_assert`` rejects elected-thread /
     elected-lane arrival counts (e.g. ``FreeArrivals=1`` or ``8``) while
     accepting full warp-multiple consumer counts.
  3. Compiled SM120 SASS (documented mnemonics/predicates only):
     - All 4 ``AsyncBulkRing`` decode/swapab families emit unpredicated
       all-thread ``SYNCS.ARRIVE...A1T0`` (rejecting elected-thread ``@P``
       arrives).
     - ``dsv4_fp8_splitkv_decode::decode`` emits zero indirect ``CALL.ABS``
       instructions (guarding against ``SM90_BULK_COPY_G2S`` cluster-scope
       mislowering on SM120).
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.attention.sparse_mla_test_utils import require_sm12x

_FN_RE = re.compile(r"^\s*Function\s*:\s*(\S+)")
_SYNC_ARRIVE_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(@!?U?P\d+\s+)?(SYNCS\.ARRIVE\S*)")
_CALL_ABS_RE = re.compile(r"/\*[0-9a-fA-F]+\*/\s+(?:@!?U?P\d+\s+)?CALL\.ABS\b")

_PTX_ENTRY_RE = re.compile(
    r"\.visible\s+\.entry\s+(\S+)\s*\([^)]*\)\s*\{(.*?)^\}",
    re.MULTILINE | re.DOTALL,
)

UNPREDICATED_RING_FAMILIES = (
    ("dsv32_fp8_decode", "sparse_mla_decode_dsv3_2_kernel"),
    ("dsv4_fp8_decode", "sparse_mla_decode_dsv4_kernel"),
    ("dsv4_nvfp4_decode", "sparse_mla_decode_dsv4_nvfp4_kernel"),
    ("fp8_prefill_swapab", "sparse_mla_prefill_swapab_kernel"),
)


def parse_ptx_entries(ptx_text: str) -> dict[str, list[str]]:
    """Map PTX ``.visible .entry`` names to non-directive instruction lines."""
    entries: dict[str, list[str]] = {}
    for m in _PTX_ENTRY_RE.finditer(ptx_text):
        name, body = m.group(1), m.group(2)
        insns = []
        for raw in body.splitlines():
            line = raw.split("//", 1)[0].strip()
            if not line or line.startswith(".") or line.endswith(":"):
                continue
            insns.append(line)
        entries[name] = insns
    return entries


def assert_ptx_fence_before_arrive(
    insns: list[str], arrive_prefix: str, *, expect_fence: bool
) -> None:
    """Assert ``arrive_prefix`` appears and is (or is not) preceded by ``fence.proxy.async``."""
    arrive_idx = [i for i, s in enumerate(insns) if arrive_prefix in s]
    assert arrive_idx, f"Expected {arrive_prefix!r} in PTX instructions"
    fence_idx = [i for i, s in enumerate(insns) if "fence.proxy.async" in s]
    if expect_fence:
        assert fence_idx, f"Expected fence.proxy.async before {arrive_prefix!r}"
        assert fence_idx[0] < arrive_idx[0], (
            f"fence.proxy.async (idx {fence_idx[0]}) must precede {arrive_prefix!r} "
            f"(idx {arrive_idx[0]})"
        )
    else:
        assert not fence_idx, (
            f"Unexpected fence.proxy.async in generic-to-generic release: {fence_idx}"
        )


def audit_sass_text(sass_text: str) -> dict[str, dict[str, int]]:
    """Inspect documented SASS predicates and ``CALL.ABS`` counts per family."""
    stats: dict[str, dict[str, int]] = {}
    cur_fam: str | None = None
    for line in sass_text.splitlines():
        fm = _FN_RE.match(line)
        if fm:
            sym = fm.group(1)
            cur_fam = None
            if "dsv4_fp8_splitkv_decode" in sym and "decode" in sym:
                cur_fam = "dsv4_fp8_splitkv_decode"
            elif "Dsv41MixedCacheDecodeSchedule" not in sym:
                for fam, pat in UNPREDICATED_RING_FAMILIES:
                    if pat in sym:
                        cur_fam = fam
                        break
            if cur_fam is not None:
                entry = stats.setdefault(
                    cur_fam,
                    {
                        "instances": 0,
                        "predicated_arrives": 0,
                        "unpredicated_arrives": 0,
                        "call_abs": 0,
                    },
                )
                entry["instances"] += 1
            continue

        if cur_fam is None:
            continue
        if _CALL_ABS_RE.search(line):
            stats[cur_fam]["call_abs"] += 1
        sm = _SYNC_ARRIVE_RE.search(line)
        if sm and "A1T0" in sm.group(2):
            if sm.group(1):
                stats[cur_fam]["predicated_arrives"] += 1
            else:
                stats[cur_fam]["unpredicated_arrives"] += 1
    return stats


def audit_shared_object(so_path: str) -> dict[str, dict[str, int]]:
    """Extract all SM120 cubins from ``so_path`` and aggregate per-family SASS stats."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.check_call(
            ["cuobjdump", "-xelf", "all", so_path],
            cwd=tmp,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        cubins = sorted(glob.glob(os.path.join(tmp, "*.sm_120*.cubin")))
        assert cubins, f"No SM120 cubins found in {so_path}"

        merged: dict[str, dict[str, int]] = {}
        for cb in cubins:
            sass = subprocess.check_output(["cuobjdump", "-sass", cb], text=True)
            for fam, d in audit_sass_text(sass).items():
                agg = merged.setdefault(
                    fam,
                    {
                        "instances": 0,
                        "predicated_arrives": 0,
                        "unpredicated_arrives": 0,
                        "call_abs": 0,
                    },
                )
                for k in agg:
                    agg[k] += d[k]
        return merged


# ---------------------------------------------------------------------------
# CPU-runnable verifier self-tests
# ---------------------------------------------------------------------------


def test_ptx_verifier_enforces_fence_ordering():
    good = [
        "fence.proxy.async::generic.release.sync_restrict::shared::cluster::read.cluster;",
        "mbarrier.arrive.shared::cta.b64 state, [%r1];",
    ]
    assert_ptx_fence_before_arrive(good, "mbarrier.arrive", expect_fence=True)

    missing_fence = ["mbarrier.arrive.shared::cta.b64 state, [%r1];"]
    with pytest.raises(AssertionError):
        assert_ptx_fence_before_arrive(
            missing_fence, "mbarrier.arrive", expect_fence=True
        )

    wrong_order = list(reversed(good))
    with pytest.raises(AssertionError):
        assert_ptx_fence_before_arrive(
            wrong_order, "mbarrier.arrive", expect_fence=True
        )

    generic_only = ["barrier.cta.arrive 8, 256;"]
    assert_ptx_fence_before_arrive(
        generic_only, "barrier.cta.arrive", expect_fence=False
    )


def test_sass_verifier_detects_predicated_arrive_and_call_abs():
    sass = """
        Function : _Z30sparse_mla_decode_dsv3_2_kernelv
        /*0010*/ @!P1 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R20], RZ ;
        Function : _ZN10flashinfer16sparse_mla_sm12023dsv4_fp8_splitkv_decode6decodeEv
        /*0020*/ CALL.ABS.NOINC R14 ;
    """
    res = audit_sass_text(sass)
    assert res["dsv32_fp8_decode"]["predicated_arrives"] == 1
    assert res["dsv32_fp8_decode"]["unpredicated_arrives"] == 0
    assert res["dsv4_fp8_splitkv_decode"]["call_abs"] == 1


# ---------------------------------------------------------------------------
# PTX ISA & compile-time contract tests on pipeline headers (nvcc)
# ---------------------------------------------------------------------------


def _require_sm120_nvcc() -> tuple[str, Path]:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not available in PATH")
    from flashinfer.jit.cpp_ext import is_cuda_version_at_least

    if not is_cuda_version_at_least("12.9"):
        pytest.skip("SM120 PTX/compile-time checks require CUDA >= 12.9")
    repo_include = Path(__file__).resolve().parents[2] / "include"
    assert (
        repo_include
        / "flashinfer/attention/sparse_mla_sm120/pipeline/staged_pipeline.cuh"
    ).is_file()
    return nvcc, repo_include


def test_staged_pipeline_ptx_emits_proxy_fence_before_release(tmp_path: Path):
    nvcc, repo_include = _require_sm120_nvcc()
    src = tmp_path / "pipeline_ptx_check.cu"
    ptx_out = tmp_path / "pipeline_ptx_check.ptx"
    src.write_text(
        "#include <flashinfer/attention/sparse_mla_sm120/pipeline/staged_pipeline.cuh>\n"
        "using namespace flashinfer::sparse_mla_sm120::pipeline;\n"
        'extern "C" __global__ void check_async_bulk_free(uint64_t* b) {\n'
        "  AsyncBulkRing<2, 128>::Free::publish(b);\n"
        "}\n"
        'extern "C" __global__ void check_async_slot_release(int slot) {\n'
        "  AsyncSlotRelease<1, 5, 128, 256>::release(slot);\n"
        "}\n"
        'extern "C" __global__ void check_generic_slot_release(int slot) {\n'
        "  SlotRelease<8, 9, 128, 128>::release(slot);\n"
        "}\n"
    )
    proc = subprocess.run(
        [
            nvcc,
            "-std=c++17",
            "-arch=sm_120f",
            "-ptx",
            f"-I{repo_include}",
            str(src),
            "-o",
            str(ptx_out),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"nvcc -ptx failed:\n{proc.stderr}"

    entries = parse_ptx_entries(ptx_out.read_text())
    assert_ptx_fence_before_arrive(
        entries["check_async_bulk_free"], "mbarrier.arrive", expect_fence=True
    )
    assert_ptx_fence_before_arrive(
        entries["check_async_slot_release"], "barrier.cta.arrive", expect_fence=True
    )
    assert_ptx_fence_before_arrive(
        entries["check_generic_slot_release"], "barrier.cta.arrive", expect_fence=False
    )


def test_async_bulk_ring_rejects_elected_release_at_compile_time(tmp_path: Path):
    nvcc, repo_include = _require_sm120_nvcc()

    def compile_arrivals(arrivals: int) -> subprocess.CompletedProcess:
        src = tmp_path / f"check_arrivals_{arrivals}.cu"
        src.write_text(
            "#include <flashinfer/attention/sparse_mla_sm120/pipeline/staged_pipeline.cuh>\n"
            "__global__ void k(uint64_t* a, uint64_t* b) {\n"
            f"  using R = flashinfer::sparse_mla_sm120::pipeline::AsyncBulkRing<2, {arrivals}>;\n"
            "  R::init(a, b);\n"
            "  R::Free::publish(b);\n"
            "}\n"
        )
        return subprocess.run(
            [
                nvcc,
                "-std=c++17",
                "-arch=sm_120f",
                f"-I{repo_include}",
                "-c",
                str(src),
                "-o",
                str(tmp_path / f"check_arrivals_{arrivals}.o"),
            ],
            capture_output=True,
            text=True,
        )

    for bad_arrivals in (1, 8):
        proc = compile_arrivals(bad_arrivals)
        assert proc.returncode != 0, (
            f"Expected AsyncBulkRing<2, {bad_arrivals}> to fail compile"
        )
        assert (
            "Every reading consumer thread must directly release an async-bulk slot"
            in (proc.stderr + proc.stdout)
        )

    ok = compile_arrivals(128)
    assert ok.returncode == 0, (
        f"Expected AsyncBulkRing<2, 128> to compile:\n{ok.stderr}"
    )


# ---------------------------------------------------------------------------
# Compiled SM120 binary SASS contract checks (documented mnemonics only)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sm120_sparse_mla_sass_audit() -> dict[str, dict[str, int]]:
    require_sm12x()
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not available in PATH")

    from flashinfer.jit.mla import gen_sparse_mla_sm120_module

    spec = gen_sparse_mla_sm120_module()
    spec.build_and_load()
    so_path = spec.get_library_path()
    assert so_path.is_file(), (
        f"Could not locate compiled sparse_mla_sm120 binary at {so_path}"
    )
    return audit_shared_object(str(so_path))


@pytest.mark.parametrize("family", [f for f, _ in UNPREDICATED_RING_FAMILIES])
def test_async_bulk_ring_kernels_use_unpredicated_all_thread_arrive(
    sm120_sparse_mla_sass_audit: dict[str, dict[str, int]], family: str
):
    assert family in sm120_sparse_mla_sass_audit
    stats = sm120_sparse_mla_sass_audit[family]
    assert stats["instances"] > 0
    assert stats["predicated_arrives"] == 0, (
        f"{family}: {stats['predicated_arrives']} predicated SYNCS.ARRIVE...A1T0 "
        "instructions detected (elected-thread async-bulk release)"
    )
    assert stats["unpredicated_arrives"] >= stats["instances"]


def test_splitkv_decode_has_no_sm90_call_abs_mislowering(
    sm120_sparse_mla_sass_audit: dict[str, dict[str, int]],
):
    assert "dsv4_fp8_splitkv_decode" in sm120_sparse_mla_sass_audit
    stats = sm120_sparse_mla_sass_audit["dsv4_fp8_splitkv_decode"]
    assert stats["instances"] > 0
    assert stats["call_abs"] == 0, (
        f"dsv4_fp8_splitkv_decode: {stats['call_abs']} indirect CALL.ABS "
        "instructions detected (SM90_BULK_COPY_G2S cluster-scope mislowering)"
    )
