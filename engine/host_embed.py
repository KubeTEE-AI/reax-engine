# SPDX-License-Identifier: MIT
"""Embedding tables in pinned host RAM, read by the GPU without a host sync (hfdi-speed-20261125, memory only).

`HostTable(weight)` keeps a (vocab, hidden) table in page-locked host memory. `lookup(ids)` gathers the rows of a device id
tensor with one Triton kernel that loads them straight from host memory over PCIe (CUDA unified addressing: pinned host
memory is device-addressable), so nothing waits for the host and the CPU keeps queueing kernels ahead (an `ids.cpu()`
gather stalls the pipeline once per step). A row is copied bit for bit; `probe()` checks it against a host-side gather and
the caller refuses the table if they differ. Where the driver/Triton refuse the host pointer, `lookup` falls back to the
synchronous host gather (same values, slower).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _gather_rows(tab_ptr, ids_ptr, out_ptr, D: tl.constexpr, BLOCK: tl.constexpr):
        r = tl.program_id(0)
        c = tl.program_id(1)
        row = tl.load(ids_ptr + r).to(tl.int64)
        offs = c * BLOCK + tl.arange(0, BLOCK)
        m = offs < D
        v = tl.load(tab_ptr + row * D + offs, mask=m)
        tl.store(out_ptr + r.to(tl.int64) * D + offs, v, mask=m)
except ImportError:                                  # pragma: no cover
    triton = None


class _HostPtr:
    """Triton argument for a pinned host tensor (Triton accepts any object with data_ptr() and dtype)."""

    def __init__(self, t: torch.Tensor):
        self.t, self.dtype = t, t.dtype

    def data_ptr(self):
        return self.t.data_ptr()


class HostTable:
    BLOCK = 1024

    def __init__(self, weight: torch.Tensor, device):
        self.device = torch.device(device)
        self.table = weight.detach().to("cpu").contiguous().pin_memory()
        self.rows, self.dim = self.table.shape
        self.uva = triton is not None
        self._buf = None

    # ------------------------------------------------------------------------------------------------ paths
    def _uva(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        out = torch.empty((flat.numel(), self.dim), dtype=self.table.dtype, device=self.device)
        if flat.numel():
            grid = (flat.numel(), triton.cdiv(self.dim, self.BLOCK))
            _gather_rows[grid](_HostPtr(self.table), flat, out, D=self.dim, BLOCK=self.BLOCK)
        return out

    def _host(self, ids: torch.Tensor) -> torch.Tensor:
        idc = ids.reshape(-1).cpu()
        T = idc.numel()
        if self._buf is None or self._buf.shape[0] < T:
            self._buf = torch.empty((max(T, 16384), self.dim), dtype=self.table.dtype).pin_memory()
        buf = self._buf[:T]
        torch.index_select(self.table, 0, idc, out=buf)
        return buf.to(self.device, non_blocking=False)

    def lookup(self, ids: torch.Tensor) -> torch.Tensor:
        """(T, hidden) rows of the table for the ids (any shape, flattened), on the device."""
        return self._uva(ids) if self.uva else self._host(ids)

    def probe(self, n: int = 4096, seed: int = 20261125) -> dict:
        """Zero-copy gather vs host gather on random ids (incl. the first and last row); falls back to the host path if the
        zero-copy kernel is refused or differs."""
        g = torch.Generator().manual_seed(seed)
        ids = torch.cat([torch.tensor([0, self.rows - 1]), torch.randint(0, self.rows, (n,), generator=g)])
        ref = torch.index_select(self.table, 0, ids)
        rec = {"rows": int(self.rows), "dim": int(self.dim), "probe_ids": int(ids.numel())}
        if self.uva:
            try:
                got = self._uva(ids.to(self.device)).cpu()
                ok = torch.equal(got.view(torch.int16) if got.dtype == torch.bfloat16 else got,
                                 ref.view(torch.int16) if ref.dtype == torch.bfloat16 else ref)
                rec["uva"] = bool(ok)
                if not ok:
                    self.uva = False
            except Exception as e:          # noqa: BLE001  (driver / Triton refused the host pointer)
                rec["uva_error"] = f"{type(e).__name__}: {str(e)[:160]}"
                self.uva = False
        rec["path"] = "zero-copy" if self.uva else "host-gather"
        return rec
