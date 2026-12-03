"""Address-based cache prefetch intrinsics for the PPU backend.

Ported from the CUDA front end (tilelang/cuda/language/prefetch.py). The global
L2 form and the global L1 form have hardware instructions. Eviction policies,
the local L1 form and the uniform-L1 variant have no distinct PPU encoding, so
they are rejected.
"""

from typing import Literal

import warnings

from tvm import tirx

from tilelang.utils.language import is_global

__all__ = ["prefetch_l1", "prefetch_l2", "prefetchu_l1"]


def prefetchu_l1(addr: tirx.BufferLoad) -> tirx.Call:
    """Prefetch into L1 (alias of :func:`prefetch_l1` on PPU).

    PPU has no separate uniform L1 prefetch encoding: both the uniform and the
    global L1 asm forms lower to the same machine instruction
    (vmem.prefetch.b32.kp1). Calling this API therefore emits a plain global L1
    prefetch and raises a warning about the lack of a distinct uniform path.
    """
    if not is_global(addr):
        raise ValueError(f"prefetchu_l1 on PPU requires global memory, got scope={addr.buffer.scope()}")
    warnings.warn(
        "prefetchu_l1 on PPU lowers to a global L1 prefetch (vmem.prefetch.b32.kp1); there is no separate uniform L1 path.",
        UserWarning,
        stacklevel=2,
    )
    return prefetch_l1(addr)


def prefetch_l1(addr: tirx.BufferLoad) -> tirx.Call:
    """Prefetch the global memory cache line containing ``addr`` into L1.

    Only the global form is supported: PPU has no local L1 prefetch encoding.
    """
    if not is_global(addr):
        raise ValueError(f"prefetch_l1 on PPU requires global memory, got scope={addr.buffer.scope()}")

    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.prefetch_l1"),
        tirx.address_of(addr),
        True,
    )


def prefetch_l2(
    addr: tirx.BufferLoad,
    eviction_policy: Literal["evict_normal", "evict_last"] | None = None,
) -> tirx.Call:
    """Prefetch the global memory cache line containing ``addr`` into L2.

    Args:
        addr: A global buffer element, such as ``x[i]``. Only its address is used.
        eviction_policy: Must be None on PPU. Eviction policies are not supported:
            the toolchain drops the policy suffix and degrades the prefetch to
            the L1 path, so any non-None policy is rejected.

    Returns:
        A call to the L2 prefetch intrinsic. Prefetch is a performance hint and
        does not guarantee cache residency or synchronize memory accesses.
    """
    if eviction_policy is not None:
        raise ValueError(f"prefetch_l2 on PPU does not support eviction_policy, got {eviction_policy!r}")
    if not is_global(addr):
        raise ValueError(f"prefetch_l2 on PPU requires global memory, got scope={addr.buffer.scope()}")

    return tirx.call_intrin(
        "void",
        tirx.op.Op.get("tl.prefetch_l2"),
        tirx.address_of(addr),
        -1,
        True,
    )
