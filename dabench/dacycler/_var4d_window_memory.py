"""Memory tools of the compiled 4D-Var window: what it captures as constants,
what it needs on the device, and the checkpoint block chosen from that."""

import os
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np


def report_consts(fn: Callable, jitted: Callable, top: int = 15) -> Callable:
    """``jitted`` that, on its first call, prints the arrays the window
    captures as constants (``DABENCH_REPORT_CONSTS=1``): anything the window
    reaches through ``self`` or a closure instead of its arguments is built
    into the compiled program and its persistent-cache entry."""
    done = []

    def call(*args):
        if not done:
            done.append(1)
            consts = jax.make_jaxpr(fn)(*args).consts
            sizes = sorted(((int(np.asarray(c).nbytes), np.shape(c),
                             str(np.asarray(c).dtype)) for c in consts),
                           reverse=True)
            print(f"[window-consts] {len(sizes)} captured arrays, "
                  f"{sum(s for s, _, _ in sizes) / 1e6:.1f} MB in all; "
                  f"largest:", flush=True)
            for s, sh, dt in sizes[:top]:
                print(f"[window-consts]   {s / 1e6:9.2f} MB  {dt}  {sh}",
                      flush=True)
            report_memory(jitted, args, top)
        return jitted(*args)

    return call


def report_memory(jitted: Callable, args, top: int = 15) -> None:
    """Print the compiled window's memory analysis (arguments, outputs,
    temporaries) and its largest buffers, from the optimised HLO
    (``DABENCH_REPORT_CONSTS=1``): finds which array of the window needs
    the memory when it does not fit the device."""
    import re
    comp = jitted.lower(*args).compile()
    try:
        m = comp.memory_analysis()
        print("[window-memory] arguments %.2f GB, outputs %.2f GB, "
              "temporaries %.2f GB, generated code %.2f GB" % (
                  m.argument_size_in_bytes / 1e9, m.output_size_in_bytes / 1e9,
                  m.temp_size_in_bytes / 1e9,
                  m.generated_code_size_in_bytes / 1e9), flush=True)
    except Exception as e:  # noqa: BLE001 (backends without the analysis)
        print(f"[window-memory] no memory analysis: {e}", flush=True)
    nb = {"f64": 8, "f32": 4, "s32": 4, "pred": 1, "f16": 2, "bf16": 2,
          "s64": 8, "u32": 4, "u8": 1}
    seen = {}
    for line in comp.as_text().splitlines():
        mm = re.match(r"\s*(%?[\w.\-]+) = (\w+)\[([\d,]*)\]", line)
        if not mm or mm.group(2) not in nb or not mm.group(3):
            continue
        dims = [int(d) for d in mm.group(3).split(",")]
        size = int(np.prod(dims)) * nb[mm.group(2)]
        key = (mm.group(2), tuple(dims))
        if size > seen.get(key, (0, ""))[0]:
            op = line.split("=", 1)[1].strip().split("(")[0].split()[-1]
            seen[key] = (size, f"{mm.group(1)} {op}")
    big = sorted(((v[0], k, v[1]) for k, v in seen.items()), reverse=True)
    print("[window-memory] largest buffer shapes of the optimised HLO:",
          flush=True)
    for size, (dt, dims), name in big[:top]:
        print(f"[window-memory]   {size / 1e9:8.3f} GB  {dt}{list(dims)}  {name}",
              flush=True)


def auto_block(build: Callable, T: int, frac: float, chosen: Callable) -> Callable:
    """The jitted window with the TLM checkpoint block chosen on its first
    call: the longest block (a divisor of the ``T`` steps; ``T`` itself: a
    plain scan) whose compiled memory is within ``frac`` of the device limit.
    A longer block recomputes less.

    ``build(block)`` gives the window with that block as a NEW function object
    (jax.jit reuses the trace of a function it has seen); ``chosen(block)`` is
    told the choice. Compiling a window takes minutes, more than a longer block
    saves in one window: the plain scan is measured first (arguments + outputs
    + temporaries, XLA memory analysis) and used if it fits. Else two short
    blocks are measured, the memory fitted as a + c k, the predicted block
    measured itself, and a shorter one taken if it does not fit. The measured
    program is the one that runs: nothing is compiled twice.
    No device limit (CPU): a plain scan. No block fits: MemoryError.
    """
    state = {}

    def compiled(args, k):
        jitted = jax.jit(build(None if k == T else k))
        program = jitted.lower(*args).compile()
        m = program.memory_analysis()
        shapes = jax.tree_util.tree_map(jnp.shape, args)

        def run(*a):
            same = jax.tree_util.tree_map(jnp.shape, a) == shapes
            return (program if same else jitted)(*a)

        run.lower = jitted.lower    # (report_memory)
        return run, (m.argument_size_in_bytes + m.output_size_in_bytes
                     + m.temp_size_in_bytes)

    def choose(args):
        limit = (jax.devices()[0].memory_stats() or {}).get("bytes_limit")
        divs = [d for d in range(2, T + 1) if T % d == 0] or [T]
        if not limit:
            print("[tlm-block] auto: no device memory limit (CPU): plain scan", flush=True)
            chosen(None)
            return jax.jit(build(None))
        room, seen = frac * limit, {}

        def measure(k):
            if k not in seen:
                seen[k] = compiled(args, k)
            return seen[k][1]

        def use(k):
            sizes = ", ".join(f"{seen[d][1] / 1e9:.2f} GB at {d}" for d in sorted(seen))
            print(f"[tlm-block] auto: block {k} of {T} steps (measured {sizes}; limit {frac:.0%} of {limit / 1e9:.1f} GB)", flush=True)
            chosen(None if k == T else k)
            return seen[k][0]

        if measure(T) <= room:
            return use(T)
        left = [d for d in divs if d < T] or [T]
        k1, k2 = (min(left, key=lambda d: abs(d - x)) for x in (4, 24))
        a, b = (k1, measure(k1)), (k2, measure(k2))
        while left:
            c = (b[1] - a[1]) / max(b[0] - a[0], 1)
            fit = [d for d in left if seen.get(d, (0, a[1] + c * (d - a[0])))[1] <= room]
            if not fit:
                break
            k = max(fit)
            if measure(k) <= room:
                return use(k)
            left = [d for d in left if d < k]
            if k > a[0]:
                b = (k, seen[k][1])    # the line through the shortest block and the one that did not fit
        d = min(seen)
        raise MemoryError(f"[tlm-block] auto: no checkpoint block fits: {seen[d][1] / 1e9:.1f} GB at {d} steps, above {frac:.0%} of {limit / 1e9:.1f} GB")

    def call(*args):
        if "jit" not in state:
            state["jit"] = choose(args)
            if os.environ.get("DABENCH_REPORT_CONSTS"):
                report_memory(state["jit"], args)
        return state["jit"](*args)

    return call
