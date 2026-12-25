"""General-purpose weight-circuit gadgets.

These were carried in the upstream Qwenputer tree under the ``chipformer.rv``
package, but none of them is RV32-specific: a carry-lookahead adder, a
decimal-limb mapper, a counter head and a thermometer encoder are ordinary
weight-circuit building blocks.  The RASM machine and the Qwen front compiler
both rely on them.

Vendored from Qwenputer (MIT licence, see ``qwenputer/LICENSE``), originally
``chipformer/rv/core.py`` and ``chipformer/rv/limb.py``.

Nothing here changes the arithmetic: the FP32 accumulation order and the
bit-level formulas are preserved exactly, so circuits built with these
gadgets stay bit-identical to the ones the shipped weights were compiled from.
"""

from __future__ import annotations

from .prims import from_bits, thead


__all__ = [
    "add_nibbles",
    "stage1_digits",
    "adder_stage2",
    "fn_bits",
    "bit_indices",
    "lits_of",
    "counter",
    "thermo",
]


# --------------------------------------------------------------------------
# Carry-lookahead addition (vendored from chipformer/rv/core.py)
# --------------------------------------------------------------------------

def adder_stage2(c, g, p_, d, n_nib, name):
    """Result bits of a carry-lookahead add from per-nibble generate / propagate / digit bits;
    also the carry out of the top nibble."""
    one = c.one

    def carry_sources(k):
        """Mutually exclusive literal sets, one of them true iff a carry enters nibble k."""
        return [[g[j]] + p_[j + 1:k] for j in range(k)]

    r = []
    for k in range(n_nib):
        for b in range(4):
            terms = c.t_and([d[k][b]])
            for src in carry_sources(k):
                low = d[k][:b]
                terms += c.t_and(src + low + [one - d[k][b]])
                terms += c.t_and(src + low + [d[k][b]], -1)
            r.append(c.node(terms, f"{name}.r{4 * k + b}"))
    cout = c.node([t for src in carry_sources(n_nib) for t in c.t_and(src)], f"{name}.cout")
    return r, cout


def stage1_digits(c, sums, name, hi):
    """Generate, propagate and digit bits of nibble sums; sums[k] = [(int Expr, literals)]."""
    g, p_, d = [], [], []
    for k, forms in enumerate(sums):
        gt, pt, dt = [], [], [[] for _ in range(4)]
        for s, lits in forms:
            gt += c.t_ge(s, 16, 0, hi, lits=lits)
            pt += c.t_eq(s, 15, 0, hi, lits=lits)
            for b in range(4):
                for theta in range(1, hi + 1):
                    dd = (theta % 16 >> b & 1) - ((theta - 1) % 16 >> b & 1)
                    if dd:
                        dt[b] += c.t_ge(s, theta, 0, hi, dd, lits=lits)
        g.append(c.node(gt, f"{name}.g{k}"))
        p_.append(c.node(pt, f"{name}.p{k}"))
        d.append([c.node(dt[b], f"{name}.d{k}.{b}") for b in range(4)])
    return g, p_, d


def add_nibbles(c, a_bits, b_bits, n_nib, lits, name):
    """A plain carry-lookahead add of two bit vectors (n_nib nibbles), gated by literals."""
    sums = [[(from_bits(a_bits[4 * k:4 * k + 4]) + from_bits(b_bits[4 * k:4 * k + 4]), lits)]
            for k in range(n_nib)]
    g, p_, d = stage1_digits(c, sums, name, 30)
    r, _ = adder_stage2(c, g, p_, d, n_nib, name)
    return r


# --------------------------------------------------------------------------
# Decimal limb mapping (vendored from chipformer/rv/limb.py)
# --------------------------------------------------------------------------

def lits_of(bits, v):
    return [b if v >> i & 1 else 1 - b for i, b in enumerate(bits)]


def fn_bits(c, z, lo, hi, f, n, name, lits=()):
    """Bits of f(z) for integer z in [lo, hi], by thresholds at the flips."""
    terms = [[] for _ in range(n)]
    for b in range(n):
        if f(lo) >> b & 1:
            terms[b] += c.t_and(list(lits)) if lits else c.t_const(1)
        for theta in range(lo + 1, hi + 1):
            dd = (f(theta) >> b & 1) - (f(theta - 1) >> b & 1)
            if dd:
                terms[b] += c.t_ge(z, theta, lo, hi, dd, lits=list(lits))
    return terms


def bit_indices(bits):
    """IR dim index of each one-dim bit expression."""
    return [next(iter(e.terms)) for e in bits]


# --------------------------------------------------------------------------
# Counter and thermometer heads (vendored from chipformer/rv/core.py)
# --------------------------------------------------------------------------

def counter(c, name, reset, step):
    """A 2^-k counter head: k = the `step` tokens since the latest `reset` token (0 there)."""
    one = c.one
    ((x,),) = thead(c, name, {0: reset, 1: one - reset}, {0: one - reset, 1: one - reset},
                    [{"data": {2: reset}, "ref": one - reset,
                      "a": 110 * step + 238 * reset}], tiny=2.0**-90)
    if hasattr(c, "tables") and isinstance(c.tables, dict):
        c.tables[name] = c.nodes[-1]
    c.nodes[-1].levels = "decay"  # a snapshot mid-count holds 2^-k
    return x


def thermo(c, x, reset, n, name):
    """[k > m] for m < n, from x = 2^-k (0 at reset tokens)."""
    one = c.one
    return [c.node([(1, one - reset, 7 * one - 8 * 2**m * x),
                    (-1, one - reset, 6 * one - 8 * 2**m * x)], f"{name}>{m}")
            for m in range(n)]
