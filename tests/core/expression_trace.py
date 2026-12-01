#!/usr/bin/env python3
#
# Authors: Christoph Lehner 2026
#
# Factor unaries (conj, transpose, adj) applied to an unevaluated trace
# expression (spin, color and full trace) commute with the trace: checked
# against a numpy reference for the expression alone, in a sum, and in a
# product with a matrix (where the trace has to be applied before the
# product).
#
import gpt as g
import numpy as np

grid = g.grid([4, 4, 4, 8], g.double)
rng = g.random("expression_trace")

A = rng.cnormal(g.mspincolor(grid))
B = rng.cnormal(g.mspincolor(grid))
C = rng.cnormal(g.mspincolor(grid))
nA, nB, nC = A[:], B[:], C[:]  # (site, s1, s2, c1, c2)


def np_trace(x, kind):
    # spin trace: color matrix, color trace: spin matrix, trace: complex
    return np.einsum({"spin": "nssab->nab", "color": "nstaa->nst", "full": "nssaa->n"}[kind], x)


def np_unary(x, u):
    if u == "conj":
        return x.conj()
    if x.ndim == 1:
        return x.conj() if u == "adj" else x
    x = x.transpose(0, 2, 1) if x.ndim == 3 else x.transpose(0, 2, 1, 4, 3)
    return x.conj() if u == "adj" else x


g_trace = {"spin": g.spin_trace, "color": g.color_trace, "full": g.trace}
g_unary = {"conj": g.conj, "transpose": g.transpose, "adj": g.adj}


def np_mul(x, y):
    # x times a spin-color matrix y; a complex x is a multiple of the identity,
    # a color (spin) matrix x is the identity in spin (color)
    if x.ndim == 1:
        return x[:, None, None, None, None] * y
    if x.ndim == 3:
        return np.einsum(("nab,nstbc->nstac" if x.shape[1] == 3 else "nst,ntrab->nsrab"), x, y)
    return np.einsum("nstab,ntrbc->nsrac", x, y)


def check(label, result, ref):
    eps = np.max(np.abs(result.reshape(ref.shape) - ref)) / np.max(np.abs(ref))
    g.message(f"{label}: {eps}")
    assert eps < 1e-14


for t in g_trace:
    for u in g_unary:
        ref = np_unary(np_trace(nA, t), u)
        refs = np_unary(np_trace(nA + 2.0j * nB, t), u)
        refp = np_mul(np_unary(np_trace(np_mul(nA, nB), t), u), nC)

        check(f"{u}({t}_trace(A))", g(g_unary[u](g_trace[t](A)))[:], ref)
        check(f"{u}({t}_trace(A + 2i B))", g(g_unary[u](g_trace[t](A + 2.0j * B)))[:], refs)
        e = g_unary[u](g_trace[t](A * B)) * C
        check(f"{u}({t}_trace(A B)) * C", g(e)[:], refp)

g.message("All tests passed")
