#!/usr/bin/env python3
#
# Authors: Christoph Lehner 2023
#
import gpt as g
import numpy as np

rng = g.random("test")

#####################################
# reverse AD tests
#####################################
for prec in [g.double]:
    grid = g.grid([4, 4, 4, 4], prec)
    g.message(f"Testing in precision {prec.__name__}")

    # first test pure reverse ad (backpropagation)
    rad = g.ad.reverse

    # create the compute graph for automatic differentiation
    a1 = rad.node(g.mspincolor(grid))
    a2 = rad.node(g.mspincolor(grid))
    b1 = rad.node(g.vspincolor(grid))
    b2 = rad.node(g.vspincolor(grid))
    x = rad.node(g.vspincolor(grid))
    t1 = rad.node(g.tensor(a1.value.otype))
    s1 = rad.node(g.complex(grid))
    s2 = rad.node(g.complex(grid))
    m1 = rad.node(g.mspin(grid))

    # s1 and s2 also enter expressions that do not list them as arguments
    rng.cnormal([s1.value, s2.value])

    # use additive group instead of matrix multiplication
    u1 = rad.node(g.mcolor(grid), infinitesimal_to_cartesian=False)

    # test group algebra
    A = rad.node(g.group.cartesian(g.mcolor(grid)), infinitesimal_to_cartesian=False)

    # relu without leakage
    relu = g.component.relu()

    # trig
    sin = g.component.sin
    cos = g.component.cos

    def real(x):
        return 0.5 * (x + g.adj(x))

    # test a few simple models
    nid = 0
    for c, learn_rate, args in [
        (g.group.inner_product(A, A) ** 4, 1e-3, [A]),
        (
            g.norm2(b1 + 1j * b2)
            + g.inner_product(a1 + 1j * a2, a1 - 1j * a2)
            + g.norm2(t1)
            + g.norm2(x),
            1e-1,
            [b1, b2, a1, a2, t1, x],
        ),
        (
            g.norm2(a1)
            + 3.0 * g.norm2(a2 * b1 + b2 + t1 * x)
            + g.inner_product(b1 + 1j * b2, b1 + 1j * b2),
            1e-1,
            [b1, b2, a1, a2, t1, x],
        ),
        (
            g.norm2(relu(a2 * relu(a1 * x + b1) + g.adj(t1 * x + b2)) - x * cos(s1) * sin(s2)),
            1e-1,
            [b1, b2, a1, a2, t1, x],
        ),
        (
            g.norm2(
                2.0 * a2 * t1 * a1 * relu(a1 * x + b1)
                - 3.5 * a2 * b2 * g.trace(a1)
                - 1.5 * g.color_trace(a1) * a2 * b2
                + 2.5 * a2 * g.spin_trace(a1) * b2
                + t1 * g.cshift(a1 * x, 1, -1)
            ),
            1e-1,
            [b1, b2, a1, a2, t1, x],
        ),
        (g.sum(g.trace(g.matrix.exp(a1))).real, 1e-1, [a1]),
        (g.norm2(s1 * x + s2 * x), 1e-1, [s1, s2, x]),
        (g.norm2((s1 + s2) * x), 1e-1, [s1, s2, x]),
        (g.norm2(s1 + s2), 1e-1, [s1, s2]),
        (g.norm2(s1 * s2), 1e-1, [s1, s2]),
        (g.norm2((s1 * s2) * x), 1e-1, [s1, s2, x]),
        (g.norm2(u1 * x), 1e-1, [x, u1]),
        (g.norm2(m1 * x + u1 * x), 1e-1, [m1, x, u1]),
        (
            g.norm2(
                g.qcd.gauge.project.traceless_anti_hermitian(u1 * u1)
                + 2.0 * g.qcd.gauge.project.traceless_hermitian(u1 * g.adj(u1) * u1)
            ),
            1e-1,
            [u1],
        ),
    ]:
        # randomize values
        rng.cnormal([vv.value for vv in args])

        # string representation
        assert type(str(c)) == str

        # get gradient for real and imaginary part
        for ig, part in [(1.0, lambda x: x.real), (1.0j, lambda x: x.imag)]:
            v0 = c(initial_gradient=ig)

            # numerically test derivatives
            eps = 1e-6
            g.message(
                f"Numerical derivatives of expression {nid} with eps = {eps} with initial gradient {ig}"
            )
            for var in args:
                lt = rng.normal(var.value.new())
                var.value += lt * eps
                v1 = part(c(with_gradients=False))
                var.value -= 2 * lt * eps
                v2 = part(c(with_gradients=False))
                var.value += lt * eps

                num_result = (v1 - v2) / eps / 2.0
                ad_result = g.inner_product(lt, var.gradient).real
                err = abs(num_result - ad_result) / (abs(num_result) + abs(ad_result) + grid.gsites)
                g.message(f"Error of gradient's real part: {err} {num_result} {ad_result}")
                assert err < 1e-4

                var.value += lt * eps * 1j
                v1 = part(c(with_gradients=False))
                var.value -= 2 * lt * eps * 1j
                v2 = part(c(with_gradients=False))
                var.value += lt * eps * 1j

                num_result = (v1 - v2) / eps / 2.0
                ad_result = g.inner_product(lt, var.gradient).imag
                err = abs(num_result - ad_result) / (abs(num_result) + abs(ad_result) + grid.gsites)
                g.message(f"Error of gradient's imaginary part: {err} {num_result} {ad_result}")
                assert err < 1e-4

        # create something to minimize
        f = real(c).functional(*args)
        ff = [g.copy(vv.value) for vv in args]
        v0 = f(ff)
        opt = g.algorithms.optimize.adam(maxiter=40, eps=1e-7, alpha=learn_rate)
        opt(f)(ff, ff)
        v1 = f(ff)
        g.message(f"Reduced value from {v0} to {v1} with Adam")
        assert v1 < v0
        nid += 1


# improved action test
U = g.qcd.gauge.random(grid, rng)
U_2 = [rad.node(g.copy(u)) for u in U]
P, R = g.qcd.gauge.differentiable_P_and_R(U_2)
a1 = g.qcd.gauge.action.iwasaki(2.5)
A = g.qcd.gauge.action.differentiable_iwasaki(2.5)(U_2)
a1p = A.functional(*U_2)
eps = abs(a1p(U) / a1(U) - 1)
g.message("Iwasaki test", eps)
assert eps < 1e-10

t0 = g.time()
grad = a1.gradient(U, U)
t1 = g.time()
gradp = a1p.gradient(U, U)
t2 = g.time()
g.message(f"Force time {t1 - t0}, AD force time {t2 - t1}")
for mu in range(4):
    eps2 = g.norm2(grad[mu] - gradp[mu]) / g.norm2(grad[mu])
    g.message("Force test", mu, eps2)
    assert eps2 < 1e-20


# stout
Usm = g.qcd.gauge.smear.differentiable_stout(rho=0.124)(U_2)
A = g.qcd.gauge.action.differentiable_iwasaki(2.5)(Usm)
a1p = A.functional(*U_2)
a1s = a1.transformed(g.qcd.gauge.smear.stout(rho=0.124))
eps = abs(a1p(U) / a1s(U) - 1)
g.message("Stout test", eps)
assert eps < 1e-10

t0 = g.time()
grad = a1s.gradient(U, U)
t1 = g.time()
gradp = a1p.gradient(U, U)
t2 = g.time()
g.message(f"Force time {t1 - t0}, AD force time {t2 - t1}")
for mu in range(4):
    eps2 = g.norm2(grad[mu] - gradp[mu]) / g.norm2(grad[mu])
    g.message("Force test", mu, eps2)
    assert eps2 < 1e-20

# keep some links unchanged, save time in gradient calculation
for u in U_2[1:]:
    u.with_gradient = False

A = g.qcd.gauge.action.differentiable_iwasaki(2.5)(U_2)
a1p = A.functional(*U_2)
a1p.assert_gradient_error(rng, U, [U[0]], 1e-4, 1e-9)

for u in U_2:
    u.with_gradient = True


#####################################
# forward AD tests
#####################################
fad = g.ad.forward
dm = fad.infinitesimal("dm")
alpha = fad.infinitesimal("alpha")

assert (dm**4 * alpha).behaves_as(dm**3 * alpha)
assert fad.landau(dm**4, dm * alpha) + fad.landau(
    dm**2, alpha**2, dm**3 * alpha
) == fad.landau(dm**2, alpha**2, dm * alpha)

# landau O notation to keep series with O(1), O(dm), O(alpha), O(dm**2), O(alpha**2), O(alpha*dm) terms
# On determines terms that are neglected
On = fad.landau(dm**3, alpha**3, dm**2 * alpha, dm * alpha**2)
x = fad.series(3, On)
x[dm] = 2.2
x[alpha * dm] = 3.1612
x[alpha] = 4.88

y = x * x
assert abs(y[1] - 9) < 1e-8
assert abs(y[dm] - 13.2) < 1e-8
assert abs(y[alpha * dm] - 2 * 10.736 - 2 * 3 * 3.1612) < 1e-8
assert abs(y[alpha] - 29.28) < 1e-8


# define function
def fcos(x, dx, nmax):
    r = 0
    delta = 1
    for nderiv in range(nmax):
        if nderiv == 1:
            delta = dx
        elif nderiv > 1:
            delta = delta * dx / nderiv
        if nderiv % 2 == 0:
            r += (-1) ** (nderiv // 2) * np.cos(x) * delta
        else:
            r += (-1) ** ((nderiv + 1) // 2) * np.sin(x) * delta
    return r


fy = y.function(fcos)

eps = 1e-5

err = abs(np.cos(y[1]) - fy[1])
g.message(f"Error O(1): {err}")
assert err < 1e-8

err = abs((np.cos(y[1] + y[dm] * eps) - np.cos(y[1] - y[dm] * eps)) / eps / 2 - fy[dm])
g.message(f"Error O(dm): {err}")
assert err < 1e-5

err = abs((np.cos(y[1] + y[alpha] * eps) - np.cos(y[1] - y[alpha] * eps)) / eps / 2 - fy[alpha])
g.message(f"Error O(alpha): {err}")
assert err < 1e-5

err = abs(
    (
        np.cos(y[1] + y[dm] * eps + y[dm**2] * eps**2)
        + np.cos(y[1] - y[dm] * eps + y[dm**2] * eps**2)
        - 2 * np.cos(y[1])
    )
    / eps**2
    / 2
    - fy[dm**2]
)
g.message(f"Error O(dm**2): {err}")
assert err < 1e-5

err = abs(
    (
        np.cos(y[1] + y[alpha] * eps + y[alpha**2] * eps**2)
        + np.cos(y[1] - y[alpha] * eps + y[alpha**2] * eps**2)
        - 2 * np.cos(y[1])
    )
    / eps**2
    / 2
    - fy[alpha**2]
)
g.message(f"Error O(alpha**2): {err}")
assert err < 1e-5

err = abs(
    (
        +np.cos(y[1] + y[dm] * eps + y[alpha] * eps + y[alpha * dm] * eps**2)
        - np.cos(y[1] - y[dm] * eps + y[alpha] * eps - y[alpha * dm] * eps**2)
        - np.cos(y[1] + y[dm] * eps - y[alpha] * eps - y[alpha * dm] * eps**2)
        + np.cos(y[1] - y[dm] * eps - y[alpha] * eps + y[alpha * dm] * eps**2)
    )
    / eps**2
    / 4
    - fy[alpha * dm]
)
g.message(f"Error O(alpha*dm): {err}")
assert err < 1e-5

# now test with lattice

eps = 1e-4


lx = fad.series(rng.cnormal(g.mcolor(grid)), On)
lx[dm] = rng.cnormal(g.mcolor(grid))
lx[alpha] = rng.cnormal(g.mcolor(grid))
ly = 2 * lx + 3 * lx * lx + g.component.pow(2)(lx)


def scale0(lam):
    lxv = lx[1] + lx[dm] * lam
    return 2 * lxv + 3 * lxv * lxv + g.component.pow(2)(lxv)


est = g((scale0(eps) - scale0(-eps)) / 2 / eps)
exa = ly[dm]
err = g.norm2(est - exa) ** 0.5 / g.norm2(exa) ** 0.5
g.message(f"d (2 x + 3 x^2 + component.pow(2)(x)) / dm : {err}")
assert err < 1e-7


est = g((scale0(eps) + scale0(-eps) - 2 * scale0(0)) / 2 / eps**2)
exa = ly[dm**2]
err = g.norm2(est - exa) ** 0.5 / g.norm2(exa) ** 0.5
g.message(f"d^2 (2 x + 3 x^2 + component.pow(2)(x)) / dm^2 : {err}")
assert err < 1e-7


ly = fad.series(rng.cnormal(g.vcolor(grid)), On)
ly[dm] = rng.cnormal(g.vcolor(grid))
ly[alpha] = rng.cnormal(g.vcolor(grid))

lz = lx * ly


def scale(lam):
    return g.inner_product(
        g(ly[1] + ly[dm] * lam), g((lx[1] + lx[dm] * lam) * (ly[1] + ly[dm] * lam))
    )


est = (scale(eps) - scale(-eps)) / 2 / eps
exa = g.inner_product(ly, lx * ly)[dm]
err = abs(est - exa) / abs(exa)
g.message(f"d <.,.> / dm : {err}")
assert err < 1e-7


est = (scale(eps) + scale(-eps) - 2 * scale(0)) / eps**2 / 2
exa = g.inner_product(ly, lx * ly)[dm**2]
err = abs(est - exa) / abs(exa)
g.message(f"d^2 <.,.> / dm^2 : {err}")
assert err < 1e-5


test = g.norm2(g.cshift(g.cshift(lz, 0, 1), 0, -1) - lz)
err = abs(test[1] + test[dm] + test[alpha] + test[alpha**2] + test[dm**2] + test[dm * alpha])
assert err < 1e-6


#####################################
# combined forward/reverse AD tests
#####################################
dbeta = g.ad.forward.infinitesimal("dbeta")
On = g.ad.forward.landau(dbeta**2)

U = []
for mu in range(4):
    U_mu_0 = rng.element(g.mcolor(grid))
    U_mu = g.ad.forward.series(U_mu_0, On)
    U_mu[dbeta] = g(1j * U_mu_0 * rng.element(g.lattice(grid, U_mu_0.otype.cartesian())))
    U.append(U_mu)

Id = g.ad.forward.series(g.identity(U_mu_0), On)

# unitarity
for mu in range(4):
    eps2 = g.norm2(U[mu] * g.adj(U[mu]) - Id)
    eps2 = eps2[1].real + eps2[dbeta].real
    assert eps2 < 1e-25

# compare to wilson action
a = g.qcd.gauge.action.wilson(1)


def plaquette(U):
    res = None
    for mu in range(4):
        for nu in range(mu):
            nn = g(
                g.trace(
                    g.adj(U[nu]) * U[mu] * g.cshift(U[nu], mu, 1) * g.cshift(g.adj(U[mu]), nu, 1)
                )
            )
            if res is None:
                res = nn
            else:
                res += nn
    res = (res + g.adj(res)) / 12 / 3
    vol = U[0].grid.gsites
    Nd = 4
    res = g.sum(res) / vol
    return (Nd - 1) * Nd * vol / 2.0 * (1.0 - res)


# first test action
res = plaquette(U)
U1 = [u[1] for u in U]
err = abs(res[1] - a(U1))
g.message(f"Action test: {err}")
assert err < 1e-6

U_2 = [g.ad.reverse.node(u) for u in U]
res = plaquette(U_2)()
err = abs(res[1] - a(U1))
g.message(f"Action test (FW/REV): {err}")
assert err < 1e-6

# gradient test
gradients = a.gradient(U1, U1)
gradients2 = [u.gradient[1] for u in U_2]
for mu in range(4):
    err = (g.norm2(gradients[mu] - gradients2[mu]) / g.norm2(gradients[mu])) ** 0.5
    g.message(f"Gradient test [{mu}]: {err}")
    assert err < 1e-10

# numerical derivative of action value test
eps = 1e-4
U_plus = [g(u[1] + eps * u[dbeta]) for u in U]
U_minus = [g(u[1] - eps * u[dbeta]) for u in U]
da_dbeta = (plaquette(U_plus) - plaquette(U_minus)) / 2 / eps
err = abs(da_dbeta - res[dbeta]) / abs(da_dbeta)
g.message(f"Numerical action derivative test: {err}")
assert err < 1e-5

# numerical derivative of gradient test
for mu in range(4):
    dg_dbeta = g((a.gradient(U_plus, U_plus)[mu] - a.gradient(U_minus, U_minus)[mu]) / 2 / eps)
    err = (g.norm2(dg_dbeta - U_2[mu].gradient[dbeta]) / g.norm2(dg_dbeta)) ** 0.5
    g.message(f"Numerical action gradient [{mu}] derivative test: {err}")
    assert err < 1e-5


# test simple combination of forward and reverse
a = g.ad.forward.make(On, 1.3333 + 3.21j, dbeta, 2.1 + 0.7j)
b = g.ad.forward.make(On, 0.9 + 0.756j, dbeta, 1.3j + 0.21)

na = g.ad.reverse.node(a, infinitesimal_to_cartesian=False)
nb = g.ad.reverse.node(b, infinitesimal_to_cartesian=False)

nz = na * nb + g.adj(nb) * g.adj(na)

v0 = nz(initial_gradient=1)

ref_a_grad = na.gradient
ref_b_grad = nb.gradient

eps = 1e-8

na.value += eps
v1 = nz(with_gradients=False)
na.value -= eps

na.value += eps * 1j
v2 = nz(with_gradients=False)
na.value -= eps * 1j

num_a_grad = (v1 - v0) / eps + 1j * (v2 - v0) / eps

nb.value += eps
v1 = nz(with_gradients=False)
nb.value -= eps

nb.value += eps * 1j
v2 = nz(with_gradients=False)
nb.value -= eps * 1j

num_b_grad = (v1 - v0) / eps + 1j * (v2 - v0) / eps

err2 = abs((ref_a_grad - num_a_grad)[1]) ** 2 + abs((ref_a_grad - num_a_grad)[dbeta]) ** 2
err2 += abs((ref_b_grad - num_b_grad)[1]) ** 2 + abs((ref_b_grad - num_b_grad)[dbeta]) ** 2
g.message(f"Simple combined forward/reverse test: {err2}")
assert err2 < 1e-12

# now test reverse ad + optimizers for non-lattice data types as well
rng = g.random("test")
V = rad.node(g.mcolor(grid))
W = rad.node(g.mcolor(grid))

c = g.norm2(g.adj(W) - V)

rng.element(V.value)
rng.element(W.value)

# simple gradient descent to find g.adj(W)
for i in range(100):
    c()
    V.value @= g.group.compose(V.value, -0.5 * V.gradient)

assert g.norm2(V.value - g.adj(W.value)) < 1e-12

# now learn a single real parameter
weight = rad.node(0.0)
c = g.norm2(g.adj(W) - weight * V)
for i in range(10):
    c()
    weight.value -= 0.005 * weight.gradient

assert g.norm2(V.value - g.adj(W.value)) < 1e-12

# now through differentiable functionals
weight = rad.node(0.15)
cf = g.norm2(g.adj(W) - weight * V).functional(V, weight)

# use Adam tuned to do a simple gradient descent
opt = g.algorithms.optimize.adam(
    maxiter=40,
    eps=1e-7,
    eps_regulator=1e8,
    alpha=0.0005 * 1e8,
    beta1=0,
    beta2=1 - 1e-8,
    log_functional_every=10,
)
vals = [V.value, 0.0]
opt(cf)(vals, [vals[1]])
assert abs(vals[1] - 1) < 1e-6

# use gradient_descent
opt = g.algorithms.optimize.gradient_descent(
    maxiter=40,
    eps=1e-7,
    log_functional_every=10,
)
vals = [V.value, 0.0]
opt(cf)(vals, [vals[1]])
assert abs(vals[1] - 1) < 1e-6

# now repeat with tensor group objects as weights
weight = rad.node(g.mcolor(np.diag([1, -1j, 1j])))
cf = g.norm2(g.adj(W) - weight * V).functional(weight)
vals = [weight.value]
opt = g.algorithms.optimize.adam(
    maxiter=40,
    eps=1e-15,
    eps_regulator=1e8,
    alpha=0.005 * 1e8,
    beta1=0,
    beta2=1 - 1e-8,
    log_functional_every=10,
)
opt(cf)(vals, vals)
eps = np.linalg.norm(vals[0].array - np.eye(3))
g.message(f"Tensor SU(3) fundamental epsilon: {eps}")
assert eps < 1e-8

# now, numpy arrays
weight = rad.node(np.array([0.1, 0.2 + 0j]))
cf = g.norm2(g.adj(W) - weight[0] * V).functional(weight)
vals = [np.array([0.1, 0.2 + 0j])]
opt = g.algorithms.optimize.adam(
    maxiter=40,
    eps=1e-9,
    eps_regulator=1e8,
    alpha=0.0009 * 1e8,
    beta1=0,
    beta2=1 - 1e-8,
    log_functional_every=10,
)
opt(cf)(vals, vals)
eps = abs(vals[0][0] - 1)
g.message(f"Numpy array epsilon: {eps}")
assert eps < 1e-10

# test astype
V_in = rad.node(g.complex(grid))
V_out = rad.node(g.u1(grid))
c = g.norm2(V_in - g.astype(V_out, V_in.otype))
c()

# gradients adopt flows instead of copying them (a flow is often shared, e.g.
# both children of an add receive it): check that no gradient aliases another
# gradient or the initial gradient, and that an in-place accumulation into an
# adopted flow does not leak into the other receivers of that flow
rng = g.random("adopt")
# (no leaf conversion, which would create new fields and hide aliasing)
A = rad.node(rng.cnormal(g.mcolor(grid)), infinitesimal_to_cartesian=False)
B = rad.node(rng.cnormal(g.mcolor(grid)), infinitesimal_to_cartesian=False)
G = rng.cnormal(g.mcolor(grid))
G0 = g.copy(G)
y = (A + B) + A
y(initial_gradient=G)
eps2 = g.norm2(A.gradient - 2 * G0) / g.norm2(G0) + g.norm2(B.gradient - G0) / g.norm2(G0)
g.message(f"Adopted flows: gradients of (A + B) + A: {eps2}")
assert eps2 < 1e-28
assert g.norm2(G - G0) == 0.0
assert A.gradient is not B.gradient and A.gradient is not G and B.gradient is not G
B.gradient *= 2.0
assert g.norm2(A.gradient - 2 * G0) / g.norm2(G0) < 1e-28
y = A + B
y(initial_gradient=G)
assert A.gradient is not B.gradient and A.gradient is not G and B.gradient is not G
# the same for the elements of a list node (e.g. the gauge links)
C = rad.node([g.copy(A.value), g.copy(B.value)], infinitesimal_to_cartesian=False)
y = (C[0] + C[1]) + C[0]
y(initial_gradient=G)
eps2 = g.norm2(C.gradient[0] - 2 * G0) / g.norm2(G0) + g.norm2(C.gradient[1] - G0) / g.norm2(G0)
g.message(f"Adopted flows: gradients of (C[0] + C[1]) + C[0]: {eps2}")
assert eps2 < 1e-28
assert g.norm2(G - G0) == 0.0
assert C.gradient[0] is not C.gradient[1] and C.gradient[1] is not G
g.message("Adopted flows: no aliasing")

# real and imaginary parts: z = Re x (Im x) depends on Re x (Im x) only, so
# the leaf gradient dL/dRe + i dL/dIm is real (imaginary); numbers, numpy
# arrays (through element access) and lattices
rad = g.ad.reverse
rng = g.random("real_imag")
grid = g.grid([4, 4, 4, 4], g.double)
c = rng.cnormal(g.complex(grid))
w = 0.3 + 0.7j


for op in ["real", "imag"]:
    f = getattr(g.component, op)
    for name, x0, dx, build in [
        ("number", 0.4 - 0.2j, 1.0 + 0.5j, lambda z: (f(z) * w - 1.0) * g.adj(f(z) * w - 1.0) + f(z) * f(z) * 0.3),
        (
            "numpy",
            np.array([0.4 - 0.2j, 1.1 + 0.3j]),
            np.array([1.0 + 0.5j, -0.2 + 0.9j]),
            lambda z: (lambda y: (y[0] * w - 1.0) * g.adj(y[0] * w - 1.0) + y[1] * y[0] * 0.7)(f(z)),
        ),
        ("lattice", rng.cnormal(g.complex(grid)), rng.cnormal(g.complex(grid)), lambda z: g.norm2(f(z) * f(z) * c - c)),
    ]:
        n = rad.node(x0)
        build(n)()
        a = g.group.inner_product(n.gradient, dx)

        def val(h):
            x = g(x0 + h * dx) if isinstance(x0, g.lattice) else x0 + h * dx
            return build(rad.node(x, with_gradient=False))(with_gradients=False).real

        h = 1e-4
        b = (-val(2 * h) + 8 * val(h) - 8 * val(-h) + val(-2 * h)) / (12 * h)
        eps = abs(a - b) / abs(b)
        g.message(f"component.{op} ({name}): {a} vs {b}, rel {eps}")
        assert eps < 1e-8

# componentwise log and pow (inv = pow(-1)) on complex data, also at
# initial_gradient=1j; numbers, numpy arrays and lattices
x0 = g.complex(grid)
rng.cnormal(x0, mu=2.0, sigma=0.3)
for op, f in [("log", g.component.log), ("inv", g.component.inv), ("pow(2.5)", g.component.pow(2.5))]:
    for name, x0, dx, build in [
        ("number", 1.3 - 0.4j, 0.4 - 0.9j, lambda z: f(z) * g.adj(f(z)) * 0.3 + f(z) * 0.7j),
        (
            "numpy",
            np.array([1.3 - 0.4j, 0.7 + 0.2j]),
            np.array([0.3 + 0.1j, -0.5 + 0.2j]),
            lambda z: (lambda y: y[0] * g.adj(y[0]) * 0.3 + y[1] * y[0])(f(z)),
        ),
        ("lattice", x0, rng.cnormal(g.complex(grid)), lambda z: g.inner_product(c, f(z)) + g.norm2(f(z))),
    ]:
        for seed in [1.0, 1j]:
            n = rad.node(x0)
            build(n)(initial_gradient=seed)
            a = g.group.inner_product(n.gradient, dx)

            def val(h):
                x = g(x0 + h * dx) if isinstance(x0, g.lattice) else x0 + h * dx
                return (np.conj(seed) * build(rad.node(x, with_gradient=False))(with_gradients=False)).real

            h = 1e-4
            b = (-val(2 * h) + 8 * val(h) - 8 * val(-h) + val(-2 * h)) / (12 * h)
            eps = abs(a - b) / abs(b)
            g.message(f"component.{op} ({name}, seed {seed}): {a} vs {b}, rel {eps}")
            assert eps < 1e-8

# a differentiable_functional as a node (first order): combined with other
# node operations, the leaf gradients follow from the functional's gradient
rad = g.ad.reverse
rng = g.random("functional_node")
grid = g.grid([4, 4, 4, 4], g.double)
U = g.qcd.gauge.random(grid, rng, scale=0.5)
S = g.qcd.gauge.action.iwasaki(5.5)
leaves = [rad.node(u) for u in U]
s = rad.functional_node(S, leaves)
L = s * 3.0 + s * s
L()
s0 = S(U)
F = S.gradient(U, U)
eps2 = sum(g.norm2(n.gradient - (3.0 + 2.0 * s0) * f) for n, f in zip(leaves, F)) / sum(g.norm2(f) for f in F)
g.message(f"functional_node (gauge action, links): {eps2}")
assert abs(L(with_gradients=False).real - (3 * s0 + s0 * s0)) < 1e-10 * abs(s0 * s0) and eps2 < 1e-24

# numbers and fields: the bridge reproduces the gradients of a direct graph
x0 = rng.cnormal(g.complex(grid))
a0 = 0.3 - 0.4j
nx, na = rad.node(x0), rad.node(a0)
T = (g.norm2(nx * na - x0) + g.norm2(nx)).functional(nx, na)
lx, la = rad.node(g.copy(x0)), rad.node(a0)
s = rad.functional_node(T, [lx, la])
(s * s)()
dx, da = rad.node(g.copy(x0)), rad.node(a0)
t = g.norm2(dx * da - x0) + g.norm2(dx)
(t * t)()
eps = g.norm2(lx.gradient - dx.gradient) / g.norm2(dx.gradient) + abs(la.gradient - da.gradient) / abs(da.gradient)
g.message(f"functional_node (field and number) vs direct graph: {eps}")
assert eps < 1e-12


# per-pass selection of the leaves to differentiate: y.backward(wrt=[...])
# returns their gradients (a plain list for a list leaf); the other leaves are
# constants for the pass and keep their gradients; the structural flags are
# restored after the pass; a leaf constructed as a constant cannot be selected
x0, y0 = rng.cnormal(g.complex(grid)), rng.cnormal(g.complex(grid))
nx, ny = rad.node(x0), rad.node(y0)
nc = rad.node(rng.cnormal(g.complex(grid)), with_gradient=False)
t = g.norm2(nx * ny + nc) + g.norm2(nx)
t()
gx, gy = g.copy(nx.gradient), g.copy(ny.gradient)
ny.gradient = None
(gx_only,) = t.backward(wrt=[nx])
assert ny.gradient is None and nx.with_gradient and ny.with_gradient
eps = g.norm2(gx_only - gx) / g.norm2(gx)
gy_only, gx_also = t.backward(wrt=[ny, nx])
eps += g.norm2(gy_only - gy) / g.norm2(gy) + g.norm2(gx_also - gx) / g.norm2(gx)
g.message(f"wrt: selected gradients vs full pass: {eps}")
assert eps < 1e-28
try:
    t.backward(wrt=[nc])
    assert False
except ValueError as e:
    g.message(f"wrt: constant rejected: {e}")
assert t(with_gradients=False) == t()  # (flags restored: full pass again)
nU = rad.node(U)
(gU,) = g.qcd.gauge.action.differentiable_iwasaki(5.5)(nU).backward(wrt=[nU])
F = g.qcd.gauge.action.iwasaki(5.5).gradient(U, U)
eps2 = sum(g.norm2(a - b) for a, b in zip(gU, F)) / sum(g.norm2(b) for b in F)
g.message(f"wrt: list leaf gradient vs gauge force: {eps2}")
assert isinstance(gU, list) and eps2 < 1e-24

# a recorded pass restricted by wrt keeps the structure of the graph: the
# recorded flows depend on the other leaves, so a second pass differentiates
# them too.  S = sum (x y)^2 (real fields): <a, dS/dx> = sum 2 a x y^2, its
# gradient is 2 a y^2 (x) and 4 a x y (y)
xr, yr, ar = [rng.normal(g.complex(grid)) for _ in range(3)]
nx, ny = rad.node(xr), rad.node(yr)
p = nx * ny
g.sum(p * p).backward(create_graph=True, wrt=[nx])
assert ny.gradient is None or not rad.util.is_node(ny.gradient)
g.inner_product(ar, nx.gradient).backward()
eps = g.norm2(nx.gradient - 2 * ar * yr * yr) / g.norm2(2 * ar * yr * yr)
eps += g.norm2(ny.gradient - 4 * ar * xr * yr) / g.norm2(4 * ar * xr * yr)
g.message(f"wrt + create_graph: mixed second derivatives: {eps}")
assert eps < 1e-28

# a plain operand on the left of a node: the core expression algebra returns
# NotImplemented for operands it does not know, so Python asks the node for
# the reflected operation (node.__rmul__ etc.); same values and gradients as
# with an explicit constant node
am, xm = rng.cnormal(g.mcolor(grid)), rng.cnormal(g.mcolor(grid))
ca = rad.node(am, with_gradient=False)
for name, f, ref in [
    ("a * n", lambda n: am * n, lambda n: ca * n),
    ("adj(a) * n", lambda n: g.adj(am) * n, lambda n: g.adj(ca) * n),
    ("a + n", lambda n: am + n, lambda n: ca + n),
    ("a - n", lambda n: am - n, lambda n: ca - n),
]:
    n1, n2 = rad.node(xm), rad.node(xm)
    v1 = g.sum(g.trace(f(n1) * f(n1)))()
    v2 = g.sum(g.trace(ref(n2) * ref(n2)))()
    eps = abs(v1 - v2) + g.norm2(n1.gradient - n2.gradient)
    g.message(f"plain operand on the left: {name}: {eps}")
    assert eps == 0.0

# guards: a first-order-only primitive (functional_node) raises in a recorded
# pass; wrt takes leaves only
lU = [rad.node(u) for u in U]
s = rad.functional_node(S, lU)
try:
    (s * s).backward(create_graph=True)
    assert False
except NotImplementedError as e:
    g.message(f"first-order primitive in a recorded pass rejected: {e}")
t = g.norm2(nx * ny)
try:
    t.backward(wrt=[nx * ny])
    assert False
except TypeError as e:
    g.message(f"wrt: computed node rejected: {e}")

# no value survives a pass without retain_values: re-running a graph after
# a leaf value changed gives the new value (also the root's)
x0, x1 = rng.cnormal(g.complex(grid)), rng.cnormal(g.complex(grid))
n = rad.node(x0)
y = g.norm2(n * n)
y()
n.value = x1
eps = abs(y() - g.norm2(g(x1 * x1))) / abs(g.norm2(g(x1 * x1)))
g.message(f"re-run after a leaf change: {eps}")
assert eps < 1e-14

# a user-defined operation, g.ad.reverse.primitive: the matrix square x x,
# given by its plain implementation and its vjp written in node arithmetic
# (so that recorded passes reach any order, see tests/ad/higher_order.py)
square = rad.primitive(
    "square",
    lambda x: g(x * x),
    lambda c: c.copy(),
    vjp=lambda i, flow, x: flow * g.adj(x) + g.adj(x) * flow,
    reads=((0,),),
)
V0 = rng.element(g.mcolor(grid))
T = rng.cnormal(g.mcolor(grid))
nV = rad.node(V0)
g.norm2(square(nV) - T).functional(nV).assert_gradient_error(rng, [V0], [V0], 1e-3, 1e-8)

# tensors need to stay tensors even if their data container is a singlet
# if they have a group structure worth preserving
x = rad.node(g.tensor(1j, g.ot_u_1_group()), name="x")
y = rad.node(g.tensor(-1j, g.ot_u_1_group()), name="y")
z = x*x*y*x
z()

# the gradients live in the u(1) algebra (the trace contracts z to a number)
X = g.tensor(np.exp(0.7j), g.ot_u_1_group())
Y = g.tensor(np.exp(-1.3j), g.ot_u_1_group())
for seed in [1.0, 1.0j]:
    x, y = rad.node(X), rad.node(Y)
    z = 0.5 * x * x + 2 * x * y + 1.7 * y * y
    assert z._container.tag[0] is g.tensor
    g.trace(np.conj(seed) * z).functional(x, y).assert_gradient_error(
        rng, [X, Y], [X, Y], 1e-4, 1e-8
    )

# a linear g.matrix_operator applied to a node (operator * node, through
# node.__rmul__): the flow is the adjoint operator applied to the flow, so
# grad |A x - c|^2 = 2 A^dag (A x - c); the FFT over two dimensions, its
# adjoint, inverse and inverse adjoint
grid_fft = g.grid([4, 4, 4, 8], g.double)
X = rng.cnormal(g.complex(grid_fft))
C = rng.cnormal(g.complex(grid_fft))
F = g.fft([0, 3])
for name, A in [("fft", F), ("adj", g.adj(F)), ("inv", g.inv(F)), ("adj.inv", F.adj().inv())]:
    n = rad.node(X)
    y = g(A * n)
    assert isinstance(y, rad.node_base)
    eps = g.norm2(y(with_gradients=False) - g(A * X)) / g.norm2(X)
    g.message(f"matrix_operator {name} on a node, value: {eps}")
    assert eps < 1e-28

    n = rad.node(X)
    g.norm2(A * n - C).backward()
    ref = g(2.0 * g.adj(A) * g(A * X - C))
    eps = g.norm2(n.gradient - ref) / g.norm2(ref)
    g.message(f"matrix_operator {name} on a node, gradient: {eps}")
    assert eps < 1e-28

    n = rad.node(X)
    g.norm2(A * n - C).functional(n).assert_gradient_error(rng, [X], [X], 1e-3, 1e-8)

# a pass started inside another pass (here: a functional's gradient in the
# backward of functional_node) must not reach a node of the enclosing graph;
# the functional below (deliberately wrong) builds its gradient graph with a
# node w of the outer graph, as an object caching a node of an earlier call
from gpt.core.group import differentiable_functional


class weighted_norm(differentiable_functional):
    # S(y) = |w y|^2 (value from the plain w0, gradient graph with w)
    def __init__(self, w, w0):
        self.w, self.w0 = w, w0

    def __call__(self, fields):
        return g.norm2(self.w0 * fields[0])

    def gradient(self, fields, dfields):
        y = rad.node(g.copy(fields[0]))
        g.norm2(self.w * y).backward()
        return [y.gradient]


x0 = rng.cnormal(g.complex(grid))
for broken in [False, True]:
    a = rad.node(g.copy(x0))
    w = g(a * 2.0)
    y = rad.node(g.copy(x0))
    T = weighted_norm(w if broken else g(2.0 * x0), g(2.0 * x0))
    L = rad.functional_node(T, [y]) + g.norm2(w)
    try:
        L()
        assert not broken
        g.message("nested pass on its own graph: fine")
    except RuntimeError as e:
        assert broken
        g.message(f"nested pass reaching the enclosing graph: {e}")
assert not rad.util._pass_state.running

# deferred reductions (flows.pending_sum): the flows of numbers used in
# lattice products are rank-local sums until the pass reduces them together.
# Several contributions to one number, a number flow with a lattice and a
# number contribution, and a number computed from a lattice and used again
# (reduced in a second round), against the pass without deferral and
# against finite differences; fewer global sums
grid = g.grid([4, 4, 4, 8], g.double)
rng = g.random("deferred reductions")
xv = rng.cnormal(g.complex(grid))
av, bv = np.array(0.3 + 0.2j), np.array(-0.4 + 0.1j)


def deferred_graph():
    x, a, b = rad.node(g.copy(xv)), rad.node(np.copy(av)), rad.node(np.copy(bv))
    a0, b0 = a[()], b[()]
    y = x * a0 + x * x * b0 * a0
    s = g.sum(y * g.adj(x))
    z = y * s + x * (a0 * b0)
    return g.component.real(g.sum(z * g.adj(z))) + g.component.real(a0 * b0 * b0), [x, a, b]


globalsums = [0]
grid_globalsum = g.grid.globalsum


def counting_globalsum(self, x):
    globalsums[0] += 1
    return grid_globalsum(self, x)


g.grid.globalsum = counting_globalsum
results = {}
for defer in [True, False]:
    rad.flow.defer = defer
    S, leaves = deferred_graph()
    globalsums[0] = 0
    gradients = S.backward(wrt=leaves)
    results[defer] = (gradients, globalsums[0])
rad.flow.defer = True
g.grid.globalsum = grid_globalsum
(ga, na), (gb, nb) = results[True], results[False]
err = max(
    g.norm2(ga[0] - gb[0]) / g.norm2(gb[0]),
    *[abs(complex(np.asarray(p)) - complex(np.asarray(q))) ** 2 / abs(complex(np.asarray(q))) ** 2 for p, q in zip(ga[1:], gb[1:])],
)
g.message(f"deferred reductions: gradients vs undeferred {err:.2e}, global sums {na} vs {nb}")
assert err < 1e-28 and na < nb
S, leaves = deferred_graph()
S.functional(*leaves).assert_gradient_error(rng, [xv, av, bv], [xv, av, bv], 1e-4, 1e-8)

# sublattices on nodes (g.matrix_operators: A(x) and A * x of a node x are the
# same node of the foundation's matrix_operator primitive): a functional of the
# blocked links after a coarse Wilson flow step plus the block sum of a fine
# scalar density, gradient vs finite differences along a group flow
grid = g.grid([4, 4, 4, 8], g.double)
rng = g.random("sublattice")
sl = g.block.sublattice(grid, 2)
U = g.qcd.gauge.random(grid, rng, scale=0.5)
w = rng.cnormal(g.complex(sl.coarse_grid))
flow = g.qcd.gauge.smear.frozen_generators.transverse_wilson_flow(None, 0.05, 1)


def blocked_action(Un):
    V = flow(g.qcd.gauge.blocked_links(Un, sl))
    s = sl.sum * g.trace(Un[0] * Un[1] + Un[2] * g.adj(Un[3]))
    return g.qcd.gauge.action.differentiable_iwasaki(2.5)(V) + g.component.real(g.sum(w * s))


Un = [rad.node(u) for u in U]
assert sl.restrict()(Un[0]) is sl.restrict() * Un[0]
blocked_action(Un).functional(*Un).assert_gradient_error(rng, U, U, 1e-4, 1e-8)

# adj of a lazy trace: the value of tr(adj(M)) (M group-typed, so adj(M) stays
# a lazy expression) is reached by the vjp of * through g.adj, which must keep
# the trace (formerly a silently wrong flow, or a scalar/matrix type mismatch
# in the accumulation)
grid = g.grid([4, 4, 4, 4], g.double)
rng = g.random("adj_trace")
U = g.qcd.gauge.random(grid, rng)[0]
yv = rng.cnormal(g.mcolor(grid))
wv = rng.cnormal(g.mcolor(grid))


def adj_trace_gradient(t):
    y = rad.node(yv)
    g.sum(g.trace(t * y * wv)).backward()
    return g.copy(y.gradient)


ref = adj_trace_gradient(rad.node(g(g.trace(g.adj(U))), with_gradient=False))
for Un in [rad.node(U), rad.node(U, with_gradient=False)]:
    eps2 = g.norm2(adj_trace_gradient(g.trace(g.adj(Un))) - ref) / g.norm2(ref)
    g.message(f"adj of a lazy trace in a product: gradient vs evaluated trace {eps2}")
    assert eps2 < 1e-28
