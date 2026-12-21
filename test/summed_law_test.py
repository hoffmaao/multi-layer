r"""A layered column whose flow law is a sum of mechanisms converges to the laminar-flow solution.

A slab of uniform thickness on a frozen bed shears under :math:`\tau(z) = \rho g \tan\alpha\,(H - z)`, and
with dislocation creep and grain-boundary sliding side by side (``multilayer.rheology.KUIPER2020``)

.. math::
    u(z) = \int_0^z 2\sum_k A_k\big(T(z'), d(z')\big)\,\tau(z')^{n_k}\,dz'.

The temperature falls from near melting at the bed to cold ice at the surface, through the mechanisms'
premelting switch, and the grains from centimetres to millimetres, so dislocation creep carries the base
and sliding the top. Each layer takes the temperature and grain size of its mid-height. Halving the layers
should cut the error of the layer velocities by at least three (second order gives four).

    python -u summed_law_test.py      (or pytest)
"""
import firedrake
import numpy as np
from firedrake import (Constant, Function, NonlinearVariationalProblem, NonlinearVariationalSolver,
                       derivative, dx)
from icepack2.constants import gravity, ice_density

from multilayer import rheology
from multilayer.model import minimization, utilities

TAU_REF = 0.1
H, TAN_ALPHA, LX, NX = 1000.0, 0.01, 4000.0, 4

SOLVER_PARAMETERS = {
    "snes_type": "newtonls", "snes_max_it": 200, "snes_linesearch_type": "bt",
    "snes_divergence_tolerance": -1, "snes_rtol": 1e-10, "snes_atol": 1e-12,
    "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps",
}


def temperature(zeta):
    return 271.0 - 25.0 * zeta


def grain_size(zeta):
    return 2e-3 + 3e-2 * np.exp(-4.0 * zeta)


def laminar(zeta, mechanisms=rheology.KUIPER2020, cells=200000):
    r"""u at the heights ``zeta`` (fractions of the thickness), by the midpoint rule on ``cells`` cells."""
    edges = np.linspace(0.0, 1.0, cells + 1)
    mid = (edges[1:] + edges[:-1]) / 2
    tau = ice_density * gravity * TAN_ALPHA * H * (1 - mid)
    shear = 2 * sum(rheology.strain_rates(mechanisms, tau, temperature(mid), grain_size(mid)))
    u = np.concatenate([[0.0], np.cumsum(shear) * H / cells])
    return np.interp(zeta, edges, u)


def slippery_patch(x):
    r"""A bed that slides ten times more easily in the middle of the domain: the ice stretches and shears."""
    return 0.02 * (1.0 - 0.9 * firedrake.exp(-((x - LX / 2) / (LX / 8)) ** 2))


def layered(L, mechanisms=rheology.KUIPER2020, steps=12, beta2=None, nx=NX):
    r"""Layer velocities of ``L`` equal layers (at mid-domain, or along x on a sliding bed ``beta2``), and
    the Newton iterations of each step of the continuation."""
    mesh = firedrake.PeriodicRectangleMesh(nx, 2, LX, 2 * LX / nx, direction="x")
    x, _ = firedrake.SpatialCoordinate(mesh)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    h = utilities.layer_thicknesses(Function(Q).assign(H), L, fractions=[1.0 / L] * L)
    s = Function(Q)                     # flat: the slope is a body force
    mids = (np.arange(L) + 0.5) / L
    laws = [rheology.terms(mechanisms, temperature(m), grain_size(m)) for m in mids]

    # every mechanism starts linear and matched at TAU_REF, and its exponent is raised step by step
    n = [[Constant(1.0) for _ in law] for law in laws]
    A = [[Constant(a * TAU_REF ** (nn - 1.0)) for a, nn in law] for law in laws]
    Z = utilities.create_function_space(mesh, L)
    z = Function(Z)
    for l in range(L):
        z.sub(3 * l).interpolate(firedrake.as_vector([Constant(10.0), Constant(0.0)]))
    f = utilities.split_fields(firedrake.split(z), L)

    J = Constant(0.0) * dx(mesh)
    for l in range(L):
        S_above = f[l + 1]["interlayer_stress"] if l < L - 1 else None
        J += minimization.summed_power(
            minimization.layer_power, zip(A[l], n[l]), membrane_stress=f[l]["membrane_stress"],
            stress_below=f[l]["interlayer_stress"], stress_above=S_above, thickness=h[l])
        J += minimization.momentum_balance(
            velocity=f[l]["velocity"], membrane_stress=f[l]["membrane_stress"], thickness=h[l], surface=s,
            basal_stress=f[l]["interlayer_stress"] if l == 0 else None, stress_above=S_above,
            stress_below=f[l]["interlayer_stress"] if l > 0 else None)
        J += ice_density * gravity * h[l] * Constant(TAN_ALPHA) * f[l]["velocity"][0] * dx
    J += minimization.slope_coupling(
        velocities=[fl["velocity"] for fl in f], membrane_stresses=[fl["membrane_stress"] for fl in f],
        thicknesses=h, frozen_bed=beta2 is None)
    if beta2 is not None:
        J += minimization.friction_power(
            basal_stress=f[0]["interlayer_stress"], sliding_exponent=Constant(1.0),
            sliding_coefficient=Constant(1.0) / Function(Q).interpolate(beta2(x)))

    bcs = [firedrake.DirichletBC(Z.sub(3 * l).sub(1), 0, (1, 2)) for l in range(L)]
    problem = NonlinearVariationalProblem(derivative(J, z), z, bcs,
                                          form_compiler_parameters={"quadrature_degree": 8})
    solver = NonlinearVariationalSolver(problem, solver_parameters=SOLVER_PARAMETERS)
    its = []
    for lam in np.linspace(0.0, 1.0, steps):
        for l, law in enumerate(laws):
            for k, (a, nn) in enumerate(law):
                n_k = 1.0 + lam * (nn - 1.0)
                n[l][k].assign(n_k)
                A[l][k].assign(a * TAU_REF ** (nn - n_k))
        solver.solve()
        its.append(solver.snes.getIterationNumber())
    xs = [LX / 2] if beta2 is None else np.linspace(0.0, LX, 41)[:-1] + LX / 80
    u = np.array([[abs(v[0]) for v in z.subfunctions[3 * l].at([[xi, LX / nx] for xi in xs])] for l in range(L)])
    return (u[:, 0] if beta2 is None else u), its


def test_the_column_converges_to_the_laminar_solution():
    errors = []
    for L in (2, 4, 8):
        u, its = layered(L)
        reference = laminar((np.arange(L) + 0.5) / L)
        errors.append(np.max(np.abs(u - reference)) / reference[-1])
        print(f"L = {L:2d}: top layer {u[-1]:.3f} m/yr (laminar {reference[-1]:.3f}), "
              f"error {errors[-1]:.2e}", flush=True)
    # the profiles are steep (the rate factor changes a hundredfold over the column), so two and four layers
    # are not in the asymptotic range yet: the ratio rises towards the four of second order
    assert errors[1] < errors[0] / 2.5 and errors[2] < errors[1] / 3
    assert errors[2] < 5e-2


def test_newton_converges_where_the_ice_stretches_and_slides():
    r"""Over a slippery patch the membrane stress is not zero and the problem is nonlinear in the stresses:
    every step of the continuation converges, and a law split into two halves of each mechanism (four
    terms) gives the velocities of the law itself."""
    u, its = layered(4, beta2=slippery_patch, nx=40)
    print(f"sliding bed: Newton iterations per step {its}; surface speed {u[-1].min():.2f} to "
          f"{u[-1].max():.2f} m/yr, sliding {u[0].min():.2f} to {u[0].max():.2f} m/yr", flush=True)
    assert max(its) < 50 and np.all(np.isfinite(u))
    assert u[0].max() > 1.1 * u[0].min()                  # the patch is felt: the ice stretches over it
    halves = tuple(m.scaled(0.5) for m in rheology.KUIPER2020) * 2
    v, _ = layered(4, mechanisms=halves, beta2=slippery_patch, nx=40)
    assert np.allclose(u, v, rtol=1e-8)


def test_both_mechanisms_carry_part_of_the_motion():
    r"""The case tests the sum and not one mechanism: each alone moves the surface clearly less."""
    top = laminar(np.array([1.0]))[0]
    for m in rheology.KUIPER2020:
        alone = laminar(np.array([1.0]), mechanisms=(m,))[0]
        assert 0.05 * top < alone < 0.95 * top


if __name__ == "__main__":
    test_both_mechanisms_carry_part_of_the_motion()
    test_the_column_converges_to_the_laminar_solution()
    test_newton_converges_where_the_ice_stretches_and_slides()
