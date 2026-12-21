r"""The flow law that is a sum of mechanisms (multilayer.rheology).

    pytest rheology_test.py
"""
import firedrake
import numpy as np
import pytest
from firedrake import Constant, Function, as_tensor, assemble, derivative

from multilayer import rheology
from multilayer.model.minimization import layer_power, summed_power

DIS, GBS = rheology.KUIPER2020


def test_tensor_factor_turns_the_uniaxial_test_into_the_tensor_law():
    # uniaxial: tau_e = sigma / sqrt 3, edot_e = sqrt 3 / 2 edot, so A = A_lab 3^((n+1)/2) / 2
    for n in (1.0, 1.8, 3.0, 4.0):
        sigma, A_lab = 0.3, 2.0
        tau, edot = sigma / np.sqrt(3), np.sqrt(3) / 2 * A_lab * sigma ** n
        assert rheology.tensor_factor(n) * A_lab * tau ** n == pytest.approx(edot)


def test_the_branches_of_a_mechanism_meet_near_their_switch():
    for m in rheology.KUIPER2020:
        below, above = m.rate_factor(m.switch - 1e-9, 1e-3), m.rate_factor(m.switch, 1e-3)
        assert above / below == pytest.approx(1.0, rel=0.25)       # Kuiper et al. fitted them to meet
        assert m.rate_factor(270.0, 1e-3) > m.rate_factor(250.0, 1e-3)


def test_sliding_weakens_with_grain_size_and_dislocation_creep_does_not():
    assert GBS.rate_factor(260.0, 1e-3) / GBS.rate_factor(260.0, 1e-2) == pytest.approx(10 ** 1.4)
    assert DIS.rate_factor(260.0, 1e-3) == DIS.rate_factor(260.0, 1e-2) == DIS.rate_factor(260.0)
    with pytest.raises(ValueError):
        GBS.rate_factor(260.0)


def test_the_exponent_comes_out_of_stress_and_grain_size():
    T = 265.0
    n = [rheology.exponent(rheology.KUIPER2020, tau, T, 5e-3) for tau in (1e-3, 0.05, 0.2, 10.0)]
    assert n == sorted(n) and n[0] == pytest.approx(1.8, abs=0.01) and n[-1] == pytest.approx(4.0, abs=0.01)
    # finer grains slide more easily: the exponent falls
    assert rheology.exponent(rheology.KUIPER2020, 0.1, T, 1e-3) < rheology.exponent(rheology.KUIPER2020, 0.1, T, 3e-2)


def test_an_enhancement_scales_one_mechanism_only():
    softer = (DIS, GBS.scaled(3.0))
    a, b = rheology.strain_rates(rheology.KUIPER2020, 0.1, 260.0, 2e-3), rheology.strain_rates(softer, 0.1, 260.0, 2e-3)
    assert b[0] == a[0] and b[1] == pytest.approx(3 * a[1])


def test_a_branch_without_its_switch_is_refused():
    with pytest.raises(ValueError):
        rheology.Mechanism("x", 3.0, cold=(1.0, 6e4), warm=(2.0, 1e5))


def test_fields_give_the_numbers_of_the_arrays():
    mesh = firedrake.UnitSquareMesh(2, 2)
    Q = firedrake.FunctionSpace(mesh, "CG", 1)
    x, y = firedrake.SpatialCoordinate(mesh)
    T = Function(Q).interpolate(250.0 + 20.0 * x)                 # across the 262 K switch
    d = Function(Q).interpolate(1e-3 + 1e-2 * y)
    for m in rheology.KUIPER2020:
        A = Function(Q).interpolate(m.rate_factor(T, d))
        assert np.allclose(A.dat.data_ro, m.rate_factor(T.dat.data_ro, d.dat.data_ro), rtol=1e-12)


def test_the_summed_power_gives_the_summed_strain_rate():
    r"""The derivative of the dissipation by the stress is the strain rate (times the thickness): for a
    uniform membrane stress and shear it is the sum over the mechanisms of A_k tau_e^(n_k - 1) tau."""
    mesh = firedrake.UnitSquareMesh(1, 1)
    V = firedrake.TensorFunctionSpace(mesh, "DG", 0, symmetry=True)
    W = firedrake.VectorFunctionSpace(mesh, "DG", 0)
    M = Function(V).interpolate(as_tensor([[0.08, 0.02], [0.02, -0.03]]))
    S = Function(W).interpolate(firedrake.as_vector([0.05, -0.01]))
    h, T, d = Constant(100.0), Constant(264.0), Constant(4e-3)
    terms = rheology.terms(rheology.KUIPER2020, T, d)
    P = summed_power(layer_power, terms, membrane_stress=M, stress_below=S, stress_above=S, thickness=h)
    m = np.array([[0.08, 0.02], [0.02, -0.03]])
    s = np.array([0.05, -0.01])
    tau = np.sqrt((np.sum(m * m) - np.trace(m) ** 2 / 3) / 2 + s @ s)
    fluidity = sum(m_.rate_factor(264.0, 4e-3) * tau ** (m_.exponent - 1) for m_ in rheology.KUIPER2020)
    dS = assemble(derivative(P, S, Function(W).interpolate(firedrake.as_vector([1.0, 0.0]))))
    assert dS == pytest.approx(2 * 100.0 * fluidity * s[0], rel=1e-10)     # 2 edot_xz h
    assert assemble(P) == pytest.approx(sum(assemble(layer_power(
        membrane_stress=M, stress_below=S, stress_above=S, thickness=h, flow_law_coefficient=A,
        flow_law_exponent=n)) for A, n in terms))
    with pytest.raises(ValueError):
        summed_power(layer_power, [], membrane_stress=M, stress_below=S, thickness=h)


def stress_hessian(terms, stress):
    r"""The second derivative of the summed power at a uniform stress, ``stress`` times a fixed state."""
    mesh = firedrake.UnitSquareMesh(1, 1)
    Z = firedrake.TensorFunctionSpace(mesh, "DG", 0, symmetry=True) * firedrake.VectorFunctionSpace(mesh, "DG", 0)
    z = Function(Z)
    z.subfunctions[0].interpolate(Constant(stress) * as_tensor([[0.8, 0.2], [0.2, -0.3]]))
    z.subfunctions[1].interpolate(Constant(stress) * firedrake.as_vector([0.5, -0.1]))
    M, S = firedrake.split(z)

    def hessian(**kwargs):
        P = summed_power(layer_power, terms, membrane_stress=M, stress_below=S, thickness=Constant(100.0), **kwargs)
        return assemble(derivative(derivative(P, z), z), mat_type="aij").petscmat[:, :]
    return hessian


def test_the_jacobian_of_the_summed_law_is_finite_at_zero_stress():
    terms = rheology.terms(rheology.KUIPER2020, 260.0, 1e-3)
    assert np.all(np.isfinite(stress_hessian(terms, 0.0)()))


def test_the_floor_does_not_change_the_law_at_the_stresses_of_ice():
    hessian = stress_hessian(rheology.terms(rheology.KUIPER2020, 260.0, 1e-3), 1e-3)
    assert np.allclose(hessian(), hessian(floor=0), rtol=1e-10, atol=0)


def test_a_series_branch_is_limited_by_its_slowest_member():
    slow = rheology.Mechanism("slow", 2.4, cold=(1e3, 60e3))
    pair = rheology.Series((GBS, slow))
    T, d, tau = 260.0, 1e-3, 0.1
    e_g, e_s = (m.rate_factor(T, d) * tau ** m.exponent for m in (GBS, slow))
    (rate,) = rheology.strain_rates((pair,), tau, T, d)
    assert rate == pytest.approx(e_g * e_s / (e_g + e_s)) and rate < min(e_g, e_s)
    # the exponent is the logarithmic derivative of the rate
    up = rheology.strain_rates((pair,), tau * 1.001, T, d)[0]
    assert rheology.exponent((pair,), tau, T, d) == pytest.approx(np.log(up / rate) / np.log(1.001), rel=1e-3)
    for law in ((DIS, pair), rheology.COMPOSITE):
        with pytest.raises(ValueError, match="grain-boundary sliding limited by"):
            rheology.terms(law, T, d)
    assert len(rheology.series_terms((DIS, pair), T, d)[0]) == 2


def test_the_series_residual_is_the_derivative_of_the_power_for_one_member_and_the_series_rate_for_two():
    from multilayer.model.minimization import series_layer_residual
    mesh = firedrake.UnitSquareMesh(1, 1)
    V = firedrake.TensorFunctionSpace(mesh, "DG", 0, symmetry=True)
    W = firedrake.VectorFunctionSpace(mesh, "DG", 0)
    Z = V * W
    z = Function(Z)
    z.subfunctions[0].interpolate(as_tensor([[0.08, 0.02], [0.02, -0.03]]))
    z.subfunctions[1].interpolate(firedrake.as_vector([0.05, -0.01]))
    M, S = firedrake.split(z)
    N, σ = firedrake.TestFunctions(Z)
    h = Constant(100.0)
    one = [(Constant(3.0), Constant(1.8))]
    power = layer_power(membrane_stress=M, stress_below=S, stress_above=S, thickness=h,
                        flow_law_coefficient=one[0][0], flow_law_exponent=one[0][1])
    kw = dict(membrane_stress=M, stress_below=S, stress_above=S, thickness=h, membrane_test=N, test_below=σ,
              test_above=σ)
    a = assemble(derivative(power, z)).dat.data_ro
    b = assemble(series_layer_residual(terms=one, **kw)).dat.data_ro
    assert all(np.allclose(x, y, rtol=1e-8, atol=1e-14) for x, y in zip(a, b))
    two = one + [(Constant(50.0), Constant(2.4))]
    m, s = np.array([[0.08, 0.02], [0.02, -0.03]]), np.array([0.05, -0.01])
    tau = np.sqrt((np.sum(m * m) - np.trace(m) ** 2 / 3) / 2 + s @ s)
    fluidity = 1 / (1 / (3.0 * tau ** 0.8) + 1 / (50.0 * tau ** 1.4))
    c = assemble(series_layer_residual(terms=two, **kw)).dat.data_ro[1]
    assert c.sum(axis=0) == pytest.approx(2 * 100.0 * fluidity * s, rel=1e-6)   # 2 edot_xz h, over the unit square


def test_diffusion_creep_is_the_printed_equation():
    T, d, sigma = 250.0, 1e-4, 0.2                       # K, m, MPa (uniaxial)
    D_v = 9.10e-4 * np.exp(-59.4e3 / (rheology.GAS_CONSTANT * T))
    D_b = 9.10e-4 * np.exp(-49e3 / (rheology.GAS_CONSTANT * T))
    printed = 42 * sigma * 1e6 * 1.97e-5 / (rheology.GAS_CONSTANT * T * d ** 2) * (D_v + np.pi * 9.04e-10 / d * D_b)
    lab = sum(m.rate_factor(T, d) for m in rheology.diffusion_creep()) / rheology.tensor_factor(1.0) / rheology.YEAR
    assert lab * sigma == pytest.approx(printed, rel=1e-12)


def test_the_composite_law_is_the_two_mechanisms_in_natural_ice_and_more_in_fine_grains():
    T = 258.0
    full = sum(rheology.strain_rates(rheology.COMPOSITE, 0.1, T, 5e-3))
    two = sum(rheology.strain_rates(rheology.KUIPER2020, 0.1, T, 5e-3))
    assert full == pytest.approx(two, rel=0.05)          # centimetre grains: basal slip and diffusion do little
    names = [b.name for b in rheology.COMPOSITE]
    assert names == ["dislocation creep", "grain-boundary sliding limited by basal slip",
                     "volume diffusion creep", "boundary diffusion creep"]
    cut = []                                             # the finer the grains, the more basal slip limits
    for d in (5e-3, 1e-4, 2e-5, 2e-6):
        limited = rheology.strain_rates(rheology.COMPOSITE, 0.1, T, d)[1]
        cut.append(1 - limited / (rheology.KUIPER2020[1].rate_factor(T, d) * 0.1 ** 1.8))
    assert cut == sorted(cut) and cut[0] < 1e-3 and cut[-1] > 0.5
