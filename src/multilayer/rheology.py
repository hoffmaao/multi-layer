# Copyright (C) 2025-2026 by Andrew Hoffman <hoffmaao@uw.edu>
#
# This file is part of multilayer.
#
# multilayer is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The full text of the license can be found in the file LICENSE in the
# multilayer source directory or at <http://www.gnu.org/licenses/>.

r"""A flow law that is the sum of its creep mechanisms.

The strain rates of mechanisms that act side by side add,

.. math::
    \dot\varepsilon_{ij} = \sum_k A_k(T, d)\,\tau_e^{\,n_k - 1}\,\tau_{ij},
    \qquad A_k(T, d) = f_k\,A^0_k\,d^{-p_k}\exp\!\left(-\frac{Q_k}{RT}\right),

each with its own stress exponent :math:`n_k`, grain-size exponent
:math:`p_k` and activation energy :math:`Q_k`.  No exponent is assigned to
the ice: the one it shows, :func:`exponent`, follows from the stress, the
temperature :math:`T` and the grain size :math:`d`, which a model of the
microstructure supplies.  In the dual form of this package the
complementary energies of the mechanisms add as their strain rates do, so
the sum is exact there: :func:`terms` gives the ``(A_k, n_k)`` that
``model.minimization.summed_power`` adds up.  A :class:`Series` branch is
no power law and has no such term: :func:`terms` refuses a law that holds
one, such as ``COMPOSITE``.  Give :func:`terms` the law's single mechanisms
and add each group of :func:`series_terms` with
``model.minimization.series_layer_residual``.

A :class:`Mechanism` holds laboratory constants, those of uniaxial
compression (axial stress, axial strain rate, 1/s).  :meth:`Mechanism.rate_factor`
returns the rate factor of the tensor law above in the units of this
package (MPa, m, yr): :math:`f_k = 3^{(n_k+1)/2}/2` times a year in
seconds.  ``T`` and ``d`` are numbers, arrays or UFL expressions.

Mechanisms here: ``KUIPER2020``, dislocation creep and grain-boundary
sliding with the constants of Kuiper et al. (2020, The Cryosphere 14,
2449-2467, Table 3), whose cold and premelting branches meet at 262 K;
``BASAL_SLIP`` and :func:`diffusion_creep` from Goldsby & Kohlstedt
(2001); and ``COMPOSITE``, their composite law.  Others (a mechanism whose
prefactor depends on the fabric, say) join by adding a :class:`Mechanism`
to the list.
"""
from dataclasses import dataclass, replace

import numpy as np
import ufl

GAS_CONSTANT = 8.314462618          # J / mol / K
YEAR = 365.25 * 24 * 60 * 60        # s, as icepack2.constants.year


def tensor_factor(n):
    r"""The rate factor of the tensor law over that of the uniaxial test:
    there :math:`\tau_e = \sigma/\sqrt3` and
    :math:`\dot\varepsilon_e = \tfrac{\sqrt3}{2}\dot\varepsilon`."""
    return 3.0 ** ((n + 1) / 2) / 2


def _is_ufl(*values):
    return any(isinstance(v, ufl.core.expr.Expr) for v in values)


@dataclass(frozen=True)
class Mechanism:
    r"""One creep mechanism, :math:`\dot\varepsilon = A^0 d^{-p}
    e^{-Q/RT}\sigma^n` in uniaxial compression (MPa, m, 1/s, J/mol).

    ``cold`` and ``warm`` are its :math:`(A^0, Q)` below and above the
    temperature ``switch`` (K); ``warm`` None is a single branch.
    ``enhancement`` multiplies the rate factor: a number, or a field such
    as the exponential of an inversion's control.  ``temperature_exponent``
    :math:`q` puts :math:`T^{-q}` before the exponential (1 for diffusion
    creep).
    """
    name: str
    exponent: float
    cold: tuple
    warm: tuple = None
    switch: float = None
    grain_exponent: float = 0.0
    enhancement: object = 1.0
    temperature_exponent: float = 0.0

    def __post_init__(self):
        if (self.warm is None) != (self.switch is None):
            raise ValueError(f"{self.name}: a warm branch needs its switch temperature, and the reverse")

    def scaled(self, enhancement):
        r"""This mechanism with its rate factor multiplied by ``enhancement``."""
        return replace(self, enhancement=self.enhancement * enhancement)

    def _arrhenius(self, branch, T):
        A0, Q = branch
        exp = ufl.exp if _is_ufl(T) else np.exp
        return A0 * exp(-Q / (GAS_CONSTANT * T))

    def rate_factor(self, T, d=None):
        r"""The rate factor of the tensor law at the temperature ``T`` (K)
        and grain size ``d`` (m): MPa^-n / yr."""
        if self.grain_exponent and d is None:
            raise ValueError(f"{self.name} depends on the grain size: give d")
        A = self._arrhenius(self.cold, T)
        if self.warm is not None:
            warm = self._arrhenius(self.warm, T)
            A = ufl.conditional(ufl.ge(T, self.switch), warm, A) if _is_ufl(T) \
                else np.where(np.asarray(T) >= self.switch, warm, A)
        if self.grain_exponent:
            A = A * d ** (-self.grain_exponent)
        if self.temperature_exponent:
            A = A * T ** (-self.temperature_exponent)
        return self.enhancement * tensor_factor(self.exponent) * YEAR * A


KUIPER2020 = (
    Mechanism("dislocation creep", 4.0, cold=(5.0e5, 64e3), warm=(6.96e23, 155e3), switch=262.0),
    Mechanism("grain-boundary sliding", 1.8, cold=(1.1e2, 70e3), warm=(8.5e37, 250e3), switch=262.0,
              grain_exponent=1.4),
)


@dataclass(frozen=True)
class Series:
    r"""Mechanisms that act one after the other, so that the slowest limits
    the strain rate: :math:`\dot\varepsilon = \big(\sum_k
    \dot\varepsilon_k^{-1}\big)^{-1}` (grain-boundary sliding and the
    basal slip that accommodates it).  It is one branch of a law, beside
    the mechanisms it acts in parallel with."""
    mechanisms: tuple

    @property
    def name(self):
        return " limited by ".join(m.name for m in self.mechanisms)

    def scaled(self, enhancement):
        return Series(tuple(m.scaled(enhancement) for m in self.mechanisms))


def is_series(branch):
    return isinstance(branch, Series)


# Basal slip, which accommodates grain-boundary sliding and limits it in fine grains: Goldsby & Kohlstedt
# (2001, J. Geophys. Res. 106, 11017-11030), as Goldsby (2007, LPSC 38, abstract 2186) restates it. One
# branch: no premelting branch is given for it.
BASAL_SLIP = Mechanism("basal slip", 2.4, cold=(5.5e7, 60e3))

MOLAR_VOLUME = 1.97e-5              # m^3 / mol
BOUNDARY_WIDTH = 9.04e-10           # m: twice the Burgers vector, assumed by Goldsby & Kohlstedt
VOLUME_DIFFUSION = (9.10e-4, 59.4e3)     # D_0 (m^2 / s), Q (J / mol): Ramseier (1967)
BOUNDARY_ENERGY = 49e3              # J / mol: that of grain-boundary sliding, taken for the boundary's


def diffusion_creep(boundary_prefactor=VOLUME_DIFFUSION[0]):
    r"""Diffusion creep, Goldsby & Kohlstedt's (2001) equation 4,

    .. math::
        \dot\varepsilon = \frac{42\,\sigma V_m}{R T d^2}
        \left(D_v + \frac{\pi\delta}{d} D_b\right),

    as two mechanisms with :math:`n = 1`: diffusion through the grains
    (:math:`d^{-2}`) and along their boundaries (:math:`d^{-3}`).  It was
    not reached in their experiments: the equation is theory.
    ``boundary_prefactor`` is :math:`D_{0b}` (m^2/s), which has not been
    measured; the default takes it equal to the volume's, as Goldsby (2007)
    does, and other values in use are 6.0e-4 and 6.4e-4.
    """
    scale = 42.0 * 1e6 * MOLAR_VOLUME / GAS_CONSTANT        # the stress in MPa
    D_v, Q_v = VOLUME_DIFFUSION
    return (
        Mechanism("volume diffusion creep", 1.0, cold=(scale * D_v, Q_v), grain_exponent=2.0,
                  temperature_exponent=1.0),
        Mechanism("boundary diffusion creep", 1.0,
                  cold=(scale * np.pi * BOUNDARY_WIDTH * boundary_prefactor, BOUNDARY_ENERGY),
                  grain_exponent=3.0, temperature_exponent=1.0),
    )


# The composite law of Goldsby & Kohlstedt (2001): dislocation creep, diffusion creep and grain-boundary
# sliding side by side, the sliding limited by basal slip.
COMPOSITE = (KUIPER2020[0], Series((KUIPER2020[1], BASAL_SLIP))) + diffusion_creep()


def terms(mechanisms, T, d=None):
    r"""``[(A_k, n_k), ...]`` of the single mechanisms ``mechanisms`` at the
    temperature ``T`` and grain size ``d``.  A :class:`Series` branch is no
    power law and raises ``ValueError``: its terms come from
    :func:`series_terms`."""
    mechanisms = list(mechanisms)
    series = [b.name for b in mechanisms if is_series(b)]
    if series:
        raise ValueError(f"no power law for the series branch {', '.join(series)}: give terms the single "
                         "mechanisms, and add the series branches through series_terms and "
                         "model.minimization.series_layer_residual")
    return [(m.rate_factor(T, d), m.exponent) for m in mechanisms]


def series_terms(mechanisms, T, d=None):
    r"""``[[(A_k, n_k), ...], ...]``: the terms of each :class:`Series`
    branch of a law."""
    return [terms(b.mechanisms, T, d) for b in mechanisms if is_series(b)]


def _branch_rate(branch, tau, T, d):
    if is_series(branch):
        return 1.0 / sum(1.0 / (A * tau ** n) for A, n in terms(branch.mechanisms, T, d))
    return branch.rate_factor(T, d) * tau ** branch.exponent


def _branch_exponent(branch, tau, T, d):
    if is_series(branch):         # each member counts by its share of the compliance 1 / rate
        slow = [1.0 / (A * tau ** n) for A, n in terms(branch.mechanisms, T, d)]
        return sum(m.exponent * w for m, w in zip(branch.mechanisms, slow)) / sum(slow)
    return branch.exponent


def strain_rates(mechanisms, tau, T, d=None):
    r"""Each branch's effective strain rate (1/yr) at the effective stress
    ``tau`` (MPa)."""
    return [_branch_rate(b, tau, T, d) for b in mechanisms]


def exponent(mechanisms, tau, T, d=None):
    r"""The stress exponent the law shows, :math:`d\ln\dot\varepsilon /
    d\ln\tau` at a fixed temperature and grain size: the mean of the
    branches' exponents weighted by their strain rates."""
    rates = strain_rates(mechanisms, tau, T, d)
    return sum(_branch_exponent(b, tau, T, d) * r for b, r in zip(mechanisms, rates)) / sum(rates)
