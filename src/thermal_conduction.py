"""Conservative pairwise heat exchange; the scheme selects one model before compilation."""

from math import log, sqrt
from typing import override

from compyle.types import declare
from pysph.sph.equation import Equation
from scipy.constants import electron_mass, elementary_charge

from .constants import ARGON_MASS, EV_TO_K, H_MASS, K_B
from .equations import INTERACTION_DISTANCE_EPSILON
from .tabulated_eos import density_cell, density_value


class ArtificialEnergyConduction(Equation):
    def __init__(self, dest, sources, coefficient):
        self.coefficient = coefficient
        super().__init__(dest, sources)

    @override
    def loop(self, d_idx, s_idx, d_epred, s_epred, d_p, s_p, d_rho, s_rho, d_omega, s_omega, s_m, d_ae, XIJ, RIJ, RHOIJ, DWI, DWJ):
        if RIJ > INTERACTION_DISTANCE_EPSILON:
            grad_i = d_omega[d_idx] * (XIJ[0] * DWI[0] + XIJ[1] * DWI[1] + XIJ[2] * DWI[2]) / RIJ
            grad_j = s_omega[s_idx] * (XIJ[0] * DWJ[0] + XIJ[1] * DWJ[1] + XIJ[2] * DWJ[2]) / RIJ
            signal = sqrt(abs(d_p[d_idx] - s_p[s_idx]) / RHOIJ)
            difference = d_epred[d_idx] - s_epred[s_idx]
            d_ae[d_idx] += 0.5 * self.coefficient * signal * difference * s_m[s_idx] * (grad_i / d_rho[d_idx] + grad_j / s_rho[s_idx])


class ArtificialTemperatureConduction(ArtificialEnergyConduction):
    @override
    def loop(self, d_idx, s_idx, d_T, s_T, d_cv, s_cv, d_p, s_p, d_rho, s_rho, d_omega, s_omega, s_m, d_ae, XIJ, RIJ, RHOIJ, DWI, DWJ):
        if RIJ > INTERACTION_DISTANCE_EPSILON:
            grad_i = d_omega[d_idx] * (XIJ[0] * DWI[0] + XIJ[1] * DWI[1] + XIJ[2] * DWI[2]) / RIJ
            grad_j = s_omega[s_idx] * (XIJ[0] * DWJ[0] + XIJ[1] * DWJ[1] + XIJ[2] * DWJ[2]) / RIJ
            signal = sqrt(abs(d_p[d_idx] - s_p[s_idx]) / RHOIJ)
            cv = 2.0 * d_cv[d_idx] * s_cv[s_idx] / (d_cv[d_idx] + s_cv[s_idx])
            difference = cv * (d_T[d_idx] - s_T[s_idx])
            d_ae[d_idx] += 0.5 * self.coefficient * signal * difference * s_m[s_idx] * (grad_i / d_rho[d_idx] + grad_j / s_rho[s_idx])


class IsotropicConductivity(Equation):
    """Local, single-temperature electron conductivity in W/(m K), ignoring magnetization.

    Ji-Held (2013), doi:10.1063/1.4801022, zero-field fit with the NRL
    collision-time convention. Zeff=<q^2>/<q>; H therefore has Zeff=1.
    The local NRL Coulomb logarithm uses ne=n*<q> and Zeff as representative charge.
    Each particle uses its pure-species EOS, without a shared-ne Ar/H mixture solve.
    Classical Coulomb collisions omit neutral scattering and nonlocal saturation.
    """

    def __init__(self, dest, sources):
        from .plasma_eos import N_COUNT  # ruff: ignore[import-outside-top-level] -- Load generated tables only for plasma cases.

        self.n_count = N_COUNT
        self.scale = K_B * elementary_charge / (electron_mass * 2.91e-12)
        super().__init__(dest, sources)

    def _get_helpers_(self):  # ruff: ignore[bad-dunder-method-name] -- PySPH helper registration hook.
        return [density_cell, density_value]

    @override
    def loop(self, d_idx, d_T, d_rho, d_mean_charge, d_material_id, d_eos_t_index, d_eos_n, d_eos_T, d_eos_zeff, d_kappa, d_coulomb_log):
        row, column = declare("int", 2)
        z = 1.0
        n = d_rho[d_idx] / H_MASS
        if d_material_id[d_idx] == 0:
            n = d_rho[d_idx] / ARGON_MASS
            row = density_cell(n, d_eos_n, self.n_count)
            column = d_eos_t_index[d_idx]
            fn = (n - d_eos_n[row]) / (d_eos_n[row + 1] - d_eos_n[row])
            ft = (d_T[d_idx] - d_eos_T[column]) / (d_eos_T[column + 1] - d_eos_T[column])
            z1 = density_value(d_eos_zeff, row, column, fn, self.n_count)
            z2 = density_value(d_eos_zeff, row, column + 1, fn, self.n_count)
            z = z1 + ft * (z2 - z1)
        temperature = d_T[d_idx] / EV_TO_K
        ne = n * d_mean_charge[d_idx]
        d_kappa[d_idx] = 0.0
        d_coulomb_log[d_idx] = 0.0
        if ne > 0.0:
            # NRL (2019), p.34; ne in cm^-3 and temperature in eV.
            log_ne_cm3 = log(ne) - log(1.0e6)
            coulomb_log = 23.0 - 0.5 * log_ne_cm3 + 1.5 * log(temperature) - log(z) if temperature < 10.0 * z * z else 24.0 - 0.5 * log_ne_cm3 + log(temperature)
            fit = (13.5 * z * z + 54.4 * z + 25.2) / (z * z * z + 8.35 * z * z + 15.2 * z + 4.51)
            d_coulomb_log[d_idx] = coulomb_log
            d_kappa[d_idx] = self.scale * fit * temperature * temperature * sqrt(temperature) / coulomb_log


class IsotropicConduction(Equation):
    @override
    def initialize(self, d_idx, d_heat_rate):
        d_heat_rate[d_idx] = 0.0

    @override
    def loop(self, d_idx, s_idx, d_T, s_T, d_kappa, s_kappa, d_rho, s_rho, s_m, d_ae, d_heat_rate, XIJ, RIJ, DWI, DWJ):
        kappa_sum = d_kappa[d_idx] + s_kappa[s_idx]
        if RIJ > INTERACTION_DISTANCE_EPSILON and kappa_sum > 0.0:
            kappa = 2.0 * d_kappa[d_idx] * s_kappa[s_idx] / kappa_sum
            gradient = XIJ[0] * (DWI[0] + DWJ[0]) + XIJ[1] * (DWI[1] + DWJ[1]) + XIJ[2] * (DWI[2] + DWJ[2])
            rate = -s_m[s_idx] * kappa * gradient / (d_rho[d_idx] * s_rho[s_idx] * RIJ * RIJ)
            d_ae[d_idx] += rate * (s_T[s_idx] - d_T[d_idx])
            d_heat_rate[d_idx] += rate


class ConductionTimestep(Equation):
    def __init__(self, dest, sources, factor):
        self.factor = factor
        super().__init__(dest, sources)

    @override
    def initialize(self, d_idx, d_T, d_cv, d_epred, d_heat_rate, d_dt_adapt):
        if d_heat_rate[d_idx] > 0.0:
            # The second bound also protects positive energy for a nonlinear EOS.
            capacity = min(d_cv[d_idx], d_epred[d_idx] / d_T[d_idx])
            d_dt_adapt[d_idx] = min(d_dt_adapt[d_idx], self.factor * capacity / d_heat_rate[d_idx])
