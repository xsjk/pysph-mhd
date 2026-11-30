from typing import override

import numpy as np
from pysph.base.kernels import CubicSpline, Gaussian, QuinticSpline, SuperGaussian, WendlandQuintic, WendlandQuinticC4, WendlandQuinticC6
from pysph.sph.equation import Group
from pysph.sph.integrator import PECIntegrator
from pysph.sph.scheme import Scheme

from .constants import ARGON_MASS, H_MASS, K_B
from .equations import (
    AdaptiveTimestep,
    ArgonHydrogenEOS,
    CullenDehnenAlphaDiagnostics,
    DensityFromSmoothingLength,
    DensityIteration,
    DivBCorrection,
    EnergyLimiter,
    IdealGasEOS,
    MagneticStateRates,
    MagneticStateReconstruction,
    MagneticStressAccelerations,
    MHDAccelerations,
    SmoothingLengthRateFromDensityRelation,
    SmoothingLengthRateFromForceDivergence,
    StrainDiagnostics,
)
from .integrator import MHDStep, PlasmaMHDStep
from .particles import BASE_PROPERTIES, OUTPUT_PROPERTIES, PROPERTIES
from .solver import MHDSolver
from .thermal_conduction import ArtificialTemperatureConduction, ConductionTimestep, IsotropicConduction, IsotropicConductivity

MAX_DENSITY_ITERATIONS = 250


class MHDScheme(Scheme):
    def __init__(self, config):
        self.plasma_eos = config.physics.plasma_eos
        self.gamma = config.physics.gamma
        self.mu0 = config.physics.mu0
        self.kernel_name = config.numerics.kernel
        self.density = config.numerics.density
        self.hfact = config.numerics.hfact
        self.artificial_viscosity = config.physics.artificial_viscosity
        self.artificial_thermal_conductivity = config.physics.artificial_thermal_conductivity
        self.thermal_conduction = config.physics.thermal_conduction
        self.thermal_timestep_factor = config.numerics.thermal_timestep_factor
        self.artificial_magnetic_dissipation = config.physics.artificial_magnetic_dissipation
        self.cleaning_speed_factor = config.numerics.cleaning_speed_factor
        self.cleaning_damping_factor = config.numerics.cleaning_damping_factor
        self.timestep_factor = config.solver.timestep_factor
        self.solver = None

    @override
    def configure_solver(self, **kw):
        kernel_type = {
            "cubic": CubicSpline,
            "quintic": QuinticSpline,
            "wendland_c2": WendlandQuintic,
            "wendland_c4": WendlandQuinticC4,
            "wendland_c6": WendlandQuinticC6,
            "gaussian": Gaussian,
            "super_gaussian": SuperGaussian,
        }[self.kernel_name]
        kernel = kernel_type(dim=3)
        stepper = PlasmaMHDStep() if self.plasma_eos else MHDStep(self.gamma)
        integrator = PECIntegrator(fluid=stepper)
        self.solver = MHDSolver(dim=3, integrator=integrator, kernel=kernel, **kw)

    @override
    def setup_properties(self, particle):
        assert np.all(particle.volw > 0.0)
        self._ensure_properties(particle, list(BASE_PROPERTIES + PROPERTIES), clean=True)
        material_id = particle.material_id
        assert ((material_id == 0) | (material_id == 2)).all()
        output = [*OUTPUT_PROPERTIES, "cv"]
        particle.add_property("T")
        if self.thermal_conduction != "none":
            particle.add_property("heat_rate")
        if self.plasma_eos:
            from .eos.table import EOS_CONSTANTS

            particle.add_property("mean_charge")
            particle.add_property("cv")
            particle.add_property("eos_t_index", type="int", data=-1)
            for name, values in EOS_CONSTANTS.items():
                particle.add_constant(name, values)
            output.extend(("T", "mean_charge", "cs"))
        else:
            cv = K_B * np.where(material_id == 2, 2.0 / H_MASS, 1.0 / ARGON_MASS) / (self.gamma - 1.0)
            particle.add_property("cv", data=cv)
        if self.thermal_conduction == "isotropic":
            from .eos.table import ZEFF_TABLE

            particle.add_constant("eos_zeff", ZEFF_TABLE)
            particle.add_property("kappa")
            particle.add_property("coulomb_log")
            output.extend(("kappa", "coulomb_log"))
        particle.set_output_arrays(output)

    @override
    def get_equations(self):
        sources = ["fluid"]
        iterate = self.density == "iterate"
        eos = [ArgonHydrogenEOS(dest="fluid", sources=None) if self.plasma_eos else IdealGasEOS(dest="fluid", sources=None, gamma=self.gamma)]
        timestep = [DivBCorrection(dest="fluid", sources=None, mu0=self.mu0), AdaptiveTimestep(dest="fluid", sources=None, timestep_factor=self.timestep_factor)]
        momentum = [MHDAccelerations(dest="fluid", sources=sources, mu0=self.mu0, artificial_viscosity=self.artificial_viscosity)]
        if self.thermal_conduction != "none":
            if self.thermal_conduction == "artificial_temperature":
                momentum.append(ArtificialTemperatureConduction(dest="fluid", sources=sources, coefficient=self.artificial_thermal_conductivity))
            else:
                eos.append(IsotropicConductivity(dest="fluid", sources=None))
                momentum.append(IsotropicConduction(dest="fluid", sources=sources))
            timestep.append(ConductionTimestep(dest="fluid", sources=None, factor=self.thermal_timestep_factor))
        timestep.append(EnergyLimiter(dest="fluid", sources=None))
        return [
            Group(equations=[DensityIteration(dest="fluid", sources=sources, k=self.hfact, dim=3, iterate_only_once=not iterate)], update_nnps=True, iterate=iterate, min_iterations=2 if iterate else 0, max_iterations=MAX_DENSITY_ITERATIONS if iterate else 1),
            Group(equations=[SmoothingLengthRateFromDensityRelation(dest="fluid", sources=None, k=self.hfact, dim=3), DensityFromSmoothingLength(dest="fluid", sources=None, k=self.hfact, dim=3)]),
            Group(equations=eos),
            Group(equations=[CullenDehnenAlphaDiagnostics(dest="fluid", sources=sources)]),
            Group(equations=[StrainDiagnostics(dest="fluid", sources=None), MagneticStateReconstruction(dest="fluid", sources=None)]),
            Group(equations=momentum),
            Group(equations=[SmoothingLengthRateFromForceDivergence(dest="fluid", sources=None, dim=3)]),
            Group(equations=[MagneticStressAccelerations(dest="fluid", sources=sources, mu0=self.mu0)]),
            Group(equations=[MagneticStateRates(dest="fluid", sources=sources, mu0=self.mu0, artificial_magnetic_dissipation=self.artificial_magnetic_dissipation, cleaning_speed_factor=self.cleaning_speed_factor, cleaning_damping_factor=self.cleaning_damping_factor)]),
            Group(equations=timestep),
        ]
