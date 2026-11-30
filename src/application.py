from typing import override

import numpy as np
from pysph.base.nnps import DomainManager
from pysph.base.utils import get_particle_array
from pysph.solver.application import Application

from .config import SimulationConfig
from .particles import INITIAL_PREDICTOR_PAIRS, INITIAL_STATE_GPU_PROPERTIES
from .scheme import MHDScheme


class MHDApplication(Application):
    config_type = SimulationConfig
    scheme: MHDScheme
    gamma: float
    kernel: str
    density: str
    hfact: float
    tf: float
    pfreq: int
    timestep_factor: float
    nx: int
    periodic_mode: str

    def __init__(self, config):
        self.config = config
        super().__init__(fname=config.case.name)

    @override
    def initialize(self):
        self.gamma = self.config.physics.gamma
        self.mu0 = self.config.physics.mu0
        self.kernel = self.config.numerics.kernel
        self.hfact = self.config.numerics.hfact
        self.density = self.config.numerics.density
        self.periodic_mode = self.config.numerics.periodic_mode
        self.tf = self.config.solver.tf
        self.pfreq = self.config.solver.pfreq
        self.adaptive_timestep = self.config.solver.adaptive_timestep
        self.timestep_factor = self.config.solver.timestep_factor
        self.nx = self.config.case.nx

    def create_mhd_particles(self):
        raise NotImplementedError

    def create_fluid_array(self, *, rho, **fields):
        assert np.all(rho > 0.0)
        volw = 1.0 / rho if self.config.numerics.volume_element == "reference_volume" else np.ones_like(rho)
        return get_particle_array(name="fluid", rho=rho, volw=volw, **fields)

    def refresh_initial_thermodynamics(self, particle):
        pass

    @property
    def bounds(self) -> tuple[float, float, float, float, float, float]:
        raise NotImplementedError

    @override
    def create_particles(self):
        particles = self.create_mhd_particles()
        assert len(particles) == 1
        assert particles[0].name == "fluid"
        self.scheme.setup_properties(particles[0])
        return particles

    @override
    def create_domain(self):
        if self.periodic_mode == "none":
            return DomainManager()
        xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
        return DomainManager(
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            zmin=zmin,
            zmax=zmax,
            periodic_in_x=True,
            periodic_in_y=True,
            periodic_in_z=True,
            periodic_mode=self.periodic_mode,
        )

    @override
    def create_scheme(self):
        return MHDScheme(self.config)

    @override
    def configure_scheme(self):
        self.scheme.configure_solver(
            dt=1.0,
            tf=self.tf,
            adaptive_timestep=self.adaptive_timestep,
            pfreq=self.pfreq,
        )

    @override
    def solve(self):
        self._warm_initial_derivatives(self.solver)
        self._compute_initial_dt(self.solver)
        super().solve()

    @staticmethod
    def _sync_initial_mhd_state(particle):
        particle.Bevolx[:] = particle.Bx / particle.rho
        particle.Bevoly[:] = particle.By / particle.rho
        particle.Bevolz[:] = particle.Bz / particle.rho
        particle.psi[:] = 0.0
        for predicted, current in INITIAL_PREDICTOR_PAIRS:
            getattr(particle, predicted)[:] = getattr(particle, current)
        if particle.gpu is not None:
            particle.gpu.push(*INITIAL_STATE_GPU_PROPERTIES)

    def _warm_initial_derivatives(self, solver):
        particle = self.particles[0]
        initial_magnetic_field = (particle.Bx.copy(), particle.By.copy(), particle.Bz.copy())
        particle.h0[:] = particle.h
        self._sync_initial_mhd_state(particle)
        if particle.gpu is not None:
            particle.gpu.push("h0")
        solver.integrator.initial_acceleration(solver.t, solver.dt)
        if particle.gpu is not None:
            particle.gpu.pull("rho", "h", "converged")
        assert np.all(particle.converged == 1)
        particle.Bx[:], particle.By[:], particle.Bz[:] = initial_magnetic_field
        self.refresh_initial_thermodynamics(particle)
        particle.h0[:] = particle.h
        if particle.gpu is not None:
            particle.gpu.push("e", "h0")
        self._sync_initial_mhd_state(particle)
        for _ in range(2):
            solver.integrator.initial_acceleration(solver.t, solver.dt)
        if particle.gpu is not None:
            particle.gpu.pull("rho", "h", "Bx", "By", "Bz", "converged")
        assert np.all(particle.converged == 1)
        solver.initial_acceleration_is_current = True

    def _compute_initial_dt(self, solver):
        particle = self.particles[0]
        if particle.gpu is not None:
            particle.gpu.pull("dt_adapt")
        solver.dt = float(np.min(particle.dt_adapt))
        assert solver.dt > 0.0
