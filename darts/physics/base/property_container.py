from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from dartsflash.dartsflash import DARTSFlash
from dartsflash.libflash import FlashResults, PXFlashResults, StateSpecification

from darts.engines import value_vector
from darts.nonlinear_solvers import RecoverableEvaluationError
from darts.physics.properties.basic import ConstFunc, RockCompactionEvaluator
from darts.physics.properties.flash import Flash
from darts.physics.properties.hysteresis import (
    HistoryAwareCapPressure,
    HistoryAwareRelPerm,
)

if TYPE_CHECKING:
    # Only for static analysis/type hints: darts.physics.base.physics imports (via
    # operator_evaluator.py) this module, so importing it here for real would be
    # circular. Methods that need PhysicsBase at runtime import it locally instead.
    from darts.physics.base.physics import PhysicsBase


class PropertyBatch:
    """
    Phase properties of a batch of states, the array form of what :meth:`PropertyContainer.evaluate` leaves in the
    container for one state. :meth:`PropertyContainer.evaluate_batch` returns it.

    Every array has the point index as its first axis. Along the other axes it holds, for each point, the value the
    container attribute of the same name has after ``evaluate()`` of that point, including the zeros that
    :meth:`PropertyContainer.clean_arrays` leaves for absent phases.

    - ``evaluated`` (n,) bool: points the container evaluated; the operator sets evaluate the other points one by one
      with ``evaluate()``, so a container can leave out states it handles only in its scalar code
    - ``present`` (n, nph) bool: phase j is present (``j in ph``)
    - ``x`` (n, np_fl, nc_fl); ``dens``, ``dens_m``, ``sat`` (n, nph); ``mu``, ``kr``, ``pc`` (n, np_fl);
      ``mass_source`` (n, nc); ``temperature`` (n,)
    - ``rock_compr`` (n,): ``rock_compr_ev.evaluate(p)``, the rock compaction factor the reservoir operators apply
    """

    def __init__(self, n_points: int, container: PropertyContainer):
        """
        Zero arrays (``evaluated`` True, ``rock_compr`` 1, ``temperature`` the container's constant temperature).

        :param n_points: number of states in the batch
        :type n_points: int
        :param container: property container that sets the array dimensions and the constant temperature
        :type container: PropertyContainer
        """
        nph, np_fl = container.nph, container.np_fl
        nc, nc_fl = container.nc, container.nc_fl
        temperature = container.temperature
        self.evaluated = np.ones(n_points, dtype=bool)
        self.present = np.zeros((n_points, nph), dtype=bool)
        self.x = np.zeros((n_points, np_fl, nc_fl))
        self.dens = np.zeros((n_points, nph))
        self.dens_m = np.zeros((n_points, nph))
        self.sat = np.zeros((n_points, nph))
        self.mu = np.zeros((n_points, np_fl))
        self.kr = np.zeros((n_points, np_fl))
        self.pc = np.zeros((n_points, np_fl))
        self.mass_source = np.zeros((n_points, nc))
        self.temperature = np.full(
            n_points, np.nan if temperature is None else float(temperature)
        )
        self.rock_compr = np.ones(n_points)


class PropertyContainer:
    """
    Phase properties for the operator sets: the property evaluators (flash, densities, viscosities, relative
    permeabilities, capillary pressures, ...) and the arrays that :meth:`evaluate` fills for one state.
    :meth:`evaluate_batch` is the optional array form for many states.
    """

    # Interface attributes (folded in from the former PropertyBase):
    nc: int
    nph: int
    output_props = {}

    def __init__(
        self,
        phases_name: list,
        components_name: list,
        Mw: list,
        nc_sol: int = 0,
        np_sol: int = 0,
        eps_z: float = 1e-11,
        rock_comp: float = 1e-6,
        temperature: float = None,
        n_history: int = 0,
    ):
        """
        This is the PropertyContainer class for the compositional engine.

        :param phases_name: List of phases
        :type phases_name: list[str]
        :param components_name: List of components
        :type components_name: list[str]
        :param Mw: List of molecular weights [g/mol]
        :type Mw: list[float]
        :param nc_sol: Number of solid components, default is 0
        :type nc_sol: int
        :param np_sol: Number of solid phases, default is 0
        :type np_sol: int
        :param eps_z: Minimum bound of component mole fractions in OBL grid, default is 1e-11
        :type eps_z: float
        :param rock_comp: Rock compressibility, default is 1e-6
        :type rock_comp: float
        :param temperature: Constant temperature for isothermal simulation, default is None (thermal)
        :type temperature: float, optional
        :param n_history: Number of OBL history variables (e.g. ``sg_max``) appended to the state
                      after the primary Newton unknowns. ``0`` disables history-aware dispatch
                      and matches legacy behaviour; set by :class:`PhysicsBase` through
                      ``add_property_region``
        :type n_history: int
        """
        # This class contains all the property evaluators required for simulation
        self.components_name = components_name
        self.phases_name = phases_name
        self.nc = len(components_name)
        self.nph = len(phases_name)
        self.ns = nc_sol
        self.nc_fl = self.nc - nc_sol
        self.np_fl = self.nph - np_sol

        self.Mw = Mw
        self.eps_z = eps_z
        # Number of OBL history variables (e.g. sg_max) appended to the state vector after
        # the primary Newton unknowns. 0 disables history-aware dispatch entirely.
        self.n_history = int(n_history)
        # Ordered labels for the appended history variables (populated by PhysicsBase.add_property_region).
        # When present and non-empty, evaluate() extracts one trailing scalar per label and passes
        # them as kwargs to HistoryAware* evaluators.
        self.history_labels: list[str] = []
        # Last extracted {label: value} map; refreshed on every evaluate() call. Evaluators that
        # consume more than one history variable can read this directly.
        self.history_values: dict[str, float] = {}

        if temperature:  # constant T specified
            self.thermal = False
            self.temperature = temperature
        else:
            self.thermal = True
            self.temperature = None

        # Flash and results of the most recent run_flash() call, generic over flash type
        self.flash_ev: Flash = 0
        self.flash_results = None
        self.state_spec: PhysicsBase.StateSpecification | None = (
            None  # Key for the flash_ev dict; set by check_properties()
        )

        # Allocate (empty) evaluators for functions
        self.density_ev = {}
        self.viscosity_ev = {}
        self.enthalpy_ev = {}
        self.conductivity_ev = {}
        self.IFT_ev = {}

        self.rel_perm_ev = []
        self.rel_well_perm_ev = []
        self.rock_compr_ev = RockCompactionEvaluator(compres=rock_comp)
        self.rock_density_ev = ConstFunc(2650.0)
        self.capillary_pressure_ev = ConstFunc(np.zeros(self.np_fl))
        self.diffusion_ev = {
            ph: ConstFunc(np.zeros(self.nc_fl)) for ph in phases_name[: self.np_fl]
        }
        self.kinetic_rate_ev = {}
        self.energy_source_ev = {}
        self.permporo_mult_ev = ConstFunc(1.0)

        # passing arguments
        self.x = np.zeros((self.np_fl, self.nc_fl))
        self.x_mass = np.zeros((self.np_fl, self.nc_fl))
        self.dens = np.zeros(self.nph)
        self.dens_m = np.zeros(self.nph)
        self.sat = np.zeros(self.nph)
        self.nu = np.zeros(self.np_fl)
        self.mu = np.zeros(self.np_fl)
        self.kr = np.zeros(self.np_fl)
        self.pc = np.zeros(self.np_fl)
        self.enthalpy = np.zeros(self.nph)
        self.cond = np.zeros(self.nph)
        self.dX = []
        self.mass_source = np.zeros(self.nc)
        self.energy_source = 0.0

        self.phase_props = [
            self.dens,
            self.dens_m,
            self.sat,
            self.mu,
            self.kr,
            self.pc,
            self.enthalpy,
            self.cond,
            self.mass_source,
        ]

        self.output_props = {"sat0": lambda: self.sat[0]}

    def check_properties(self, state_spec: PhysicsBase.StateSpecification = None):
        """
        Check consistency of input properties
        - Normalize flash_ev into a dict keyed by PhysicsBase.StateSpecification:
            ``{self.state_spec: <flash>}`` for a P/PT-formulation;
            ``{PT: <PT-flash>, self.state_spec: <PH/PS-flash>}`` for a PH/PS one

        All subclasses using this check follow the same dictionary convention,
        including those overriding evaluate() or run_flash(). Custom flash
        implementations select the evaluator using the requested state key.

        :param state_spec: Physics state specification (P, PT, PH, PS). Default None is treated as PT.
        :type state_spec: PhysicsBase.StateSpecification, optional
        """
        from darts.physics.base.physics import PhysicsBase

        self.state_spec = (
            state_spec if state_spec is not None else PhysicsBase.StateSpecification.PT
        )

        if self.state_spec <= PhysicsBase.StateSpecification.PT:
            # P/PT-formulation: flash_ev = {state_spec: Flash}
            if not isinstance(self.flash_ev, dict):
                assert self.flash_ev is not None and not isinstance(
                    self.flash_ev, list | tuple | np.ndarray
                ), (
                    "flash_ev must be a single flash object (or a dict keyed by "
                    "PhysicsBase.StateSpecification), not "
                    f"{type(self.flash_ev).__name__}"
                )
                self.flash_ev = {self.state_spec: self.flash_ev}
            required_keys = (self.state_spec,)
        else:
            # PH/PS-formulation: flash_ev = {PT: PT-flash, state_spec: PX-flash}
            assert isinstance(self.flash_ev, dict), (
                f"For a {self.state_spec.name} state specification, flash_ev "
                "must be a dict with two entries: "
                "{PhysicsBase.StateSpecification.PT: <PT-flash>, "
                f"PhysicsBase.StateSpecification.{self.state_spec.name}: "
                f"<{self.state_spec.name}-flash>}}"
            )
            required_keys = (PhysicsBase.StateSpecification.PT, self.state_spec)

        for key in required_keys:
            assert self.flash_ev.get(key), (
                f"flash_ev is missing the {key.name}-flash entry "
                f"(PhysicsBase.StateSpecification.{key.name})"
            )

        # Check that all phases have a density and enthalpy/conductivity evaluator in case of thermal
        # and all mobile phases have a viscosity/diffusion/relperm evaluator
        acc_evs = {"density": self.density_ev} | (
            {"enthalpy": self.enthalpy_ev, "conductivity": self.conductivity_ev}
            if self.thermal
            else {}
        )
        flux_evs = {
            "viscosity": self.viscosity_ev,
            "diffusion": self.diffusion_ev,
            "rel_perm": self.rel_perm_ev,
        }

        for name, ev in acc_evs.items():
            for phase in self.phases_name:
                assert phase in ev.keys() and ev[phase] is not None, (
                    f"Acc evaluator '{name}' missing for phase '{phase}'"
                )
        for name, ev in flux_evs.items():
            for phase in self.phases_name[: self.np_fl]:
                assert phase in ev.keys() and ev[phase] is not None, (
                    f"Flux evaluator '{name}' missing for phase '{phase}'"
                )

        for name, kinetic_ev in self.kinetic_rate_ev.items():
            assert kinetic_ev is not None, (
                f"Kinetic rate evaluator missing for '{name}'"
            )
        for name, energy_ev in self.energy_source_ev.items():
            assert energy_ev is not None, (
                f"Energy source evaluator missing for '{name}'"
            )

    def validate_history_consistency(self) -> None:
        """Assert that every history-aware evaluator in this container that owns a
        :class:`~darts.physics.properties.hysteresis.KilloughLandModel` (or any other
        trapping-model object exposed as ``.history_model``) agrees on its parameters.

        Catches silent drift between :attr:`rel_perm_ev` and
        :attr:`capillary_pressure_ev` whose evaluators each build their own model from
        independent Corey/parameter sources. Call once after the container is fully
        populated; :class:`~darts.physics.base.physics.PhysicsBase` invokes this
        from :meth:`init_physics`.

        :raises AssertionError: If two evaluators expose ``history_model`` instances of
                                the same type but with non-equal parameter values.
        """
        seen: dict[str, Any] = {}
        sources: dict[str, list[str]] = {}

        def _consider(label: str, ev) -> None:
            model = getattr(ev, "history_model", None)
            if model is None:
                return
            key = type(model).__name__
            if key not in seen:
                seen[key] = model
                sources[key] = [label]
                return
            sources[key].append(label)
            if model != seen[key]:
                raise AssertionError(
                    f"{key} parameters disagree across evaluators in this "
                    f"PropertyContainer: {sources[key][0]} has {seen[key]}, "
                    f"{label} has {model}. All hysteresis-bearing evaluators in one "
                    f"region must share the same trapping parameters."
                )

        if isinstance(self.rel_perm_ev, dict):
            for ph, ev in self.rel_perm_ev.items():
                _consider(f"rel_perm_ev[{ph!r}]", ev)
        if isinstance(self.capillary_pressure_ev, dict):
            for ph, ev in self.capillary_pressure_ev.items():
                _consider(f"capillary_pressure_ev[{ph!r}]", ev)

    def get_state(self, state):
        """
        Get tuple of (pressure, state_spec_2 (temperature/enthalpy/entropy),
                      [z0, ... zn-1]) at current OBL point (state)
        If isothermal, temperature returns initial temperature.
        If solids are present, the modified variables zc* sum to 1 and correspond to saturation for the solid components.
        To obtain mole fractions of the fluid components, one needs to normalize zc* for the fluid components.
        """
        # Composition vector and pressure from state:
        vec_state_as_np = np.asarray(state)
        pressure = vec_state_as_np[0]

        zc = np.append(
            vec_state_as_np[1 : self.nc], 1 - np.sum(vec_state_as_np[1 : self.nc])
        )
        if zc[-1] < 0.99 * self.eps_z:
            zc = self.comp_out_of_bounds(zc)

        if self.thermal:
            # Primary thermal state: [P, z_0..z_{nc-2}, T] = nc+1 elements. If n_history history
            # variables are appended, T sits at nc (end of primary block), not at [-1].
            state_spec_2 = vec_state_as_np[self.nc]
        else:
            state_spec_2 = self.temperature

        return pressure, state_spec_2, zc

    def comp_out_of_bounds(self, vec_composition):
        # Check if composition sum is above 1 or element comp below 0, i.e. if point is unphysical:
        temp_sum = 0
        count_corr = 0
        check_vec = np.zeros((len(vec_composition),))

        for ith_comp, zi in enumerate(vec_composition):
            if zi < 0.99 * self.eps_z:
                # print(vec_composition)
                vec_composition[ith_comp] = self.eps_z
                count_corr += 1
                check_vec[ith_comp] = 1
            elif zi > 1 - (self.nc - 1) * self.eps_z - 1e-15:
                # print(vec_composition)
                vec_composition[ith_comp] = 1 - (self.nc - 1) * self.eps_z
                temp_sum += vec_composition[ith_comp]
            else:
                temp_sum += vec_composition[ith_comp]

        for ith_comp, zi in enumerate(vec_composition):
            if check_vec[ith_comp] != 1:
                vec_composition[ith_comp] = (
                    zi / temp_sum * (1 - count_corr * self.eps_z)
                )
        return vec_composition

    def clean_arrays(self):
        for a in self.phase_props:
            a[:] = 0
        for j in range(self.np_fl):
            self.x[j][:] = 0
            self.x_mass[j][:] = 0

    def compute_saturation(
        self,
        state_pt=None,
        state_spec: PhysicsBase.StateSpecification = None,
    ):
        """
        Compute phase saturations from molar phase fractions and phase densities.

        Two uses:
        - ``state_pt=None`` (default): used from within :meth:`evaluate`, where flash and
          phase densities (``self.ph``, ``self.dens_m``) have already been computed for
          the current state earlier in that call.
        - ``state_pt`` given: used for initial-conditions calculation (previously the
          separate ``compute_saturation_full()`` method). Runs the flash for the given
          PT-state and computes phase densities before computing saturations.

        :param state_pt: State (pressure, [temperature], compositions) to flash; if
                          ``None``, uses the already-computed ``self.ph``/``self.dens_m``.
                          Its trailing scalar (when thermal) must already be a literal
                          temperature, not enthalpy/entropy -- see ``state_spec`` below.
        :param state_spec: Forwarded to :meth:`run_flash` when ``state_pt`` is given.
                            Leave ``None`` for a P/PT container (resolves its own
                            ``self.state_spec``, already a PT-flash). Pass
                            ``PhysicsBase.StateSpecification.PT`` for a PH/PS container,
                            to force the PT-flash entry instead of its native PH/PS one
                            since ``state_pt`` carries a literal temperature.
        :type state_spec: PhysicsBase.StateSpecification, optional
        :returns: Saturation of the first phase, ``self.sat[0]``
        """
        if state_pt is not None:
            pressure, temperature, zc = self.get_state(state_pt)
            self.clean_arrays()
            self.ph = self.run_flash(pressure, temperature, zc, state_spec)

            for j in self.ph:
                M = np.sum(self.Mw * self.x[j][:])
                self.dens_m[j] = (
                    self.density_ev[self.phases_name[j]].evaluate(
                        pressure, temperature, self.x[j, :]
                    )
                    / M
                )

        # Get saturations [volume fraction]
        vol = [self.nu[j] / self.dens_m[j] for j in self.ph]
        self.sat[self.ph] = vol / np.sum(vol)

        return self.sat[0]

    def compute_total_enthalpy(self, state_pt=None):
        """
        Molar enthalpy [kJ/kmol] of the multiphase mixture at a PT state, from a PT flash.

        :param state_pt: PT state ``[pressure, compositions..., temperature]`` to flash; if ``None``, uses the
                         already-computed PT flash results (``self.ph``, ``self.nu``, ``self.x``), e.g. restored
                         from a flash point store
        """
        from darts.physics.base.physics import PhysicsBase

        if state_pt is None:
            pressure, temperature, ph = self.pressure, self.temperature, self.ph
        else:
            pressure, temperature, zc = self.get_state(state_pt)
            ph = self.run_flash(
                pressure, temperature, zc, PhysicsBase.StateSpecification.PT
            )

        # Compute molar enthalpy of multiphase mixture
        enthalpy = 0.0
        for j in ph:
            enthalpy += self.nu[j] * self.enthalpy_ev[self.phases_name[j]].evaluate(
                pressure, temperature, self.x[j, :]
            )  # kJ/kmol

        return enthalpy

    def normalize_fluid_composition(self, zc):
        """
        Normalize the composition ``zc`` returned by :meth:`get_state` to the mole fractions of the fluid components.
        """
        return (
            zc if not self.ns else zc[: self.nc_fl] / (1.0 - np.sum(zc[self.nc_fl :]))
        )

    def run_flash(
        self,
        pressure,
        state_spec_2,
        zc,
        state_spec: PhysicsBase.StateSpecification = None,
    ):
        """
        Run the flash at the given state and store its results (self.nu, self.x).

        :param state_spec: Explicit flash_ev dict key  to force the PT-flash entry
                            (e.g., Initialize, compute_total_enthalpy(), compute_saturation()).
                            Only applicable for state_spec > PT; Default None uses self.state_spec.
        :type state_spec: PhysicsBase.StateSpecification, optional
        """
        from darts.physics.base.physics import PhysicsBase

        # Normalize fluid compositions
        zc_norm = self.normalize_fluid_composition(zc)

        # Resolve the active flash key:
        # PH/PS container carries flash_ev[PT] and flash_ev[PH/PS], P/PT only flash_ev[P/PT]
        flash_key = self.state_spec if state_spec is None else state_spec
        flash_ev = self.flash_ev[flash_key]

        # Evaluates flash, then uses getter for nu and x - for compatibility with DARTS-flash
        flash_ev.evaluate(pressure, state_spec_2, zc_norm)
        self.flash_results = flash_ev.get_flash_results()

        # Get temperature directly from state (P/PT) or flash results (PH/PS)
        self.temperature = (
            self.flash_results.temperature
            if flash_key > PhysicsBase.StateSpecification.PT
            else state_spec_2
        )

        self.nu = np.array(self.flash_results.nu)

        try:
            self.x = np.array(self.flash_results.X).reshape(self.np_fl, self.nc_fl)
        except ValueError as e:
            raise RecoverableEvaluationError(
                f"flash returned {len(self.nu)} phases for a {self.np_fl}-phase property container "
                f"at p={pressure}, {state_spec_2}, z={zc}"
            ) from e

        # Set present phase idxs
        ph = np.array([j for j in range(self.np_fl) if self.nu[j] > 0], dtype=int)

        if ph.size == 1:
            self.x[ph[0]] = zc_norm

        return ph

    def evaluate_mass_source(self, pressure, temperature, zc):
        self.dX = np.zeros(len(self.kinetic_rate_ev))
        for _j, reaction in self.kinetic_rate_ev.items():
            dm, self.dX[_j] = reaction.evaluate(
                pressure, temperature, self.x, self.sat[-1]
            )
            self.mass_source += dm

        return self.mass_source

    def evaluate_flash(
        self,
        state: value_vector,
        state_spec: PhysicsBase.StateSpecification = None,
    ):
        """
        Run the flash at the given state and store the results on this container.

        After this call, ``ph``, ``nu``, ``x``, ``pressure`` and ``temperature`` hold
        the flash output for `state`. Derived phase properties are computed separately
        by :meth:`evaluate_properties`, so that tabulated flash results (see
        :class:`~darts.physics.base.operator_evaluator.FlashOperators`) can be
        restored via :meth:`set_flash_results` without re-flashing.

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        :param state_spec: Explicit flash_ev dict key  to force the PT-flash entry
                            (e.g., Initialize, compute_total_enthalpy(), compute_saturation()).
                            Only applicable for state_spec > PT; Default None uses self.state_spec.
        :type state_spec: PhysicsBase.StateSpecification, optional
        """
        # Composition vector and pressure from state:
        pressure, state_spec_2, zc = self.get_state(state)

        self.clean_arrays()

        self.ph = self.run_flash(pressure, state_spec_2, zc, state_spec)
        self.pressure = pressure
        assert self.pressure is not None, (
            "PropertyContainer does not specify self.pressure, should be set to "
            "pressure in case of pressure-based flash, "
            "self.flash.pressure in case of volume-based flash"
        )
        assert self.temperature is not None, (
            "PropertyContainer does not specify self.temperature, should be set to "
            "constant temperature in case of isothermal physics, "
            "self.flash.temperature in case of thermal"
        )

    def flash_row_width(self) -> int:
        """
        Fixed float-row width needed to round-trip flash results through the C++ flash point store
        (see :meth:`~darts.physics.base.operator_evaluator.FlashOperators.attach_point_store`).
        Part of the mandatory flash-row contract together with :meth:`get_flash_snapshot`
        and :meth:`set_flash_results` -- a subclass overriding any one of the three must
        override all three (see :func:`~darts.physics.base.operator_evaluator.assert_flash_snapshot_consistent`).

        :return: Row width = nu (np_fl) + x (np_fl * nc_fl) + temperature (1) + pressure (1)
        :rtype: int
        """
        return self.np_fl + self.np_fl * self.nc_fl + 2

    def get_flash_snapshot(self, row: np.ndarray) -> None:
        """
        Pack the flash results currently held by this container (set by :meth:`evaluate_flash`) into ``row``,
        so :meth:`set_flash_results` can restore them later without re-flashing.

        ``ph`` is not stored: it is a deterministic function of ``nu`` (see
        :meth:`set_flash_results`), so it needs no slot of its own.

        :param row: Pre-allocated row of length >= :meth:`flash_row_width`
        :type row: numpy.ndarray
        """
        row[: self.np_fl] = self.nu
        row[self.np_fl : self.np_fl + self.np_fl * self.nc_fl] = self.x.ravel()
        row[self.np_fl + self.np_fl * self.nc_fl] = self.temperature
        row[self.np_fl + self.np_fl * self.nc_fl + 1] = self.pressure

    def set_flash_results(
        self,
        row: np.ndarray,
        state,
        state_spec: PhysicsBase.StateSpecification = None,
    ) -> None:
        """
        Restore flash results from a row produced by :meth:`get_flash_snapshot`,
        skipping :meth:`run_flash`.

        Leaves the container in the same state as :meth:`evaluate_flash` at the
        state the row was taken, so :meth:`evaluate_properties` can follow.

        :param row: Row obtained from :meth:`get_flash_snapshot` (or read back from
                    the flash point store)
        :type row: numpy.ndarray
        :param state: state the row was taken at [pres, comp_0, ..., comp_N-1, temperature (optional)], which holds
                      the feed composition of the flash results
        :type state: value_vector
        :param state_spec: Key of the ``flash_ev`` dict of the flash that produced the row; default None is the
                      native flash of ``self.state_spec``
        :type state_spec: PhysicsBase.StateSpecification, optional
        """
        self.clean_arrays()
        self.nu = row[: self.np_fl].copy()
        self.x = (
            row[self.np_fl : self.np_fl + self.np_fl * self.nc_fl]
            .reshape(self.np_fl, self.nc_fl)
            .copy()
        )
        self.ph = np.flatnonzero(self.nu > 0)
        self.temperature = row[self.np_fl + self.np_fl * self.nc_fl]
        self.pressure = row[self.np_fl + self.np_fl * self.nc_fl + 1]

        # Stateless property evaluation requires to set flash results to DARTSFlash object
        if state_spec is None:
            state_spec = self.state_spec
        if isinstance(self.flash_ev[state_spec], DARTSFlash):
            self._set_flash_ev_results(state, state_spec)

    def _set_flash_ev_results(self, state, state_spec) -> None:
        """
        Make ``flash_ev.get_flash_results()`` return the flash results held by this container, so that the
        EoS property evaluators that read the phase EoS and root from the flash result (see
        :meth:`~darts.physics.eos_physics.EoSPhysics.get_density_ev_from_flash`) are consistent with
        results restored from a row rather than from the last flash evaluation.

        Results are (re)built from the stateless arrays (p, T, z, nu, x) -- the EoS and root of each phase follow
        from the FlashParams -- of the flash ``flash_ev[state_spec]``, which produced the snapshot: as ``FlashResults``
        for a PTFlash and as ``PXFlashResults`` otherwise. They hold until the next ``flash_ev.evaluate()``.
        """
        flash_ev = self.flash_ev[state_spec]
        z = self.normalize_fluid_composition(self.get_state(state)[2])
        if flash_ev.flash_type <= DARTSFlash.FlashType.PTFlash:
            self.flash_results = FlashResults(
                flash_ev.flash_params, StateSpecification.TEMPERATURE
            )
        else:
            self.flash_results = PXFlashResults(
                flash_ev.flash_params,
                StateSpecification.ENTHALPY
                if flash_ev.flash_type == DARTSFlash.FlashType.PHFlash
                else StateSpecification.ENTROPY,
            )
        self.flash_results.set_flash_results(
            float(self.pressure),
            float(self.temperature),
            list(z),
            list(self.nu),
            list(self.x.ravel()),
        )
        flash_ev.set_flash_results(self.flash_results)

    def evaluate_properties(self, state):
        """
        Evaluate derived phase properties from the flash results currently held by
        this container (set by :meth:`evaluate_flash` or :meth:`set_flash_results`).

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        """
        _, _, zc = self.get_state(state)

        for j in self.ph:
            M = np.sum(self.Mw[: self.nc_fl] * self.x[j][: self.nc_fl])

            self.dens[j] = self.density_ev[self.phases_name[j]].evaluate(
                self.pressure, self.temperature, self.x[j, :]
            )  # output in [kg/m3]
            self.dens_m[j] = (
                self.dens[j] / M
            )  # molar density [kg/m3]/[kg/kmol]=[kmol/m3]
            self.mu[j] = self.viscosity_ev[self.phases_name[j]].evaluate(
                self.pressure, self.temperature, self.x[j, :], self.dens[j]
            )  # output in [cp]

            self.x_mass[j, :] = (self.x[j, : self.nc_fl] * self.Mw[: self.nc_fl]) / sum(
                self.x[j, : self.nc_fl] * self.Mw[: self.nc_fl]
            )

        self.compute_saturation()

        # Extract every appended history variable by label, preserving the physics-declared
        # order. history_labels is populated by PhysicsBase.add_property_region; when it's
        # empty but n_history > 0 we fall back to the legacy single-trailing-scalar layout and
        # assume the sole variable is named "sg_max".
        if self.n_history:
            tail = np.asarray(state)[-self.n_history :]
            labels = (
                self.history_labels
                if len(self.history_labels) == self.n_history
                else ["sg_max"]
            )
            self.history_values = {
                label: float(tail[k]) for k, label in enumerate(labels)
            }
        else:
            self.history_values = {}

        # Dispatch to history-aware evaluators: unpack {label: value} as kwargs so concrete
        # evaluators can accept any subset of history variables by name (e.g. sg_max=...).
        # Plain evaluators without the mixin are called with sat only, unchanged.
        if isinstance(self.capillary_pressure_ev, dict):
            for j in range(self.np_fl):
                pc_ev = self.capillary_pressure_ev[self.phases_name[j]]
                if self.history_values and isinstance(pc_ev, HistoryAwareCapPressure):
                    self.pc[j] = pc_ev.evaluate(self.sat[j], **self.history_values)
                else:
                    self.pc[j] = pc_ev.evaluate(self.sat[j])
        else:
            self.pc[:] = self.capillary_pressure_ev.evaluate(self.sat)

        for j in self.ph:
            kr_ev = self.rel_perm_ev[self.phases_name[j]]
            if self.history_values and isinstance(kr_ev, HistoryAwareRelPerm):
                self.kr[j] = kr_ev.evaluate(self.sat[j], **self.history_values)
            else:
                self.kr[j] = kr_ev.evaluate(self.sat[j])

        for j in range(self.ns):
            idx = self.np_fl + j
            # a solid saturation is its state z_s, the solid's fraction of the whole pore volume, while the fluid
            # saturations are fractions of the fluid volume phi_f = 1 - sum(z_s); reaction rates and outputs read
            # the solid saturation on this basis
            self.sat[idx] = zc[self.nc_fl + j]
            self.dens[idx] = self.density_ev[self.phases_name[idx]].evaluate(
                self.pressure, self.temperature
            )
            self.dens_m[idx] = self.dens[idx] / self.Mw[self.nc_fl + j]

        self.mass_source = self.evaluate_mass_source(
            self.pressure, self.temperature, zc
        )

        return

    def evaluate(self, state: value_vector):
        """
        Evaluate the phase properties. Phase properties used only in the energy conservation equation
        are evaluated using a different method.

        Composition of :meth:`evaluate_flash` and :meth:`evaluate_properties`. Subclasses
        overriding this method monolithically opt out of flash-result reuse (see
        :func:`~darts.physics.base.operator_evaluator.supports_flash_reuse`).

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        """
        self.evaluate_flash(state)
        self.evaluate_properties(state)

        return

    def evaluate_batch(self, states: np.ndarray):
        """
        Evaluate the phase properties of many states at once (optional batch protocol).

        The operator sets with a vectorised assembly (:class:`ReservoirOperators`, :class:`WellOperators`,
        :class:`WellCtrlOperators`) call it when an OBL interpolator asks for many new supporting points, and evaluate
        with :meth:`evaluate`, one point at a time, the points it leaves out (``PropertyBatch.evaluated`` False) or
        all points when it returns ``None``. An implementation must give for every evaluated point the values
        :meth:`evaluate` gives for that state; when it repeats the arithmetic of :meth:`evaluate` operation by
        operation the operator values are bitwise identical to the scalar ones. The operator sets themselves call
        ``diffusion_ev[phase].evaluate()`` once per batch and ``permporo_mult_ev.evaluate(phi_f)`` once per distinct
        ``phi_f``, and use the scalar path for thermal physics and for states that need composition extrapolation.
        A subclass that overrides :meth:`evaluate_flash` or :meth:`evaluate_properties` must override this method
        too: the operator sets do not use a batch form defined above the class that last overrides either of them.

        The default returns ``None``: the container has no batch support.

        :param states: states, one per row, laid out as for :meth:`evaluate`
        :type states: np.ndarray
        :returns: properties of the states, or ``None`` if the container cannot evaluate them as a batch
        :rtype: PropertyBatch | None
        """
        return None

    def evaluate_thermal(self, state):
        """
        Evaluate the phase properties used only in the energy conservation equation

        :param state: state variables [pres, comp_0, ..., comp_N-1, temperature (optional)]
        :type state: value_vector
        """
        for j in self.ph:
            self.enthalpy[j] = self.enthalpy_ev[self.phases_name[j]].evaluate(
                self.pressure, self.temperature, self.x[j, :]
            )  # kJ/kmol
            self.cond[j] = self.conductivity_ev[self.phases_name[j]].evaluate(
                self.pressure, self.temperature, self.x[j, :], self.dens[j]
            )

        for j in range(self.ns):
            idx = self.np_fl + j
            self.enthalpy[idx] = self.enthalpy_ev[self.phases_name[idx]].evaluate(
                self.pressure, self.temperature, self.x[0, :]
            )
            self.cond[idx] = self.conductivity_ev[self.phases_name[idx]].evaluate()

        # Heat source and Reaction enthalpy
        self.energy_source = 0.0
        for _, energy_source in self.energy_source_ev.items():
            self.energy_source += energy_source.evaluate(state)

        for _, reaction in self.kinetic_rate_ev.items():
            self.energy_source += reaction.evaluate_enthalpy(
                self.pressure, self.temperature, self.x, self.sat[-1]
            )

        return

    def set_output_props(self, props: dict):
        """
        :param props: Dictionary of lambdas with output properties to be evaluated
        :type props: dict[str, lambda]
        """
        self.output_props = props
        return
