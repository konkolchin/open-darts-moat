"""
Density of an absent phase in the gravity term, and saturation weights of the gravity face density.

:class:`ReservoirOperators` hold 0 in ``GRAV_OP`` of a phase absent from a state, so the gravity term of a face
between a cell with and a cell without the phase averages the density with 0. The operators of
:class:`AbsentPhaseDensity` write into ``GRAV_OP`` of every absent phase the density of the phase that would form
there, the incipient phase: that of the tie-line through a two-phase composition at the pressure and temperature of
the state. The rules 'binary' and 'nfp' choose another tie-line for an absent gas, and the face options write the
saturation operator ``SAT_OP`` of the reservoir operators: 'present' 1 or 0 for a present or absent fluid phase,
'signed' the signed saturation of the negative flash for the absent phase of a single-phase state.

``model.params.gravity_face_density`` chooses how the engine averages ``GRAV_OP`` over a face:
``sim_params.grav_density_mean`` takes the mean of the two cells (the incipient density),
``sim_params.grav_density_saturation`` weights them with max(``SAT_OP``, 0) + 1e-10 (the saturation-weighted
density) and is required by the faces 'present' and 'signed'.

``SAT_OP`` also enters the potential energy of thermal models with ``reservoir.grav_acceleration_for_spe != 0``,
DFM well connections, pipes and mechanics: use the faces only in models without them. The well operators keep their
saturations, so a perforation face weights the face value of the reservoir cell against the saturation of the well
cell. With more than two components the faces need ``extrapolation_flag=False``, since extrapolation would fit
``SAT_OP`` beyond the composition simplex.
"""

import math

import numpy as np

from darts.physics.base.operator_evaluator import ReservoirOperators, WellOperators
from darts.physics.base.physics import PhysicsBase


class AbsentPhaseDensity:
    """
    Density of an absent phase and the face option of the reservoir operators; :meth:`install` puts them in place.

    Rules for the density of an absent gas in a state with brine only (an absent brine, and every absent phase in
    the well operators, always take the 'injected' tie-line):

    - 'injected': the tie-line of the property-container flash of the composition ``incipient_z`` at the pressure
      and temperature of the state; a phase that this flash does not give, or whose density is not finite, keeps 0.
      For a binary every two-phase composition gives this one tie-line. With impurities, :meth:`injected_z` builds
      half water and half the dry injected gas.
    - 'binary': the gas of the tie-line of the carrier-water binary, the other components absent
      (:meth:`TieLineFlash.carrier_line`); where it does not converge, that of 'injected'.
    - 'nfp': the gas of the negative flash through the composition of the state, where it converges at nu < 0
      (:meth:`TieLineFlash.split`); elsewhere that of 'injected'.

    :param incipient_z: the nc - 1 state compositions (last component eliminated) of the 'injected' flash
    :param rule: 'injected', 'binary' or 'nfp'
    :param face: None, 'present' or 'signed' (rule 'nfp' only): see the module docstring
    :param tie_line_flash: :class:`darts.physics.properties.tie_line_flash.TieLineFlash` of the property
        containers' components, for the rules 'binary' and 'nfp'
    :param gas: name of the gas phase, for the rules 'binary' and 'nfp'
    :param brine: name of the brine phase, for the rules 'binary' and 'nfp'
    """

    def __init__(
        self,
        incipient_z,
        rule='injected',
        face=None,
        tie_line_flash=None,
        gas='V',
        brine='Aq',
    ):
        if rule not in ('injected', 'binary', 'nfp'):
            raise ValueError(f"rule {rule!r}: 'injected', 'binary' or 'nfp'")
        if face not in (None, 'present', 'signed'):
            raise ValueError(f"face {face!r}: None, 'present' or 'signed'")
        if face == 'signed' and rule != 'nfp':
            raise ValueError("face 'signed' requires rule 'nfp'")
        if rule != 'injected' and tie_line_flash is None:
            raise ValueError(f'rule {rule!r} requires a tie_line_flash')
        self.incipient_z = tuple(incipient_z)
        self.rule, self.face, self.tie_line_flash = rule, face, tie_line_flash
        self.gas, self.brine = gas, brine

    @staticmethod
    def injected_z(components, dry_gas, water='H2O'):
        """
        ``incipient_z`` of half water and half dry injected gas.

        :param components: component names in the order of the physics
        :param dry_gas: {component: mole fraction} of the dry injected gas
        :returns: the first nc - 1 entries of z*, z*_water = 0.5 and z*_c = 0.5 dry_gas[c]
        """
        if water not in components or not set(dry_gas) <= set(components):
            raise ValueError(
                f'dry_gas {list(dry_gas)}, water {water!r}: not in {list(components)}'
            )
        return tuple(
            0.5 if c == water else 0.5 * dry_gas.get(c, 0.0) for c in components[:-1]
        )

    def install(self, physics, wells=True):
        """
        Replace the :class:`ReservoirOperators` of every region of ``physics`` and, with ``wells``, its
        :class:`WellOperators`.

        Call it in a ``set_operators`` override after the base ``set_operators``, with this object made in the
        constructor path of the model (e.g. ``set_physics``): the parallel evaluators rebuild the model from its
        constructor arguments and call ``set_operators`` in every worker.
        """
        if physics.cache:
            raise ValueError(
                'AbsentPhaseDensity needs PhysicsBase(cache=False): the OBL point cache does not key on the rule'
            )

        def replace(ops, base, cls):
            if type(ops) is not base:
                raise TypeError(
                    f'install() replaces {base.__name__}, not {type(ops).__name__}'
                )
            return cls(
                ops.property,
                physics.thermal,
                extrapolation_flag=physics.extrapolation_flag,
                dz=physics.dz,
                absent_phase_density=self,
            )

        for region in physics.regions:
            physics.reservoir_operators[region] = replace(
                physics.reservoir_operators[region],
                ReservoirOperators,
                AbsentPhaseDensityOperators,
            )
        if wells:
            physics.well_operators = replace(
                physics.well_operators, WellOperators, AbsentPhaseDensityWellOperators
            )


class _AbsentPhaseDensity:
    """Operator-set mixin: the density of an absent phase, and the rules and faces of :class:`AbsentPhaseDensity`
    where ``node_rules`` is set."""

    node_rules = False

    def __init__(self, *args, absent_phase_density, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = self.absent_phase_density = absent_phase_density
        prop = self.property
        if prop.state_spec > PhysicsBase.StateSpecification.PT:
            raise NotImplementedError(
                'P or PT states only: the flash of incipient_z needs T'
            )
        if len(cfg.incipient_z) != self.nc - 1:
            raise ValueError(
                f'incipient_z needs nc - 1 = {self.nc - 1} entries, got {len(cfg.incipient_z)}'
            )
        if self.node_rules and cfg.face and self.extrapolation_flag and self.nc > 2:
            raise ValueError(
                f'face {cfg.face!r} with nc > 2 needs extrapolation_flag=False'
            )
        if cfg.rule != 'injected':
            names = list(prop.phases_name)
            if cfg.gas not in names or cfg.brine not in names:
                raise ValueError(
                    f'phases {names}: no gas {cfg.gas!r} or brine {cfg.brine!r}'
                )
            comps = list(prop.components_name)
            if cfg.tie_line_flash.components != comps:
                raise ValueError(
                    f'tie_line_flash components {cfg.tie_line_flash.components} differ '
                    f'from the container components {comps}'
                )
            self.gas, self.brine = names.index(cfg.gas), names.index(cfg.brine)
        self.incipient_densities = {}  # (p, *state[nc:]) -> 'injected' densities
        self.carrier_densities = {}  # (p, T) -> gas density of the carrier line
        self.nf_fallbacks = set()  # 'nfp': brine-only node states kept at 'injected'

    def incipient_density(self, state):
        """Densities [kg/m3] of the phases of the property-container flash of ``incipient_z`` at the pressure and
        temperature of ``state`` (0 for a phase it does not give or whose density is not finite), cached; the
        container is then evaluated at ``state`` again."""
        key = (state[0], *state[self.nc :])
        rho = self.incipient_densities.get(key)
        if rho is None:
            prop = self.property
            z = self.absent_phase_density.incipient_z
            prop.evaluate(np.array([state[0], *z, *state[self.nc :]]))
            ph = np.atleast_1d(prop.ph).tolist()
            rho = np.array(
                [prop.dens[j] if j in ph else 0.0 for j in range(self.np_fl)]
            )
            rho = self.incipient_densities[key] = np.where(np.isfinite(rho), rho, 0.0)
            prop.evaluate(state)
            if self.thermal:
                prop.evaluate_thermal(state)
        return rho

    def evaluate(self, state, values):
        # only states of more than two components are extrapolated
        if self.nc > 2 and self.extrapolation_flag:
            if self.apply_extrapolation(state, values):
                return 0
        ret = super().evaluate(state, values)
        cfg, ph = self.absent_phase_density, np.atleast_1d(self.property.ph).tolist()
        absent = [j for j in range(self.np_fl) if j not in ph]
        if absent:
            st, v = state.to_numpy(), values.to_numpy()
            v[[self.GRAV_OP + j for j in absent]] = self.incipient_density(st)[absent]
            if self.node_rules and cfg.rule != 'injected' and len(ph) == 1:
                self._single_phase_node(st, v, ph[0])
        if self.node_rules and cfg.face == 'present':
            s = values.to_numpy()[self.SAT_OP : self.SAT_OP + self.np_fl]
            s[:] = s > 0.0
        return ret

    def _single_phase_node(self, state, v, phase):
        """Rules 'binary' and 'nfp' and the face 'signed' at a node that holds ``phase`` only; a node where they find no
        tie-line, or where an evaluator fails, keeps the 'injected' density and gets the weight -1."""
        cfg = self.absent_phase_density
        tlf, signed = cfg.tie_line_flash, cfg.face == 'signed'
        brine = phase == self.brine
        if not (brine or (signed and phase == self.gas)):
            return
        rho = s = math.nan
        try:
            p, T, z = self.property.get_state(state)
            if not brine:  # face 'signed' at a gas-only node: beyond the gas end
                r = tlf.split(p, T, z)
                if r is not None and r[0] > 1.0:
                    s = tlf.signed_saturations(p, T, *r)[1]
            elif cfg.rule == 'binary':
                rho = self.carrier_densities.get((p, T))
                if rho is None:
                    r = tlf.carrier_line(p, T)
                    rho = math.nan if r is None else tlf.densities(p, T, r[1], r[2])[0]
                    self.carrier_densities[(p, T)] = rho
            else:  # 'nfp': beyond the brine end
                r = tlf.split(p, T, z)
                if r is not None and r[0] < 0.0:
                    rho = tlf.densities(p, T, r[1], r[2])[0]
                    if signed and math.isfinite(rho):
                        s = tlf.signed_saturations(p, T, *r)[0]
        except Exception:  # an evaluator that fails at this node
            rho = s = math.nan
        if math.isfinite(rho):
            v[self.GRAV_OP + self.gas] = rho
        elif brine and cfg.rule == 'nfp':
            self.nf_fallbacks.add(tuple(state.tolist()))
        if signed:
            row = self.SAT_OP + (self.gas if brine else self.brine)
            v[row] = s if -1.0 <= s <= 0.0 else -1.0


class AbsentPhaseDensityOperators(_AbsentPhaseDensity, ReservoirOperators):
    """:class:`ReservoirOperators` with the density of an absent phase, the rules and the face option of
    :class:`AbsentPhaseDensity`."""

    node_rules = True


class AbsentPhaseDensityWellOperators(_AbsentPhaseDensity, WellOperators):
    """:class:`WellOperators` with the 'injected' density of an absent phase; the saturations are kept."""
