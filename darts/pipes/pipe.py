"""
Differences between this script and the DFM velocity evaluator in DWell:
- https://gitlab.com/open-darts/open-darts/-/commit/b0aa26cb9beb90a10bb1b4e3db5291399607f46d
Revert the density averaging method here (now it is similar to DWell):
- https://gitlab.com/open-darts/open-darts/-/commit/0c584d57e8cd20c270057763f3b6bc916cbc695e

Notes:
    - The kinetic energy is not added to the energy conservation equation of the coupled well-reservoir model yet,
    while it is in DWell.

    - When having a DFM pipe:
        - Use 'G' as the name of the gaseous phase
        - Use 'L' as the name of the liquid phase (for a single liquid phase)
        - Use 'L_a' and 'L_b' as the names of the liquid phases (for two liquid phases)
        - Immobile phases after PropertyContainer.np_fl, or phases explicitly listed in Pipe.immobile_phase_names,
          are returned with zero velocity. The drift-flux momentum closure itself is still gas/liquid.
          Mobile-liquid holdup is tracked explicitly as sL (L or L_a + L_b). The C00-adjusted liquid saturations
          retain the original (1 - C00 * sG) form, while explicitly mobile-liquid terms use sL. If an
          immobile phase has nonzero holdup in a DFM pipe segment, the C00-adjusted non-gas factors can still
          treat it as liquid-like holdup; solid blockage or separate immobile-holdup physics is not modeled.
        - Source-boundary momentum calculations assume no immobile phase is present in the source segment. If
          immobile holdup is present there, single-mobile-phase source velocities still use the full pipe area
          rather than an area reduced by immobile-phase saturation.
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import fsolve

from darts.engines import index_vector, value_vector
from darts.nonlinear_solvers import RecoverableEvaluationError
from darts.pipes._velocity import (
    _average_phase_properties,
    _colebrook_fanning,
    _dfm_iteration,
)
from darts.pipes.define_pipe_geometry import PipeGeometry
from darts.pipes.ramp_up_rate import RampUpRate
from darts.pipes.set_initial_conditions import (
    LinearAmbientTemperature,
    SingleAmbientTemperature,
)
from darts.pipes.units import *


@dataclass(frozen=True)
class AdjustmentFuncParams:
    # The following parameters are used in the adjustment function f(G,X) used for calculating the drift velocity
    Xm1 = 1.0
    Xm2 = 0.94
    Gm1 = 300.0
    Gm2 = 700.0
    alpha = 0.001
    lambdaa = 199.0  # lambdaa is used because lambda is a reserved keyword in Python


@dataclass(frozen=True)
class TangUnifiedDFParams:
    A: float
    B: float
    a1: float
    a2: float
    N1: float
    N2: float
    N3: float
    N4: float
    m1: float
    m2: float
    m3: float


# rows of ms_well.dfm.geom, lag and out, and the bits of its momentum lag policy (engines/src/dfm_well.h)
GEO_DZ, GEO_GCOS, GEO_INCL = range(3)
LAG_C00, LAG_VD0, LAG_W0, LAG_SM, LAG_GN, LAG_MUM0, LAG_MUL0, LAG_SIG0 = range(8)
OUT_VG, OUT_VL, OUT_VM, OUT_G, OUT_RHOM, OUT_SG, OUT_SL, OUT_RHOG, OUT_RHOL = range(9)
POL_FRICTION, POL_CLOSURES, POL_ACCEL, POL_UPWIND = 1, 2, 4, 8
# the policy of each momentum preset: the terms of the face momentum residual it takes at the current Newton iterate
MOMENTUM_PRESETS = dict(
    semi_explicit=0,
    implicit_friction=POL_FRICTION,
    implicit_local=POL_FRICTION | POL_CLOSURES,
    fully_implicit=POL_FRICTION | POL_CLOSURES | POL_ACCEL,
)


def _linear_interp_extrap(x, x0, x1, y0, y1):
    return y0 + (y1 - y0) / (x1 - x0) * (x - x0)


class Pipe:
    g = 9.80665 * meter() / second() ** 2  # Gravitational acceleration

    adjustment_func_params = AdjustmentFuncParams()
    bhagwat_ghajar_drift_flux_models = ("bai_2023", "bhagwat_ghajar_2014")
    supported_drift_flux_models = (
        "shi_t2well",
        "tang_2019",
        "bravo_2027",
        *bhagwat_ghajar_drift_flux_models,
    )
    # per-iteration methods that the operator backends bypass ('native' all of them,
    # 'python' _segment_props and _get_local_op_derivatives): a subclass that
    # overrides one needs backend='legacy'
    per_iteration_methods = (
        "eval_phase_vels",
        "eval_phase_vels_and_ders",
        "evaluate",
        "_segment_props",
        "_get_local_op_derivatives",
        "_interface_derivative_blocks",
        "calc_mixture_densities",
    )
    # the lagged friction of begin_attempt; a subclass that overrides one lags the friction in every preset
    friction_methods = (
        "calc_Fanning_friction_factor",
        "calc_Reynolds_number",
        "wang_darcy_friction_factor",
        "colebrook",
    )
    # the lagged drift-flux closures of begin_attempt; a subclass that overrides one lags the closures in every preset
    closure_methods = ("update_profile_parameter", "update_drift_velocity")

    def __init__(
        self,
        pipe_name: str,
        pipe_geometry: PipeGeometry,
        physics,
        reservoir,
        initial_conditions: SingleAmbientTemperature | LinearAmbientTemperature,
        source_sinks: dict = None,
        immobile_phase_names: list[str] | None = None,
        drift_flux_model: str = "shi_t2well",
        tang_parameter_set: str = "olgas",
        friction_model: str | None = None,
        Cmax: float = 1.2,
        Fv: float = 1.0,
        prop_eval_method: str | None = None,
        diff_method: str = "OBL",
        eps_p: float = 1e-4,
        eps_temp: float = 0.1,
        eps_z: float = 0.00001,
        enable_profile_parameter: bool = True,
        enable_drift_velocity: bool = True,
        exclude_top_control_block_from_velocity: bool = False,
        verbose: bool = False,
        backend: str | None = None,
        momentum: str = "semi_explicit",
        momentum_flux: str | None = None,
        momentum_properties: str = "lagged",
        drift_saturation: str = "face",
        momentum_fallback: bool = True,
        sigma_default: float | None = None,
        mu_liquid_default: float | None = None,
    ):
        """
        :param pipe_name: Name of the pipe
        :type pipe_name: str
        :param pipe_geometry: Pipe geometry object
        :type pipe_geometry: PipeGeometry
        :param physics: Physics object for the pipe
        :param reservoir: Reservoir object
        :param initial_conditions: Object containing the initial conditions of the wellbore/pipe
        :type initial_conditions: SingleAmbientTemperature or LinearAmbientTemperature
        :param source_sinks: Dict containing sources or sinks for the momentum equation
        :type source_sinks: dict
        :param immobile_phase_names: Phase names that are thermodynamic phases but are wanted to have zero DFM
                                     velocity in the pipe, e.g. ["Ice"]. These phases are the immobile phases that
                                     are not considered as np_sol in the property container.
        :type immobile_phase_names: list[str] or None
        :param drift_flux_model: Drift-flux closure to use:
                                 - "shi_t2well" retains the historical Holmes/Shi/T2Well style closure
                                 - "tang_2019" uses the unified all-inclination Tang et al. (2019) closure
                                 - "bai_2023" uses the CO2-specific Bai et al. (2023) pipe-flow model, which adopts
                                   Bhagwat and Ghajar (2014) with Bai-specific Reynolds/friction and drift terms
                                 - "bhagwat_ghajar_2014" uses the original Bhagwat and Ghajar (2014) drift-flux
                                   correlation with its Colebrook-White friction term
                                 - "bravo_2027" uses Bravo et al. (Geothermics 143, 103862), equations 11-12,
                                   for vertical gas/liquid flow.
                                   DOI: 10.1016/j.geothermics.2026.103862. Experiments used water/nitrogen
                                   at 20-180 degC; flashing steam at higher temperatures is extrapolation.
        :type drift_flux_model: str
        :param tang_parameter_set: If tang_2019 is used as the drift-flux model, parameterization of the
                                   Tang et al. (2019) unified model. Allowed values are "olgas" and "tuffp".
        :type tang_parameter_set: str
        :param friction_model: Friction-factor closure to use:
                               - None selects "wang_2014" for drift_flux_model="bai_2023" and "colebrook_white" otherwise
                               - "colebrook_white" uses Colebrook-White correlation to calculate the friction factor
                               - "wang_2014" uses the Wang et al. (2014) supercritical-CO2 friction factor adopted by Bai et al.
        :type friction_model: str or None
        :param Cmax: A user-specified maximum profile parameter that can be tuned to match the observations and
                     could have a value between 1.0 and 1.5. It is set to:
                     --> 1.2 in ECLIPSE according to Shi et al. paper (Drift-Flux Modeling of Two-Phase Flow in Wellbores)
                     --> 1.0 in a wellbore simulator in Tonken et al. paper (A transient geothermal wellbore simulator)
        :type Cmax: float
        :param Fv: A multiplier on the flooding velocity fraction, set to be 1 by default, and its value can be tuned
                   to fit the observations.
        :type Fv: float
        :param prop_eval_method: Method for evaluation of wellbore phase properties to calculate phase velocities
                                 "OBL" for OBL approach and "direct" for direct usage of property evaluators.
                                 None (default) selects "OBL" for a pipe with diff_method "OBL" that overrides no
                                 per-iteration method and whose property_itor reproduces the engine's well operators
                                 (checked by bind_engine), and "direct" with a warning for any other pipe.
                                 Note that using the OBL approach may lead to non-zero phase saturation where saturation
                                 is expected to be zero or non-one phase saturation where saturation is expected to be 1.
                                 This leads to instability of evaluation of wellbore phase velocities. To avoid this
                                 either use a larger OBL resolution or use the direct method as a safe approach.
                                 If the OBL approach is used, the following point need to be followed when creating
                                 the model:
                                 - In output_props of the property container, specify phase saturation, density,
                                   viscosity, and mass composition of each phase with appropriate names as keys.
        :type prop_eval_method: str or None
        :param diff_method: Method for differentiation of wellbore phase velocities with respect to the primary
                            variables. "OBL" for OBL diff (default) and "numerical" for numerical diff
        :type diff_method: str
        :param eps_p: If diff_method is numerical, this variable will be used. It is a very small value used for
                      numerically differentiating pipe phase velocities with respect to pressure
        :type eps_p: float
        :param eps_temp: If diff_method is numerical, this variable will be used. It is a very small value used for
                         numerically differentiating pipe phase velocities with respect to temperature
        :type eps_temp: float
        :param eps_z: If diff_method is numerical, this variable will be used. It is a very small value used for
                      numerically differentiating pipe phase velocities with respect to composition
        :type eps_z: float
        :param verbose: Whether to display extra info about PipeModel
        :param enable_profile_parameter: Whether to calculate and use profile parameter for multiphase flow. If False,
                                         profile parameter is set to one.
        :type enable_profile_parameter: bool
        :param enable_drift_velocity: Whether to calculate and use drift velocity for multiphase flow. If False,
                                      drift velocity is set to zero.
        :type enable_drift_velocity: bool
        :param exclude_top_control_block_from_velocity: If True, interface 0 uses segment 1 for phase properties
                                                        in the DFM velocity closure. The pressure gradient still
                                                        uses segment 0 and 1, but the ghost wellhead/control
                                                        block is not used for saturation, density, viscosity,
                                                        composition, profile parameter, or drift velocity. Enable
                                                        this for DFM production wells controlled by the C++
                                                        wellhead rate-control block in PH formulation. In that
                                                        setup, the C++ control equation keeps the wellhead/control
                                                        block pressure as the rate-control unknown, while the
                                                        remaining primary variables are constrained from the first
                                                        physical segment. For PH formulation, this means the
                                                        control block can have a different pressure but the same
                                                        enthalpy as the first physical segment. Flashing that
                                                        artificial pressure-enthalpy pair can produce nonphysical
                                                        temperature/saturation, so those phase properties should
                                                        not be used in the DFM velocity closure.
        :type exclude_top_control_block_from_velocity: bool
        :type verbose: boolean
        :param backend: Evaluation of the phase velocities in a Newton iteration:
                        - "legacy": the segment properties of prop_eval_method
                        - "python": 'operators' properties, the phase saturations and densities of the engine's well
                          operators with the arithmetic in Python; needs prop_eval_method="OBL", diff_method="OBL",
                          no override of a per-iteration method and the well operators as the property source
                        - "native": 'operators' properties with the arithmetic in C++, inside the engine's assembly;
                          needs what "python" needs
                        - None (default): "native" for a pipe that meets these needs, otherwise "legacy" with a
                          warning
        :type backend: str or None
        :param momentum: Momentum preset of the face mass flux G, which the engine eliminates at every assembly:
                         - "semi_explicit": the scheme of DARTS-well (Moslehi et al., CMAME 2026), with the wall
                           friction, the drift-flux closures and the momentum flux lagged, so that G has a closed form
                         - "implicit_friction": the wall friction at the current Newton iterate, solved per interface,
                           so the flow approaches a steady state monotonically also at timesteps far above the friction
                           time, where the lagged friction oscillates from step to step. Needs the native backend
                         - "implicit_local": also the drift-flux profile parameter and drift velocity of shi_t2well or
                           tang_2019 at the current Newton iterate, on the saturations of the mobile phases normalised
                           to sum to 1, with a smooth weight of thin liquid films; slip then follows the current state.
                           Needs the native backend
                         - "fully_implicit": also the momentum flux at the current Newton iterate, with G solved for
                           the whole well at once and a Jacobian block that couples all segments of the well; for
                           wells of up to 100 segments. Needs the native backend
                         Viscosities, interfacial tension and boundary momentum stay lagged in every
                         preset. A subclass that overrides calc_Fanning_friction_factor or a method it calls through
                         self (Pipe.friction_methods) runs "semi_explicit", with a warning; one that overrides a
                         closure (Pipe.closure_methods), another drift-flux model, or enable_profile_parameter or
                         enable_drift_velocity False, lags the closures ("implicit_friction", or "fully_implicit"
                         with lagged closures, which needs a pipe without immobile phases), with a warning.
        :type momentum: str
        :param momentum_flux: Stencil of the momentum flux. The current momentum flux of "fully_implicit" takes
                              "upwind" (None), each phase differenced in its flow direction, or "centred", the
                              stencil of the lagged momentum flux of the other presets, which takes None or "centred".
                              "upwind" can cycle where a feed joins or splits the flow
        :param momentum_properties: Time level of the viscosities and interfacial tension: "lagged"
        :param drift_saturation: Saturation of the drift-flux closures: "face"
        :param momentum_fallback: Whether a well whose evaluation at an implicit preset fails in an assembly (a face
                                  or well solve that fails, or a velocity that is not finite) drops one preset at a
                                  time for the rest of the timestep attempt, "fully_implicit" to "implicit_local"
                                  ("implicit_friction" with lagged closures), then to the "semi_explicit" closed
                                  form; if False, the attempt fails
        :type momentum_fallback: bool
        :param sigma_default: "implicit_local": interfacial tension [N/m] of the closures at a face without liquid in
                              a well that held no liquid at the previous timestep, which the face uses if it gains
                              liquid in the timestep. None: the well then runs "semi_explicit" for the attempt
        :type sigma_default: float or None
        :param mu_liquid_default: "implicit_local": liquid viscosity [Pa s] of tang_2019 at such a face, as
                                  sigma_default
        :type mu_liquid_default: float or None
        """
        assert pipe_name == pipe_geometry.pipe_name, (
            "Pipe names in pipe_name and pipe_geometry are not identical!"
        )
        self.name = pipe_name
        self.geometry = pipe_geometry

        # Check if mobile phase names and number of mobile phases are as expected. Then, store phase indices.
        phase_names = physics.phases
        pc = physics.property_containers[0]
        immobile_phase_names = (
            [] if immobile_phase_names is None else list(immobile_phase_names)
        )
        unknown_immobile_phases = set(immobile_phase_names) - set(phase_names)
        assert not unknown_immobile_phases, (
            f"Immobile phase(s) {sorted(unknown_immobile_phases)} are not found in the list of phases!"
        )
        thermodynamic_phase_names = phase_names[: pc.np_fl]
        mobile_phase_names = [
            phase_name
            for phase_name in thermodynamic_phase_names
            if phase_name not in immobile_phase_names
        ]
        self.n_mobile_phases = len(mobile_phase_names)
        assert "G" in mobile_phase_names, (
            "Gaseous phase with the name 'G' is not found in the list of phases!"
        )
        self.g_idx = phase_names.index("G")
        if self.n_mobile_phases == 2:
            assert "L" in mobile_phase_names, (
                "Liquid phase with the name 'L' is not found in the list of phases!"
            )
            self.l_idx = phase_names.index("L")
        elif self.n_mobile_phases == 3:
            assert "L_a" in mobile_phase_names, (
                "Liquid phase with the name 'L_a' is not found in the list of phases!"
            )
            assert "L_b" in mobile_phase_names, (
                "Liquid phase with the name 'L_b' is not found in the list of phases!"
            )
            self.la_idx = phase_names.index("L_a")
            self.lb_idx = phase_names.index("L_b")
        else:
            raise Exception(
                f"{self.n_mobile_phases} DFM mobile phase(s) is not supported! "
                f"Mobile phase list: {mobile_phase_names}; "
                f"immobile phase list: {immobile_phase_names}; "
                f"thermodynamic phase list: {thermodynamic_phase_names}; "
                f"full phase list: {phase_names}"
            )

        self.isothermal = not physics.thermal
        if self.isothermal:
            assert pc.temperature is not None, (
                "If model is isothermal, system_temperature must be specified!"
            )

        self.system_temperature = pc.temperature
        self.p_idx = physics.vars.index("pressure")

        self.physics = physics

        self.reservoir = reservoir

        self.initial_conditions = initial_conditions

        source_sinks = {} if source_sinks is None else source_sinks
        for source_sink in source_sinks.values():
            # RampUpRate is supported fow now
            assert isinstance(source_sink, RampUpRate), (
                "source_sink must be of the type RampUpRate!"
            )
            assert pipe_name == source_sink.pipe_name, (
                "Pipe names in pipe_name and source_sink are not identical!"
            )
        self.source_sinks = source_sinks

        if drift_flux_model not in self.supported_drift_flux_models:
            raise ValueError(
                "drift_flux_model must be one of "
                f"{', '.join(repr(model) for model in self.supported_drift_flux_models)}."
            )
        self.drift_flux_model = drift_flux_model

        if self.drift_flux_model == "bravo_2027":
            inclination_angles = np.asarray(
                pipe_geometry.inclination_angle_radian, dtype=float
            )
            if np.any(np.abs(np.sin(inclination_angles)) > 1e-10):
                raise ValueError(
                    "drift_flux_model='bravo_2027' requires a vertical pipe."
                )

        if friction_model is None:
            friction_model = (
                "wang_2014"
                if self.drift_flux_model == "bai_2023"
                else "colebrook_white"
            )
        if friction_model not in ("colebrook_white", "wang_2014"):
            raise ValueError(
                "friction_model must be either 'colebrook_white' or 'wang_2014'."
            )
        self.friction_model = friction_model

        if tang_parameter_set not in ("olgas", "tuffp"):
            raise ValueError("tang_parameter_set must be either 'olgas' or 'tuffp'.")
        self.tang_parameter_set = tang_parameter_set

        self.Cku = 142
        self.Cw = 0.008

        if self.drift_flux_model == "shi_t2well":
            # I did not see anywhere to tell if I can use linear interp and extra here or not.
            if Cmax == 1:
                a1 = 0.06
                a2 = 0.21
                m0 = 1.85
                n1 = 0.21
                n2 = 0.95
            elif 1 < Cmax <= 1.5:
                # Linear interpolation/extrapolation from the two anchor points Cmax=1 and Cmax=1.2
                a1 = 0.06
                a2 = _linear_interp_extrap(Cmax, 1.0, 1.2, 0.21, 0.12)
                m0 = _linear_interp_extrap(Cmax, 1.0, 1.2, 1.85, 1.27)
                n1 = _linear_interp_extrap(Cmax, 1.0, 1.2, 0.21, 0.24)
                n2 = _linear_interp_extrap(Cmax, 1.0, 1.2, 0.95, 1.08)
            else:
                raise ValueError("Cmax value is out of the allowed range [1 to 1.5]")

            self.Fv = Fv
            self.profile_A = Cmax
            self.B = 2 / Cmax - 1.0667
            if isinstance(pipe_geometry.inclination_angle_radian, float):
                self.m = (
                    m0
                    * (np.cos(pipe_geometry.inclination_angle_radian) ** n1)
                    * (1 + np.sin(pipe_geometry.inclination_angle_radian)) ** n2
                    * np.ones(pipe_geometry.num_interfaces)
                )
            elif isinstance(pipe_geometry.inclination_angle_radian, np.ndarray):
                self.m = (
                    m0
                    * (np.cos(pipe_geometry.inclination_angle_radian) ** n1)
                    * (1 + np.sin(pipe_geometry.inclination_angle_radian)) ** n2
                )
            self.a1 = a1
            self.a2 = a2
            self.tang_df_params = None
        elif self.drift_flux_model == "tang_2019":
            if tang_parameter_set == "olgas":
                self.tang_df_params = TangUnifiedDFParams(
                    A=1.000,
                    B=0.773,
                    a1=0.591,
                    a2=0.786,
                    N1=1.968,
                    N2=1.759,
                    N3=0.574,
                    N4=0.477,
                    m1=1.000,
                    m2=2.300,
                    m3=1.000,
                )
            elif tang_parameter_set == "tuffp":
                self.tang_df_params = TangUnifiedDFParams(
                    A=1.088,
                    B=0.833,
                    a1=0.577,
                    a2=0.769,
                    N1=1.981,
                    N2=1.759,
                    N3=0.574,
                    N4=0.477,
                    m1=1.017,
                    m2=2.303,
                    m3=1.000,
                )
            self.profile_A = self.tang_df_params.A
            self.B = self.tang_df_params.B
            self.a1 = self.tang_df_params.a1
            self.a2 = self.tang_df_params.a2
            self.m = np.ones(pipe_geometry.num_interfaces)
            if isinstance(pipe_geometry.inclination_angle_radian, float):
                self.tang_theta = (
                    pipe_geometry.inclination_angle_radian - math.pi / 2.0
                ) * np.ones(pipe_geometry.num_interfaces)
            else:
                self.tang_theta = pipe_geometry.inclination_angle_radian - math.pi / 2.0

        elif self.drift_flux_model in self.bhagwat_ghajar_drift_flux_models:
            self.profile_A = None
            self.B = None
            self.a1 = None
            self.a2 = None
            self.m = np.ones(pipe_geometry.num_interfaces)
            self.tang_df_params = None
            if isinstance(pipe_geometry.inclination_angle_radian, float):
                self.bhagwat_ghajar_theta = (
                    pipe_geometry.inclination_angle_radian - math.pi / 2.0
                ) * np.ones(pipe_geometry.num_interfaces)
            else:
                self.bhagwat_ghajar_theta = (
                    pipe_geometry.inclination_angle_radian - math.pi / 2.0
                )

        self.g_cos_theta = self.g * np.cos(pipe_geometry.inclination_angle_radian)
        if isinstance(self.g_cos_theta, float):
            self.g_cos_theta = self.g_cos_theta * np.ones(pipe_geometry.num_interfaces)

        if prop_eval_method not in (None, "direct", "OBL"):
            raise ValueError(
                "prop_eval_method for pipe velocity calculation must be None, 'OBL' or 'direct'!"
            )
        # what the 'OBL' default and the operator backends need besides the property source checks of bind_engine
        needs = []
        if diff_method == "numerical":
            needs.append("diff_method='OBL', not 'numerical'")
        if overrides := self._overrides(self.per_iteration_methods):
            needs.append(f"the Pipe methods instead of the overrides {overrides}")
        self.prop_eval_method = prop_eval_method or ("direct" if needs else "OBL")
        # The following vars are used for the property interpolator used if prop_eval_method is OBL
        if self.prop_eval_method == "OBL":
            n_output_props = len(pc.output_props)
            n_vars = self.physics.n_vars
            n_segments = pipe_geometry.num_segments
            if n_output_props < self.physics.n_ops:
                self.n_prop_ops = self.physics.n_ops
            else:
                self.n_prop_ops = n_output_props + n_vars
            self.block_idx = index_vector(np.arange(n_segments).astype(np.int32))
            # This variable (derivatives of props) is not used in calculations. Derivatives of operators are used.
            self.dvalues = value_vector(
                np.zeros((n_segments * self.n_prop_ops) * n_vars)
            )

        # Set the properties required for the specified differentiation method
        assert isinstance(diff_method, str), (
            "diff_method for pipe velocity differentiation must be a string!"
        )
        if diff_method in ("numerical", "OBL"):
            self.diff_method = diff_method
            if self.diff_method == "numerical":
                # Epsilon values for numerical differentiation with respect to pressure, temperature, and overall composition
                self.eps_p = eps_p
                self.eps_temp = eps_temp
                self.eps_z = eps_z
            elif self.diff_method == "OBL":
                self.rhoM_face_der = np.array([])
                self.rhoM_adjusted_face_der = np.array([])
                self.rhoM_vM_der = np.array([])
                self.vG_der, self.vL_der = np.array([]), np.array([])
        else:
            raise ValueError(
                "diff_method for pipe velocity differentiation must be either 'OBL' or 'numerical'!"
            )

        if momentum not in MOMENTUM_PRESETS:
            raise ValueError(
                f"momentum must be one of {list(MOMENTUM_PRESETS)}, not {momentum!r}"
            )
        if momentum_flux not in (None, "centred", "upwind") or (
            momentum_flux == "upwind" and not MOMENTUM_PRESETS[momentum] & POL_ACCEL
        ):
            raise ValueError(
                "momentum_flux takes None or 'centred', and 'upwind' with momentum='fully_implicit': the other "
                "presets lag the momentum flux"
            )
        implemented = dict(
            momentum=(momentum, tuple(MOMENTUM_PRESETS)),
            momentum_properties=(momentum_properties, ("lagged",)),
            drift_saturation=(drift_saturation, ("face",)),
        )
        if missing := [
            f"{k}={v!r}" for k, (v, ok) in implemented.items() if v not in ok
        ]:
            raise NotImplementedError(f"{', '.join(missing)} is not implemented")
        self.momentum = momentum
        self.momentum_fallback = momentum_fallback
        self.sigma_default, self.mu_liquid_default = sigma_default, mu_liquid_default
        # the momentum lag policy of the well (ms_well.dfm.policy)
        self.momentum_policy = MOMENTUM_PRESETS[momentum]
        if self.momentum_policy and (
            overrides := self._overrides(self.friction_methods)
        ):
            warnings.warn(
                f"Pipe {pipe_name} runs momentum='semi_explicit': the current friction of "
                f"momentum={momentum!r} needs the Pipe methods instead of the overrides {overrides}",
                stacklevel=2,
            )
            self.momentum_policy = 0
        lagged = []
        if drift_flux_model not in ("shi_t2well", "tang_2019"):
            lagged.append(f"shi_t2well or tang_2019, not {drift_flux_model!r}")
        if not (enable_profile_parameter and enable_drift_velocity):
            lagged.append("enable_profile_parameter and enable_drift_velocity True")
        if overrides := self._overrides(self.closure_methods):
            lagged.append(f"the Pipe methods instead of the overrides {overrides}")
        if self.momentum_policy & POL_CLOSURES and lagged:
            warnings.warn(
                f"Pipe {pipe_name} lags the drift-flux closures of momentum={momentum!r}: "
                f"the current closures need {'; '.join(lagged)}",
                stacklevel=2,
            )
            self.momentum_policy &= ~POL_CLOSURES
        if (
            self.momentum_policy == POL_FRICTION | POL_ACCEL
            and self.n_mobile_phases < len(phase_names)
        ):
            raise ValueError(
                f"Pipe {pipe_name}: momentum={momentum!r} with lagged closures needs a pipe without immobile "
                "phases, since the lagged closures take the saturations of all phases"
            )
        # the effective stencil: the current momentum flux defaults to 'upwind', a lagged one is 'centred'
        upwind = self.momentum_policy & POL_ACCEL and momentum_flux != "centred"
        self.momentum_flux = "upwind" if upwind else "centred"
        self.momentum_policy |= POL_UPWIND if upwind else 0

        if backend not in (None, "legacy", "python", "native"):
            raise ValueError(
                f"backend must be None, 'legacy', 'python' or 'native', not {backend!r}"
            )
        if prop_eval_method == "direct":
            needs.append("prop_eval_method='OBL', not 'direct'")
        if backend in ("python", "native") and needs:
            raise ValueError(f"backend={backend!r} needs {'; '.join(needs)}")
        if self.momentum_policy and backend in ("legacy", "python"):
            raise ValueError(
                f"momentum={momentum!r} needs backend None or 'native', not {backend!r}"
            )
        if self.momentum_policy and needs:
            raise ValueError(
                f"momentum={momentum!r} needs the native backend, which needs {'; '.join(needs)}"
            )
        self.backend = backend or ("legacy" if needs else "native")
        # the defaults that a failed property source check of bind_engine replaces, with their replacements; an
        # implicit preset has none, since only the native backend evaluates it
        defaulted = {}
        if prop_eval_method is None:
            defaulted["prop_eval_method"] = "direct"
        if backend is None:
            defaulted["backend"] = "legacy"
        self._fallback = {} if needs or self.momentum_policy else defaulted
        if needs and defaulted:
            self._warn_fallback(
                {name: getattr(self, name) for name in defaulted}, needs
            )
        # set by DFMWellModel around the evaluation in an assembly, where the engine holds the well operators
        self._in_assembly = False

        self._build_phase_vel_dense_der_indexers()

        # is_first_first_iter is true only for the first iteration of the first time step.
        self.is_first_first_iter = True
        self._accepted_pipe_state = None
        # Raw bytes of the well state that the current iter_phases_props belong to, or None if unknown
        self._props_state = None

        self.lateral_heat_rate_eval = None

        self.enable_profile_parameter = enable_profile_parameter
        self.enable_drift_velocity = enable_drift_velocity
        self.exclude_top_control_block_from_velocity = (
            exclude_top_control_block_from_velocity
        )

        if verbose:
            print(f'** Model of the pipe "{self.geometry.pipe_name}" is created!')

    def _build_phase_vel_dense_der_indexers(self):
        """
        Builds the indexers needed to extract the dense part of the derivative matrix of phase velocities
        """
        n_conns = self.geometry.num_interfaces
        n_vars = self.physics.n_vars
        vel_der_size = 2 * n_vars

        # Rows and local-block columns used to extract the dense part of the derivative matrix of phase velocities (n_conns, 2 * n_vars)
        self.conn_row_idx = np.arange(n_conns)[:, None]  # (n_conns, 1)
        self.conn_local_col_idx = (
            self.conn_row_idx * n_vars + np.arange(vel_der_size)[None, :]
        )

    @staticmethod
    def _copy_pipe_state_value(value):
        """Copy pipe-state entries without sharing mutable NumPy arrays."""
        if isinstance(value, np.ndarray):
            return value.copy()
        if isinstance(value, list):
            return [Pipe._copy_pipe_state_value(item) for item in value]
        return value

    def _current_pipe_state(self):
        """Return a snapshot of the current pipe state."""
        required_attrs = (
            "iter_phases_props",
            "rhoM_face",
            "rhoM_vM",
            "vM",
            "vG",
            "vL",
        )
        missing_attrs = [attr for attr in required_attrs if not hasattr(self, attr)]
        if missing_attrs:
            raise RuntimeError(
                "Cannot accept pipe state before pipe properties have "
                f"been evaluated. Missing attributes: {', '.join(missing_attrs)}"
            )

        return {
            attr: self._copy_pipe_state_value(getattr(self, attr))
            for attr in required_attrs
        }

    def reset_pipe_state(self):
        """Clear accepted pipe state."""
        self._accepted_pipe_state = None
        self.is_first_first_iter = True

    def reset(self):
        """Clear accepted pipe state, as :meth:`reset_pipe_state` does."""
        self.reset_pipe_state()

    def accept_pipe_state(self):
        """Store the current pipe state as the last converged (accepted) pipe state."""
        accepted_state = self._current_pipe_state()

        self._accepted_pipe_state = accepted_state
        self.is_first_first_iter = False

    def _load_accepted_pipe_state(self):
        """Load the accepted pipe state."""
        if self._accepted_pipe_state is None:
            raise RuntimeError(
                "Cannot load pipe state before an accepted pipe state has been stored."
            )

        for attr, value in self._accepted_pipe_state.items():
            setattr(self, attr, self._copy_pipe_state_value(value))
        self._props_state = None
        return True

    @classmethod
    def _overrides(cls, names):
        """The methods of names that cls overrides."""
        return [
            name
            for name in names
            if getattr(cls, name, None) is not getattr(Pipe, name, None)
        ]

    def bind_engine(self, w):
        """
        Bind the pipe to its well after every ``engine.init``. For 'operators' properties and the 'OBL' default,
        check that the properties of prop_eval_method come from the engine's well operators: the well operators are
        WellOperators of the pipe's property container, and property_itor[0] gives the saturations and densities of
        their SAT and GRAV operators bit for bit at the state of the well blocks. If a check fails, the defaults fall
        back with a warning, the backend to 'legacy' and the 'OBL' properties to 'direct'. A native pipe then writes its
        static data into ``w.dfm`` (geometry, mobile phases, exclude_top, policy, fallback and the friction and closure
        constants of ``w.dfm.params``) and keeps views of its lag and out rows.

        :param w: ms_well of the pipe
        :raises ValueError: If a check of an explicit 'python' or 'native' backend fails, if output_props lack a key
            that an explicit prop_eval_method='OBL' needs, or if commit_static rejects the constants of an implicit
            preset, e.g. shi_t2well with Cmax >= 4/3 under implicit_local
        """
        w.dfm.native = self.backend == "native"
        if self.backend == "legacy" and not self._fallback:
            return
        need = self._property_source_need(w)
        if need and self.backend != "legacy" and "backend" not in self._fallback:
            raise ValueError(
                f"backend={self.backend!r} of pipe {self.name} needs {need}"
            )
        if need:
            self._warn_fallback(self._fallback, [need])
            vars(self).update(self._fallback)
            self._fallback, w.dfm.native = {}, False
        elif w.dfm.native:
            self._bind_native(w.dfm)

    def _property_source_need(self, w):
        """What the 'OBL' properties of the pipe need to equal the engine's well operators of well w, or None."""
        from darts.physics.base.operator_evaluator import WellOperators

        physics, n = self.physics, self.geometry.num_segments
        well_ops = physics.well_operators
        if type(well_ops) is not WellOperators:
            return f"WellOperators as well operators, not {type(well_ops).__name__}"
        if well_ops.property is not physics.property_containers[0]:
            return "well operators of physics.property_containers[0]"
        x = np.asarray(physics.engine.X).reshape(-1, physics.n_vars)
        vals = np.asarray(physics.engine.op_vals_arr).reshape(-1, physics.n_ops)
        a = w.well_head_idx
        try:
            props, liquids = self._segment_props(x[a : a + n].ravel())
        except KeyError as key:
            need = f"the key {key} in the output_props of the property container"
            if "prop_eval_method" not in self._fallback:  # explicit 'OBL'
                raise ValueError(f"Pipe {self.name}: 'OBL' needs {need}") from None
            return need
        ops, op_liquids = self._operator_props(vals[a : a + n])
        pairs = zip(
            props[2:6] + list(liquids or ()), ops + (op_liquids or ()), strict=True
        )
        if not all(p.tobytes() == o.tobytes() for p, o in pairs):
            return "property_itor[0] values equal to the SAT and GRAV operators"
        return None

    def _warn_fallback(self, settings, needs):
        """Warn that the pipe runs settings instead of its defaults, which need what needs lists."""
        chosen = ", ".join(f"{k}={v!r}" for k, v in settings.items())
        warnings.warn(
            f"Pipe {self.name} runs {chosen}: the default needs {'; '.join(needs)}",
            stacklevel=3,
        )

    def _bind_native(self, dfm):
        """Write the static data of a native pipe into its ms_well.dfm and keep views of its lag and out rows."""
        if self.n_mobile_phases == 2:
            dfm.set_mobile_phases(self.g_idx, self.l_idx)
        else:
            dfm.set_mobile_phases(self.g_idx, self.la_idx, self.lb_idx)
        pg, geom = self.geometry, dfm.geom
        geom[GEO_DZ] = pg.z_p - pg.z_m
        geom[GEO_GCOS] = self.g_cos_theta
        # the static inclination factor of the closures: Shi's m(theta) or Tang's theta - pi/2
        incl = {"shi_t2well": "m", "tang_2019": "tang_theta"}.get(self.drift_flux_model)
        geom[GEO_INCL] = getattr(self, incl) if incl else np.nan
        # the cross-section A of the momentum flux and the friction of begin_attempt's w0: kappa = perimeter/(2 A),
        # Fanning factors laminar below Re 2400 and turbulent from 4000, joined smoothly; the closures' clips, |v_M|
        # and liquid weight are smoothed over 1e-4
        dfm.set_params(
            area=pg.pipe_internal_A,
            kappa=pg.perimeter / (2 * pg.pipe_internal_A),
            diam=pg.pipe_ID,
            rough_rel=pg.wall_roughness / pg.pipe_ID,
            re_lo=2400.0,
            re_hi=4000.0,
            v_eps=1e-4,
            clip_eps=1e-4,
            s_eps=1e-4,
            friction_model=("colebrook_white", "wang_2014").index(self.friction_model),
            **self._closure_params(),
        )
        dfm.exclude_top = self.exclude_top_control_block_from_velocity
        dfm.policy, dfm.fallback = self.momentum_policy, self.momentum_fallback
        dfm.commit_static()
        self._dfm, self._lag, self._out = dfm, dfm.lag, dfm.out

    def _closure_params(self):
        """drift_model and the constants c of the C++ drift-flux closure of the pipe, as ms_well.dfm.set_params takes
        them, or {} for a closure without one."""
        if self.drift_flux_model == "shi_t2well":
            a = self.adjustment_func_params
            c = [self.profile_A, self.B, self.a1, self.a2, self.Fv, self.Cku, self.Cw]
            return dict(
                drift_model=0, c=c + [a.Xm1, a.Xm2, a.Gm1, a.Gm2, a.alpha, a.lambdaa]
            )
        if self.drift_flux_model == "tang_2019":
            t = self.tang_df_params
            c = [t.A, t.B, t.a1, t.a2, t.N1, t.N2, t.N3, t.N4, t.m1, t.m2, t.m3]
            return dict(drift_model=1, c=c)
        return {}

    def evaluate_well_operators(self, X_dfm_well):
        """
        Evaluate the engine's well operators at a well state with physics.acc_flux_w_itor.

        :param X_dfm_well: State of the pipe segments (ordered block by block)
        :return: Tuple (values, derivatives) of shapes (num_segments, n_ops) and
            (num_segments, n_ops, n_vars)
        """
        physics, n = self.physics, self.geometry.num_segments
        vals = value_vector(np.zeros(n * physics.n_ops))
        ders = value_vector(np.zeros(n * physics.n_ops * physics.n_vars))
        physics.acc_flux_w_itor.evaluate_with_derivatives(
            value_vector(np.ravel(X_dfm_well)),
            index_vector(np.arange(n, dtype=np.int32)),
            vals,
            ders,
        )
        return (
            np.asarray(vals).reshape(n, physics.n_ops),
            np.asarray(ders).reshape(n, physics.n_ops, physics.n_vars),
        )

    def _well_ops(self, X_dfm_well, well_ops):
        """well_ops if given, the engine's well operators of the pipe inside an assembly, else those of
        :meth:`evaluate_well_operators`."""
        if well_ops is not None:
            return well_ops
        if not self._in_assembly:
            return self.evaluate_well_operators(X_dfm_well)
        physics, n = self.physics, self.geometry.num_segments
        a = self.reservoir.get_well(self.name).well_head_idx
        vals = np.asarray(physics.engine.op_vals_arr).reshape(-1, physics.n_ops)
        ders = np.asarray(physics.engine.op_ders_arr)
        ders = ders.reshape(-1, physics.n_ops, physics.n_vars)
        return vals[a : a + n], ders[a : a + n]

    def _operator_props(self, vals):
        """
        Saturations and mass densities of the mobile phases in the segments from well operator values, with the
        liquids combined as in :meth:`_segment_props`.

        :param vals: Well operator values, shape (num_segments, n_ops)
        :return: Tuple ((sG, sL, rhoG, rhoL), liquids), liquids as in :meth:`_segment_props`
        """
        ops = self.physics.reservoir_operators[0]
        sat, rho = vals[:, ops.SAT_OP :], vals[:, ops.GRAV_OP :]
        g = self.g_idx
        if self.n_mobile_phases == 2:
            l_idx = self.l_idx
            return (sat[:, g], sat[:, l_idx], rho[:, g], rho[:, l_idx]), None
        la, lb = self.la_idx, self.lb_idx
        liquids = (sat[:, la], sat[:, lb], rho[:, la], rho[:, lb])
        sL_a, sL_b, rhoL_a, rhoL_b = liquids
        sL = sL_a + sL_b
        mask = sL > 0
        rhoL = np.zeros(len(sL))
        rhoL[mask] = (rhoL_a[mask] * sL_a[mask] + rhoL_b[mask] * sL_b[mask]) / sL[mask]
        return (sat[:, g], sL, rho[:, g], rhoL), liquids

    def stage_accept(self, X_dfm_well):
        """
        Return the segment properties of a converged well state for :meth:`accept`, leaving the accepted and lagged
        state unchanged: those of the last evaluation if it was at this state, otherwise those of :meth:`_segment_props`.

        :param X_dfm_well: Converged state of the pipe segments (ordered block by block)
        :raises RecoverableEvaluationError: If a property evaluator or interpolator cannot evaluate the state
        """
        if np.ravel(X_dfm_well).tobytes() == self._props_state:
            return self.iter_phases_props
        return self._segment_props(X_dfm_well)[0]

    def accept(self, staged):
        """
        Store the converged state of a timestep, from which :meth:`begin_attempt` starts the next attempt: the
        segment properties staged by :meth:`stage_accept` and the velocities of the last evaluation, which a native
        pipe takes from the out rows of its ``ms_well.dfm``.

        :param staged: Segment properties returned by :meth:`stage_accept`
        """
        if self.backend == "native":
            rows = map(np.array, self._out[: OUT_RHOL + 1])
            self.vG, self.vL, self.vM, self.rhoM_vM, self.rhoM_face, *face = rows
            self.iter_phases_props_face = face
        self.iter_phases_props = staged
        self.accept_pipe_state()
        self._props_state = None

    def replay_step(self, Xn_dfm_well, X_dfm_well, dt, simulation_time, level=None):
        """
        Evaluate the velocities of a converged timestep again and accept it. Replaying the timesteps of a run in
        order from a reset pipe reproduces its velocities to round-off when they depend only on the arguments; code
        that reads the engine arrays sees their values at the end of the run.

        :param Xn_dfm_well: State of the pipe segments at the start of the timestep (ordered block by block)
        :param X_dfm_well: Converged state of the pipe segments (ordered block by block)
        :param dt: Time step size [day]
        :param simulation_time: Simulation time at the start of the time step [day]
        :param level: Native pipe: the ``ms_well.dfm.level`` the run used in this timestep; None for its policy
        :return: Tuple (vG, vL) of the gas and liquid velocities at the interfaces [m/day]
        """
        args = (Xn_dfm_well, X_dfm_well, dt, simulation_time, 0)
        if self.backend == "native":
            self.begin_attempt(Xn_dfm_well, dt, simulation_time)
            if level is None and self._dfm.policy:
                warnings.warn(
                    f"Pipe {self.name} replays a timestep without a recorded level at its policy "
                    f"{self._dfm.policy}, which a fallback of the run may have replaced",
                    stacklevel=2,
                )
            level = self._dfm.policy if level is None else level
            ops = self.evaluate_well_operators(X_dfm_well)
            vels = self._dfm.evaluate(X_dfm_well, *ops, dt, level)[0]
        # the replay needs no derivatives, but a subclass may rescale the velocities in eval_phase_vels_and_ders
        elif type(self).eval_phase_vels_and_ders is Pipe.eval_phase_vels_and_ders:
            self.eval_phase_vels(*args, flag=1)
            vels = self._engine_layout(self.vG, self.vL)[0]
        else:
            vels = self.eval_phase_vels_and_ders(*args)[0]
        self.accept(self.stage_accept(X_dfm_well))
        return self.interface_vels(vels)

    def interface_vels(self, phases_vels):
        """
        Return the gas and liquid velocities at the interfaces [m/day] of a velocity array in the layout of
        ``ms_well.phases_vels``; with three mobile phases, those of L_a.
        """
        vels = np.reshape(phases_vels, (self.physics.nph, -1))
        l_idx = self.l_idx if self.n_mobile_phases == 2 else self.la_idx
        return vels[self.g_idx], vels[l_idx]

    def eval_phase_vels(
        self, Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter, flag
    ):
        """
        Evaluate pipe phase velocities using the drift-flux model (DFM)

        At iter_counter 0 with flag 1, :meth:`begin_attempt` first evaluates the lagged terms of the timestep
        attempt; :meth:`evaluate` then evaluates the velocities at X_dfm_well. A subclass that overrides this method
        sets vG, vL and, with diff_method 'OBL', vG_der and vL_der before it returns, since
        :meth:`eval_phase_vels_and_ders` builds its output from them.

        :param Xn_dfm_well: Vector containing the state of pipe segments (ordered block by block) of the previous time step
        :type Xn_dfm_well: np.ndarray
        :param X_dfm_well: Vector containing the state of pipe segments (ordered block by block) of the current time step
        :type X_dfm_well: np.ndarray
        :param dt: Time step size [day]
        :type dt: float
        :param simulation_time: Simulation time [day]
        :type simulation_time: float
        :param iter_counter: Iteration counter of the current time step
        :type iter_counter: int
        :param flag: Flag indicating if we want to update the solution of the previous time step based on the new solution or not
            If 0  -> Used when we don't want to update the solution of the previous time step, e.g., during numerical differentiation
            If 1  -> Used when we want to update the solution of the previous time step
        :type flag: int
        :return: Gas, then liquid velocities at the interfaces [m/day]
        :rtype: np.ndarray
        """
        if iter_counter == 0 and flag == 1:
            self.begin_attempt(Xn_dfm_well, dt, simulation_time)
        self.evaluate(X_dfm_well)
        return np.concatenate((self.vG * 24 * 60 * 60, self.vL * 24 * 60 * 60))

    def begin_attempt(self, Xn_dfm_well, dt, simulation_time):
        """
        Evaluate the lagged terms of a timestep attempt: C00, vD0, w0 and S_m and the properties and velocities of
        the previous time step they come from, which are the accepted state or, before the first accepted timestep,
        the state Xn_dfm_well at rest. The source rates are updated to simulation_time. Calling it again with the same
        arguments gives the same terms. A native pipe writes C00, vD0, w0, S_m, the mass flux G^n and the mixture
        viscosity muM0 of the faces into the lag rows of its ``ms_well.dfm`` and the momentum fluxes of the sources
        per phase into its bmom, with the current closures also the liquid viscosity and interfacial tension of
        :meth:`_closure_lags`, and commits them for the engine's evaluations in this attempt.

        :param Xn_dfm_well: Vector containing the state of pipe segments (ordered block by block) of the previous time step
        :type Xn_dfm_well: np.ndarray
        :param dt: Time step size [day]
        :type dt: float
        :param simulation_time: Simulation time at the start of the time step [day]
        :type simulation_time: float
        """
        dt = dt * 24 * 60 * 60  # convert day to second

        geom = self.geometry
        num_segments = geom.num_segments
        num_interfaces = geom.num_interfaces
        pc = self.physics.property_containers[0]

        """ Calculate phase props of previous time step at centroids """
        if self.is_first_first_iter:
            self.iter_phases_props0 = self._segment_props(Xn_dfm_well)[0]
        else:
            self._load_accepted_pipe_state()
            self.iter_phases_props0 = self.iter_phases_props
        xG_mass0, xL_mass0, sG0, sL0, rhoG0, rhoL0, muG0, muL0 = self.iter_phases_props0

        """ Calculate phase props of previous time step at interfaces """
        sG0_face = (sG0[:-1] + sG0[1:]) / 2
        sL0_face = (sL0[:-1] + sL0[1:]) / 2

        rhoG0_face, muG0_face, xG_mass0_face = _average_phase_properties(
            sG0, rhoG0, muG0, xG_mass0, False
        )
        rhoL0_face, muL0_face, xL_mass0_face = _average_phase_properties(
            sL0, rhoL0, muL0, xL_mass0, True
        )

        if self.exclude_top_control_block_from_velocity:
            sG0_face[0] = sG0[1]
            sL0_face[0] = sL0[1]
            rhoG0_face[0] = rhoG0[1]
            rhoL0_face[0] = rhoL0[1]
            muG0_face[0] = muG0[1]
            muL0_face[0] = muL0[1]
            xG_mass0_face[0] = xG_mass0[1]
            xL_mass0_face[0] = xL_mass0[1]

        self.iter_phases_props0_face = [
            xG_mass0_face,
            xL_mass0_face,
            sG0_face,
            sL0_face,
            rhoG0_face,
            rhoL0_face,
            muG0_face,
            muL0_face,
        ]

        if self.is_first_first_iter:
            # Initial velocities in the wellbore are zero
            self.velocities0 = np.zeros((4, 1), dtype=int)
        else:
            self.velocities0 = np.array([self.rhoM_vM, self.vM, self.vG, self.vL])
        [_, vM0, vG0, vL0] = self.velocities0

        # Mixture density of the previous time step and profile parameter
        if self.is_first_first_iter:
            self.rhoM0_face = (sG0_face * rhoG0_face + sL0_face * rhoL0_face) / (
                sG0_face + sL0_face
            )
            # At the beginning, there is no flow, so C00 is considered 1 everywhere.
            self.C00 = np.ones(num_interfaces)
        else:
            self.rhoM0_face = self.rhoM_face
            if self.enable_profile_parameter:
                self.update_profile_parameter()
            else:
                self.C00 = np.ones(num_interfaces)

        # To increase the numerical stability, you may need to use an upwind scheme for the momentum flux like
        # in the paper "A transient geothermal wellbore simulator (2023)"
        delta_interface0 = geom.pipe_internal_A * (
            rhoG0_face * sG0_face * vG0**2 + rhoL0_face * sL0_face * vL0**2
        )

        """ Add momentum boundary conditions """
        momentum_at_first_last_exterfaces = [0, 0]
        # the same per mobile phase G, L (L_a), L_b, for the current momentum flux of each phase
        boundary_momentum = np.zeros((2, 3))
        bmom_phases = ("G", "L" if self.n_mobile_phases == 2 else "L_a", "L_b")
        for sink_source in self.source_sinks.values():
            segment_idx_source = sink_source.segment_idx
            # Update current rate
            sink_source.update_current_molar_rate(simulation_time)
            rate_source = sink_source.current_rate  # Output rate is in kmol/day

            if sink_source.inflow_or_outflow == "inflow":
                # comp_source in kmol/kmol
                comp_source = sink_source.inj_fluid_props["composition"]
                Mw = pc.Mw
                # mass_rate in kg/s
                mass_rate = sum(rate_source * np.array(comp_source) * np.array(Mw)) / (
                    24 * 60 * 60
                )
            elif sink_source.inflow_or_outflow == "outflow":
                # TODO: For outflow, we have rate_source, which is in kmol/day, but we don't have comp_source, which
                # is in kmol/kmol, from the user. Instead, we have xG_mass0 and xL_mass0, which are mass fractions.
                # Need to see how we can get the overall composition of the source block in kmol/kmol.
                mass_rate = 0

            pipe_internal_A = geom.pipe_internal_A

            # If UpstreamRampUpRate is used, which calculates boundary momentum using the properties of the boundary itself:
            if hasattr(sink_source, "get_boundary_momentum_flux"):
                delta_at_bc_interface0 = sink_source.get_boundary_momentum_flux(
                    pc, pipe_internal_A, rate_source
                )
                fluxes = getattr(sink_source, "phase_momentum_fluxes", {})
                phase_flux = [fluxes.get(name, 0.0) for name in bmom_phases]
                # 'upwind' takes the flux of each phase from the split, 'centred' only their sum: the flux of a
                # source without a split that adds up to it counts as gas
                if not math.isclose(
                    sum(phase_flux), delta_at_bc_interface0, rel_tol=1e-12
                ):
                    if self.momentum_flux == "upwind":
                        raise ValueError(
                            f"Pipe {self.name}: momentum_flux='upwind' needs sources whose phase_momentum_fluxes "
                            "add up to their get_boundary_momentum_flux"
                        )
                    phase_flux = [delta_at_bc_interface0, 0.0, 0.0]
            # If RampUpRate is used:
            else:
                # The props of the fluid of the segment on which the constant mass rate source is defined are used.
                sG0_source = sG0[segment_idx_source]
                sL0_source = sL0[segment_idx_source]
                rhoG0_source = rhoG0[segment_idx_source]
                rhoL0_source = rhoL0[segment_idx_source]

                has_mobile_liquid0 = rhoL0_source > 0 and sL0_source > 1e-12

                # This section is written under the assumption that there is no solid phase in the source.
                if sG0_source == 0 and has_mobile_liquid0:
                    vG0_source = 0
                    liquid_mass_fraction0 = 1
                    liquid_mass_rate0 = mass_rate * liquid_mass_fraction0
                    vL0_source = (
                        liquid_mass_rate0 / rhoL0_source / (pipe_internal_A * 1)
                    )
                elif sG0_source == 1 or not has_mobile_liquid0:
                    vL0_source = 0
                    gas_mass_fraction0 = 1
                    gas_mass_rate0 = mass_rate * gas_mass_fraction0
                    vG0_source = gas_mass_rate0 / rhoG0_source / (pipe_internal_A * 1)
                elif sG0_source > 0 and has_mobile_liquid0:
                    gas_mass_fraction0 = (
                        sG0_source
                        * rhoG0_source
                        / (sG0_source * rhoG0_source + sL0_source * rhoL0_source)
                    )
                    gas_mass_rate0 = mass_rate * gas_mass_fraction0
                    vG0_source = (
                        gas_mass_rate0 / rhoG0_source / (pipe_internal_A * sG0_source)
                    )

                    liquid_mass_fraction0 = 1 - gas_mass_fraction0
                    liquid_mass_rate0 = mass_rate * liquid_mass_fraction0
                    vL0_source = (
                        liquid_mass_rate0
                        / rhoL0_source
                        / (pipe_internal_A * sL0_source)
                    )
                else:
                    raise Exception("sG0_source is out of correct range (from 0 to 1)!")

                delta_at_bc_interface0 = pipe_internal_A * (
                    rhoG0_source * sG0_source * vG0_source**2
                    + rhoL0_source * sL0_source * vL0_source**2
                )
                phase_flux = [
                    pipe_internal_A * (rhoG0_source * sG0_source * vG0_source**2),
                    pipe_internal_A * (rhoL0_source * sL0_source * vL0_source**2),
                    0.0,
                ]

            if segment_idx_source == 0:
                momentum_at_first_last_exterfaces[0] = delta_at_bc_interface0
                boundary_momentum[0] = phase_flux
            elif segment_idx_source == num_segments - 1:
                momentum_at_first_last_exterfaces[1] = delta_at_bc_interface0
                boundary_momentum[1] = phase_flux
            else:
                raise Exception(
                    f"segment_idx_source must be either 0 or {num_segments - 1}! Got {segment_idx_source}!"
                )

        delta_interface0 = np.insert(
            delta_interface0, 0, momentum_at_first_last_exterfaces[0]
        )
        delta_interface0 = np.insert(
            delta_interface0, num_segments, momentum_at_first_last_exterfaces[1]
        )

        delta_segment0 = (
            geom.pipe_internal_A * delta_interface0[0:-1] / geom.D[0:-1]
            + geom.pipe_internal_A * delta_interface0[1:] / geom.D[1:]
        ) / (geom.pipe_internal_A / geom.D[0:-1] + geom.pipe_internal_A / geom.D[1:])
        self.delta_m0 = delta_segment0[0:-1]
        self.delta_p0 = delta_segment0[1:]

        ff0 = self.calc_Fanning_friction_factor()
        self.w0 = 1 / (
            1 / dt + geom.perimeter * ff0 * abs(vM0) / (2 * geom.pipe_internal_A)
        )

        if self.is_first_first_iter:
            self.vD0 = np.zeros(num_interfaces)
        elif self.enable_drift_velocity:
            self.update_drift_velocity()
        else:
            self.vD0 = np.zeros(num_interfaces)

        # Lagged momentum term: boundary and kinetic momentum fluxes and the accumulation of the previous time step
        self.S_m = (self.delta_p0 - self.delta_m0) / (
            geom.pipe_internal_A * (geom.z_p - geom.z_m)
        ) - self.rhoM0_face * vM0 / dt
        if self.backend == "native":
            self._lag[LAG_C00 : LAG_SM + 1] = self.C00, self.vD0, self.w0, self.S_m
            self._lag[LAG_GN] = self.rhoM0_face * vM0
            self._dfm.bmom[:] = boundary_momentum
            # muM0 of calc_Fanning_friction_factor, which an override of it need not set
            _, _, sG, sL, _, _, muG, muL = self.iter_phases_props0_face
            self._lag[LAG_MUM0] = (sG * muG + sL * muL) / (sG + sL)
            if self.momentum_policy & POL_CLOSURES:
                self._lag[LAG_MUL0], self._lag[LAG_SIG0] = self._closure_lags()
            self._dfm.commit_lag()

    def _closure_lags(self):
        """
        The lagged liquid viscosity and interfacial tension of every face for the current closures, from the faces of
        the previous timestep, as two arrays (muL, sigma). A face of the lagged closures (:meth:`_closure_faces`) takes
        its own. Another face with liquid, without gas or with rhoL <= rhoG, takes its own viscosity and the mean sigma
        of the faces of the closures, else the liquid-vapour limit IFT_ev(0, rhoL, xL, xL). A face without liquid takes
        the means of the faces with liquid, else sigma_default and mu_liquid_default, else NaN, which only a face that
        gains liquid within the timestep reads, whose well then runs the closed form.
        """
        xG, xL, sG, sL, rG, rL, _, muL = self.iter_phases_props0_face

        def ift(*args):  # looked up at a call: a well without liquid needs no IFT_ev
            return self.physics.property_containers[0].IFT_ev.evaluate(*args)

        two, liquid = self._closure_faces(), sL > 0
        sigma = np.full(len(sG), np.nan)
        sigma[two] = [ift(rG[i], rL[i], xG[i], xL[i]) for i in np.flatnonzero(two)]
        gas_free = np.flatnonzero(liquid & ~two)
        if two.any():
            sigma[gas_free] = sigma[two].mean()
        else:
            sigma[gas_free] = [ift(0.0, rL[i], xL[i], xL[i]) for i in gas_free]
        mu = np.where(liquid, muL, np.nan)
        dry = ~liquid
        if liquid.any():
            mu[dry], sigma[dry] = mu[liquid].mean(), sigma[liquid].mean()
        else:
            defaults = (self.mu_liquid_default, self.sigma_default)
            mu[dry], sigma[dry] = (np.nan if v is None else v for v in defaults)
        return mu, sigma

    def evaluate(self, X_dfm_well, well_ops=None):
        """
        Evaluate the phase velocities at a well state with the lagged terms of the current attempt from
        :meth:`begin_attempt`, and their derivatives if diff_method is 'OBL'. The 'legacy' backend reads the segment
        properties through :meth:`_segment_props` and the operator derivatives through
        :meth:`_get_local_op_derivatives`; the 'python' backend reads the saturations, densities and derivatives
        from the well operators. Their interface blocks come from :meth:`_interface_derivative_blocks`, so a
        subclass can change them there; the arithmetic is :func:`~darts.pipes._velocity._dfm_iteration`.

        :param X_dfm_well: Vector containing the state of pipe segments (ordered block by block)
        :type X_dfm_well: np.ndarray
        :param well_ops: 'python' backend: tuple (values, derivatives) of the well operators at X_dfm_well, shapes
            (num_segments, n_ops) and (num_segments, n_ops, n_vars); None for the engine's inside an assembly and
            those of :meth:`evaluate_well_operators` outside one
        :return: Tuple (phases_vels, phases_vels_ders) in the layout of ``ms_well.phases_vels`` and
            ``ms_well.phases_vels_ders`` [m/day]; phases_vels_ders is None unless diff_method is 'OBL'
        """
        if self.backend == "legacy":
            props, liquids = self._segment_props(X_dfm_well)
            self.iter_phases_props = props
            self._props_state = np.ravel(X_dfm_well).tobytes()
            _, _, sG, sL, rhoG, rhoL, _, _ = props
            op_der = self._get_local_op_derivatives
        else:
            vals, ders = self._well_ops(X_dfm_well, well_ops)
            (sG, sL, rhoG, rhoL), liquids = self._operator_props(vals)

            def op_der(op_idx):
                return ders[:, op_idx]

        blocks = None
        if self.diff_method == "OBL":
            ops = self.physics.reservoir_operators[0]
            SAT_OP, GRAV_OP = ops.SAT_OP, ops.GRAV_OP
            sG_der = op_der(op_idx=SAT_OP + self.g_idx)
            rhoG_der = op_der(op_idx=GRAV_OP + self.g_idx)
            if self.n_mobile_phases == 2:
                sL_der = op_der(op_idx=SAT_OP + self.l_idx)
                rhoL_der = op_der(op_idx=GRAV_OP + self.l_idx)
            elif self.n_mobile_phases == 3:
                sL_a, sL_b, rhoL_a, rhoL_b = liquids
                rhoL_a_der = op_der(op_idx=GRAV_OP + self.la_idx)
                rhoL_b_der = op_der(op_idx=GRAV_OP + self.lb_idx)
                sL_a_der = op_der(op_idx=SAT_OP + self.la_idx)
                sL_b_der = op_der(op_idx=SAT_OP + self.lb_idx)
                sL_der = sL_a_der + sL_b_der

                mask = sL > 0
                rhoL_der = np.zeros_like(rhoL_a_der)
                num = (sL_a[:, None] + sL_b[:, None]) * (
                    sL_a[:, None] * rhoL_a_der
                    + rhoL_a[:, None] * sL_a_der
                    + sL_b[:, None] * rhoL_b_der
                    + rhoL_b[:, None] * sL_b_der
                ) - (
                    rhoL_a[:, None] * sL_a[:, None] + rhoL_b[:, None] * sL_b[:, None]
                ) * (sL_a_der + sL_b_der)
                rhoL_der[mask, :] = num[mask, :] / (sL[mask, None] ** 2)
            p_der = op_der(op_idx=ops.PRES_OP) * 1e5
            blocks = [
                self._interface_derivative_blocks(der)
                for der in (sG_der, sL_der, rhoG_der, rhoL_der, p_der)
            ]

        geom = self.geometry
        n_vars = self.physics.n_vars
        p = np.reshape(X_dfm_well, (-1, n_vars))[:, self.p_idx] * 1e5  # bar to Pa
        attrs = _dfm_iteration(
            (sG, sL, rhoG, rhoL),
            p,
            blocks,
            (self.C00, self.vD0, self.w0, self.S_m),
            geom.z_p - geom.z_m,
            self.g_cos_theta,
            self.exclude_top_control_block_from_velocity,
        )
        vars(self).update(attrs)
        if blocks is None:
            return self._engine_layout(self.vG, self.vL)
        return self._engine_layout(self.vG, self.vL, self.vG_der, self.vL_der)

    def _segment_props(self, X_dfm_well):
        """
        Evaluate the phase properties of the pipe segments at a well state with prop_eval_method; 'OBL' also writes
        their derivatives into self.dvalues.

        :param X_dfm_well: Vector containing the state of pipe segments (ordered block by block)
        :type X_dfm_well: np.ndarray
        :return: Tuple (props, liquids): props is the list [xG_mass, xL_mass, sG, sL, rhoG, rhoL, muG, muL] of segment
            arrays, viscosities in Pa.s and the mobile liquid phases combined into L; liquids is the tuple
            (sL_a, sL_b, rhoL_a, rhoL_b) with three mobile phases, otherwise None
        """
        num_segments = self.geometry.num_segments
        pc = self.physics.property_containers[0]
        g_idx = self.g_idx
        if self.n_mobile_phases == 2:
            l_idx = self.l_idx
        elif self.n_mobile_phases == 3:
            la_idx = self.la_idx
            lb_idx = self.lb_idx
        liquids = None

        if self.prop_eval_method == "OBL":
            state = value_vector(np.ravel(X_dfm_well))
            values = value_vector(np.zeros(num_segments * self.n_prop_ops))
            prop_itor = self.physics.property_itor[0]
            rc = prop_itor.evaluate_with_derivatives(
                state, self.block_idx, values, self.dvalues
            )
            if rc < 0:
                raise RecoverableEvaluationError(
                    f"Pipe {self.name}: property interpolation failed (status {rc})"
                )

            # Define a property array dictionary
            prop_arr = {prop: np.zeros(num_segments) for prop in pc.output_props}

            # Fill the prop dict
            values_reshaped = np.asarray(values).reshape(-1, self.n_prop_ops)
            for prop_idx, prop_name in enumerate(pc.output_props):
                prop_arr[prop_name] = values_reshaped[:, prop_idx]

            sG = prop_arr['sG']
            rhoG = prop_arr['rhoG']
            muG = prop_arr['muG'] * 1e-3  # convert cP to Pa.s
            xG_mass = np.zeros((num_segments, pc.nc_fl))
            for c_idx, c_name in enumerate(pc.components_name[: pc.nc_fl]):
                xG_mass[:, c_idx] = prop_arr[f'x{c_name}_in_G_mass']

            if self.n_mobile_phases == 2:
                sL = prop_arr['sL']
                rhoL = prop_arr['rhoL']
                muL = prop_arr['muL'] * 1e-3  # convert cP to Pa.s
                xL_mass = np.zeros((num_segments, pc.nc_fl))
                for c_idx, c_name in enumerate(pc.components_name[: pc.nc_fl]):
                    xL_mass[:, c_idx] = prop_arr[f'x{c_name}_in_L_mass']

            if self.n_mobile_phases == 3:
                sL_a = prop_arr['sL_a']
                sL_b = prop_arr['sL_b']
                sL = sL_a + sL_b
                rhoL_a = prop_arr['rhoL_a']
                rhoL_b = prop_arr['rhoL_b']
                muL_a = prop_arr['muL_a'] * 1e-3  # convert cP to Pa.s
                muL_b = prop_arr['muL_b'] * 1e-3  # convert cP to Pa.s
                xL_a_mass = np.zeros((num_segments, pc.nc_fl))
                for c_idx, c_name in enumerate(pc.components_name[: pc.nc_fl]):
                    xL_a_mass[:, c_idx] = prop_arr[f'x{c_name}_in_L_a_mass']
                xL_b_mass = np.zeros((num_segments, pc.nc_fl))
                for c_idx, c_name in enumerate(pc.components_name[: pc.nc_fl]):
                    xL_b_mass[:, c_idx] = prop_arr[f'x{c_name}_in_L_b_mass']

                # Calculate averaged liquid props
                mask = sL > 0
                rhoL = np.zeros(num_segments)
                muL = np.zeros(num_segments)
                xL_mass = np.zeros((num_segments, pc.nc_fl))
                rhoL[mask] = (
                    rhoL_a[mask] * sL_a[mask] + rhoL_b[mask] * sL_b[mask]
                ) / sL[mask]
                muL[mask] = (muL_a[mask] * sL_a[mask] + muL_b[mask] * sL_b[mask]) / sL[
                    mask
                ]
                xL_mass[mask, :] = (
                    xL_a_mass[mask, :] * rhoL_a[mask, None] * sL_a[mask, None]
                    + xL_b_mass[mask, :] * rhoL_b[mask, None] * sL_b[mask, None]
                ) / (
                    rhoL_a[mask, None] * sL_a[mask, None]
                    + rhoL_b[mask, None] * sL_b[mask, None]
                )
                liquids = (sL_a, sL_b, rhoL_a, rhoL_b)

        elif self.prop_eval_method == "direct":
            X_dfm_well_2d = np.reshape(X_dfm_well, (num_segments, self.physics.n_vars))
            sG = np.zeros(num_segments)
            sL = np.zeros(num_segments)
            rhoG = np.zeros(num_segments)
            rhoL = np.zeros(num_segments)
            muG = np.zeros(num_segments)
            muL = np.zeros(num_segments)
            xG_mass = np.zeros((num_segments, pc.nc_fl))
            xL_mass = np.zeros((num_segments, pc.nc_fl))

            if self.n_mobile_phases == 3:
                sL_a = np.zeros(num_segments)
                sL_b = np.zeros(num_segments)
                rhoL_a = np.zeros(num_segments)
                rhoL_b = np.zeros(num_segments)
                muL_a = np.zeros(num_segments)
                muL_b = np.zeros(num_segments)
                xL_a_mass = np.zeros((num_segments, pc.nc_fl))
                xL_b_mass = np.zeros((num_segments, pc.nc_fl))
                liquids = (sL_a, sL_b, rhoL_a, rhoL_b)

            for i in range(num_segments):
                state = X_dfm_well_2d[i, :]
                pc.evaluate(state)

                sG[i] = pc.sat[g_idx]
                rhoG[i] = pc.dens[g_idx]
                muG[i] = pc.mu[g_idx] * 1e-3  # convert cP to Pa.s
                if self.n_mobile_phases == 2:
                    sL[i] = pc.sat[l_idx]
                    rhoL[i] = pc.dens[l_idx]
                    muL[i] = pc.mu[l_idx] * 1e-3  # convert cP to Pa.s
                    x_mass = pc.x_mass
                    xG_mass[i, :], xL_mass[i, :] = x_mass[g_idx, :], x_mass[l_idx, :]

                if self.n_mobile_phases == 3:
                    sL_a[i], sL_b[i] = pc.sat[la_idx], pc.sat[lb_idx]
                    sL[i] = sL_a[i] + sL_b[i]
                    rhoL_a[i], rhoL_b[i] = pc.dens[la_idx], pc.dens[lb_idx]
                    muL_a[i], muL_b[i] = pc.mu[la_idx] * 1e-3, pc.mu[lb_idx] * 1e-3
                    x_mass = pc.x_mass
                    xG_mass[i, :], xL_a_mass[i, :], xL_b_mass[i, :] = (
                        x_mass[g_idx, :],
                        x_mass[la_idx, :],
                        x_mass[lb_idx, :],
                    )

                    # Calculate averaged liquid props
                    rhoL[i] = (
                        (rhoL_a[i] * sL_a[i] + rhoL_b[i] * sL_b[i])
                        / (sL_a[i] + sL_b[i])
                        if (sL_a[i] + sL_b[i]) > 0
                        else 0
                    )
                    muL[i] = (
                        (muL_a[i] * sL_a[i] + muL_b[i] * sL_b[i]) / (sL_a[i] + sL_b[i])
                        if (sL_a[i] + sL_b[i]) > 0
                        else 0
                    )
                    xL_mass[i, :] = (
                        (
                            xL_a_mass[i, :] * rhoL_a[i] * sL_a[i]
                            + xL_b_mass[i, :] * rhoL_b[i] * sL_b[i]
                        )
                        / (rhoL_a[i] * sL_a[i] + rhoL_b[i] * sL_b[i])
                        if (sL_a[i] + sL_b[i]) > 0
                        else 0
                    )

        return [xG_mass, xL_mass, sG, sL, rhoG, rhoL, muG, muL], liquids

    def calc_Fanning_friction_factor(self):
        geom = self.geometry

        """ Start calculating the Reynolds number """
        _, _, sG0, sL0, _, _, _, _ = self.iter_phases_props0

        _, _, sG0_face, sL0_face, _, _, muG0_face, muL0_face = (
            self.iter_phases_props0_face
        )
        [_, vM0, _, _] = self.velocities0

        # Saturation-weighted average is used to calculate the mixture viscosity of two phases. The method is used in
        # Beggs and Brill's book: Eq. 1.38
        # My production engineering notebook: Pressure drop calc in wellbore for 2-phase flow with Beggs and Brill's method
        self.muM0 = (sG0_face * muG0_face + sL0_face * muL0_face) / (
            sG0_face + sL0_face
        )

        # Viscosity averaging method in https://doi.org/10.1016/j.ijmultiphaseflow.2021.103590
        # _, _, _, _, rhoG0_face, rhoL0_face, _, _ = self.iter_phases_props0_face
        # xg = sG0_face * rhoG0_face / (sG0_face * rhoG0_face + sL0_face * rhoL0_face)
        # denominator_1 = xg / muG0_face
        # denominator_1 = np.nan_to_num(denominator_1, nan=0.0)
        # denominator_2 = (1 - xg) / muL0_face
        # denominator_2 = np.nan_to_num(denominator_2, nan=0.0)
        # self.muM0 = 1 / (denominator_1 + denominator_2)

        Re0 = self.calc_Reynolds_number(vM0, self.rhoM0_face, self.muM0, geom.pipe_ID)
        """ End calculating the Reynolds number """

        self.ff0 = np.zeros(geom.num_interfaces)
        if self.friction_model == "wang_2014":
            relative_roughness = geom.wall_roughness / geom.pipe_ID
            for i, Re in enumerate(Re0):
                self.ff0[i] = (
                    self.wang_darcy_friction_factor(Re, relative_roughness) / 4.0
                )
            return self.ff0

        # Laminar connections (Re==0 stays 0)
        lam = (Re0 > 0.0) & (Re0 < 2400.0)
        self.ff0[lam] = 16.0 / Re0[lam]

        # Turbulent connections
        turb_idx = np.nonzero(Re0 > 2400.0)[0]

        initial_guess = 0.005
        relative_roughness = geom.wall_roughness / geom.pipe_ID
        # A positive inverse-square-root Colebrook solution requires roughness/D < 3.7065.
        # The compiled solution is that of Pipe.colebrook, so an override takes the scalar loop.
        if 0 <= relative_roughness < 3.7065 and self.colebrook is Pipe.colebrook:
            factors = _colebrook_fanning(Re0[turb_idx], relative_roughness)
            # This cutoff preserves fsolve's low-friction convergence behavior;
            # it is not a boundary between laminar and turbulent flow.
            use_compiled = factors >= 0.0025
            self.ff0[turb_idx[use_compiled]] = factors[use_compiled]
            # Only interfaces not assigned a compiled factor reach the scalar loop.
            turb_idx = turb_idx[~use_compiled]
        for i in turb_idx:
            # Colebrook-White correlation (implicit method)
            self.ff0[i] = fsolve(
                self.colebrook, initial_guess, args=(Re0[i], relative_roughness)
            )[0]
            # self.ff0[i] = fsolve(self.colebrook, initial_guess, args=(Re0[i], relative_roughness), xtol=1e-10)[0]

            # # T2Well
            # self.ff0[i] = ((1 / (-4 * math.log10(2 * relative_roughness / 3.7 - 5.02 / Re0[i]
            #                 * math.log10(2 * relative_roughness / 3.7 + 13 / Re0[i])))) ** 2)

            # # Chen's correlation (The explicit form of Colebrook-White's correlation)
            # self.ff0[i] = (1 / (-4 * math.log10(relative_roughness / 3.7065 - 5.0452 / Re0[i]
            #                 * math.log10(relative_roughness ** 1.1098 / 2.8257 + (7.149 / Re0[i]) ** 0.8981)))) ** 2

        return self.ff0

    @staticmethod
    def calc_Reynolds_number(v, rho, mu, pipe_ID):
        """
        Calculate the Reynolds number

        :param v: Fluid velocity
        :param rho: Fluid density
        :param mu: Fluid viscosity
        :param pipe_ID: Pipe inside diameter
        """

        Re0 = rho * abs(v) * pipe_ID / mu

        return Re0

    @staticmethod
    def colebrook(f, Re, relative_roughness):
        """
        Calculate the friction factor using the Colebrook-White correlation (implicit method)

        :param f: Guessed Fanning friction factor
        :param Re: Reynolds number
        :param relative_roughness: Pipe relative roughness
        """
        f = f[0]  # Make sure f passed to math.sqrt is a float
        # Ensure the friction factor doesn't go negative or zero
        # Return a large value to prevent sqrt of negative number
        if f <= 0:
            return 1e6

        sqrt_f = math.sqrt(f)
        return 1.0 / sqrt_f + 4.0 * math.log10(
            relative_roughness / 3.7065 + 1.2613 / (Re * sqrt_f)
        )

    @staticmethod
    def wang_darcy_friction_factor(Re: float, relative_roughness: float) -> float:
        """
        Calculate the Darcy friction factor with the Wang et al. (2014)
        supercritical-CO2 correlation adopted by Bai et al. (2023).

        Bai et al. use this correlation in their two-phase pure-CO2
        pressure-gradient model because it was developed for CO2 pipe
        flow. The returned value is a Darcy friction factor; callers that
        use the historical open-DARTS Fanning-friction convention must
        divide this value by 4.

        :param Re: Mixture Reynolds number.
        :param relative_roughness: Pipe relative roughness, wall roughness divided by pipe diameter.
        :return: Darcy friction factor.
        """
        if Re <= 0.0:
            return 0.0
        if Re < 2400.0:
            return 64.0 / Re

        inner = (relative_roughness / 29.36) ** 0.95 + (18.35 / Re) ** 1.108
        argument = relative_roughness / 1.72 - (9.26 / Re) * math.log10(inner)
        if argument <= 0.0:
            # Fall back to the existing Colebrook Fanning form converted to Darcy.
            return float(
                4.0 * fsolve(Pipe.colebrook, 0.005, args=(Re, relative_roughness))[0]
            )
        return (-2.34 * math.log10(argument)) ** -2.0

    @staticmethod
    def bhagwat_ghajar_gas_froude_number(
        j_g: float, rhoG: float, rhoL: float, theta: float, pipe_ID: float
    ) -> float:
        """
        Calculate the gas superficial Froude number used by Bhagwat and Ghajar.

        :param j_g: Gas superficial velocity [m/s].
        :param rhoG: Gas density [kg/m3].
        :param rhoL: Liquid density [kg/m3].
        :param theta: Pipe inclination angle [rad], measured from horizontal.
        :param pipe_ID: Pipe internal diameter [m].
        :return: Gas superficial Froude number.
        """
        density_difference = rhoL - rhoG
        cos_theta = math.cos(theta)
        if density_difference <= 0.0 or cos_theta <= np.finfo(float).eps:
            return math.inf
        return (
            math.sqrt(rhoG / density_difference)
            * abs(j_g)
            / math.sqrt(Pipe.g * pipe_ID * cos_theta)
        )

    @staticmethod
    def bhagwat_ghajar_gas_volumetric_fraction(j_g: float, j_l: float) -> float:
        """
        Calculate gas volumetric flow fraction from superficial velocities.

        :param j_g: Gas superficial velocity [m/s].
        :param j_l: Liquid superficial velocity [m/s].
        :return: Gas volumetric flow fraction.
        """
        total = abs(j_g) + abs(j_l)
        return 0.0 if total <= 0.0 else abs(j_g) / total

    @staticmethod
    def bhagwat_ghajar_gas_quality(
        j_g: float, j_l: float, rhoG: float, rhoL: float
    ) -> float:
        """
        Calculate gas mass quality from superficial velocities and densities.

        :param j_g: Gas superficial velocity [m/s].
        :param j_l: Liquid superficial velocity [m/s].
        :param rhoG: Gas density [kg/m3].
        :param rhoL: Liquid density [kg/m3].
        :return: Gas mass quality.
        """
        gas_mass_flux = rhoG * abs(j_g)
        liquid_mass_flux = rhoL * abs(j_l)
        total = gas_mass_flux + liquid_mass_flux
        return 0.0 if total <= 0.0 else gas_mass_flux / total

    def bhagwat_ghajar_c01_downward_low_froude_condition(
        self, theta_deg: float, Fr_sg: float
    ) -> bool:
        """
        Check the near-horizontal downward-flow condition used for C0,1.
        """
        return -50.0 <= theta_deg <= 0.0 and Fr_sg <= 0.1

    def bhagwat_ghajar_c4_downward_low_froude_condition(
        self, theta_deg: float, Fr_sg: float
    ) -> bool:
        """
        Check the near-horizontal downward-flow condition used for C4.
        """
        if self.drift_flux_model == "bai_2023":
            return -50.0 <= theta_deg <= 0.0 and Fr_sg <= 0.1
        return -50.0 <= theta_deg < 0.0 and Fr_sg <= 0.1

    def bhagwat_ghajar_profile_friction_factor(self, Re: float) -> float:
        """
        Calculate the Fanning friction factor used inside the B&G-family C0,1 term.
        """
        relative_roughness = self.geometry.wall_roughness / self.geometry.pipe_ID
        if self.drift_flux_model == "bai_2023":
            return self.wang_darcy_friction_factor(Re, relative_roughness) / 4.0
        if Re <= 0.0:
            return 0.0
        if Re < 2400.0:
            return 16.0 / Re
        return float(fsolve(self.colebrook, 0.005, args=(Re, relative_roughness))[0])

    def bhagwat_ghajar_profile_parameter(
        self,
        sG: float,
        sL: float,
        j_g: float,
        j_l: float,
        mixture_velocity: float,
        rhoG: float,
        rhoL: float,
        muG: float,
        muL: float,
        theta: float,
    ) -> float:
        """
        Calculate the B&G-family distribution coefficient.

        :param sG: Gas volume fraction.
        :param sL: Liquid volume fraction.
        :param j_g: Gas superficial velocity [m/s].
        :param j_l: Liquid superficial velocity [m/s].
        :param mixture_velocity: Mixture velocity magnitude [m/s].
        :param rhoG: Gas density [kg/m3].
        :param rhoL: Liquid density [kg/m3].
        :param muG: Gas viscosity [Pa.s].
        :param muL: Liquid viscosity [Pa.s].
        :param theta: Pipe inclination angle [rad], measured from horizontal.
        :return: Distribution coefficient C0.
        """
        if self.drift_flux_model == "bai_2023":
            rho_m = (sG * rhoG + sL * rhoL) / (sG + sL)
            mu_m = (sG * muG + sL * muL) / (sG + sL)
            Re = (
                rho_m
                * abs(mixture_velocity)
                * self.geometry.pipe_ID
                / max(mu_m, np.finfo(float).eps)
            )
        else:
            Re = (
                rhoL
                * abs(mixture_velocity)
                * self.geometry.pipe_ID
                / max(muL, np.finfo(float).eps)
            )

        fanning_f = self.bhagwat_ghajar_profile_friction_factor(Re)
        beta = self.bhagwat_ghajar_gas_volumetric_fraction(j_g, j_l)
        quality = self.bhagwat_ghajar_gas_quality(j_g, j_l, rhoG, rhoL)
        Fr_sg = self.bhagwat_ghajar_gas_froude_number(
            j_g, rhoG, rhoL, theta, self.geometry.pipe_ID
        )
        theta_deg = math.degrees(theta)

        if self.bhagwat_ghajar_c01_downward_low_froude_condition(theta_deg, Fr_sg):
            C01 = 0.0
        else:
            C01 = (
                0.2
                * (1.0 - math.sqrt(rhoG / rhoL))
                * ((2.6 - beta) ** 0.15 - math.sqrt(max(fanning_f, 0.0)))
                * (1.0 - quality) ** 1.5
            )

        density_ratio = rhoG / rhoL
        cos_theta = math.cos(theta)
        denominator = max(1.0 + cos_theta, np.finfo(float).eps)
        base = math.sqrt(
            max(
                (1.0 + density_ratio**2 * cos_theta) / denominator,
                np.finfo(float).eps,
            )
        )
        # In Equation 10 of Bhagwat,and Ghajar (2014) paper, sL and 2/5 need to be multiplied, but
        # in Equation 13 of Bai et al. (2023) paper, sL is powered by 2/5. I tried both for the
        # two CI tests comparing isothermal two-phase flow in wellbore with OLGA. The results using
        # power are much closer and make more sense.
        exponent = sL ** (2.0 / 5.0)
        low_re_term = (2.0 - density_ratio**2) / (1.0 + (Re / 1000.0) ** 2)
        high_re_term = (base**exponent + C01) / (
            1.0 + (1000.0 / max(Re, np.finfo(float).eps)) ** 2
        )
        return low_re_term + high_re_term

    def bhagwat_ghajar_drift_velocity(
        self,
        sL: float,
        j_g: float,
        rhoG: float,
        rhoL: float,
        muL: float,
        sigma: float,
        theta: float,
    ) -> float:
        """
        Calculate the B&G-family drift velocity.

        :param sL: Liquid volume fraction.
        :param j_g: Gas superficial velocity [m/s].
        :param rhoG: Gas density [kg/m3].
        :param rhoL: Liquid density [kg/m3].
        :param muL: Liquid dynamic viscosity [Pa.s].
        :param sigma: Gas-liquid surface tension [N/m].
        :param theta: Bai pipe inclination angle [rad], measured from horizontal.
        :return: Drift velocity [m/s] in the pipe coordinate system.
        """
        viscosity_ratio = muL / 0.001
        if viscosity_ratio > 10.0:
            C2 = (0.434 / math.log10(viscosity_ratio)) ** 0.15
        else:
            C2 = 1.0

        La = math.sqrt(sigma / (self.g * (rhoL - rhoG))) / self.geometry.pipe_ID
        if self.drift_flux_model == "bai_2023":
            C3 = (La / 0.025) ** 0.9 if La > 0.025 else 1.0
            liquid_holdup_factor = sL
        else:
            C3 = (La / 0.025) ** 0.9 if La < 0.025 else 1.0
            liquid_holdup_factor = math.sqrt(sL)
        theta_deg = math.degrees(theta)
        Fr_sg = self.bhagwat_ghajar_gas_froude_number(
            j_g, rhoG, rhoL, theta, self.geometry.pipe_ID
        )
        C4 = (
            -1.0
            if self.bhagwat_ghajar_c4_downward_low_froude_condition(theta_deg, Fr_sg)
            else 1.0
        )
        return (
            (0.35 * math.sin(theta) + 0.45 * math.cos(theta))
            * math.sqrt(self.g * self.geometry.pipe_ID * (rhoL - rhoG) / rhoL)
            * liquid_holdup_factor
            * C2
            * C3
            * C4
        )

    @staticmethod
    def bravo_profile_parameter(superficial_velocity):
        """
        Calculate the distribution coefficient using Bravo et al. equation 12.
        The empirical fit uses speed magnitude, independent of pipe ordering,
        with a reference speed of 1 m/s.

        :param superficial_velocity: Total superficial velocity j = sG*vG + sL*vL [m/s].
        :return: Dimensionless distribution coefficient C0.
        """
        return 1.0 + 0.5 * np.exp(-0.5 * np.abs(superficial_velocity))

    @classmethod
    def bravo_drift_velocity(
        cls, gas_holdup, superficial_velocity, rho_g, rho_l, mu_l, sigma
    ):
        """
        Calculate the upward drift speed using Bravo et al. equation 11.
        Reference viscosity is 0.001 Pa.s and reference speed is 1 m/s.
        Both viscosity and velocity ratios have exponent one.

        :param gas_holdup: Dimensionless gas volume fraction in [0, 1].
        :param superficial_velocity: Total superficial velocity j = sG*vG + sL*vL [m/s].
        :param rho_g: Gas density [kg/m3].
        :param rho_l: Liquid density [kg/m3].
        :param mu_l: Liquid viscosity [Pa.s].
        :param sigma: Gas-liquid surface tension [N/m].
        :return: Upward drift speed magnitude [m/s].
        """
        if np.any(np.asarray(mu_l) <= 0) or np.any(np.asarray(rho_l) <= 0):
            raise ValueError(
                "Bravo drift requires positive liquid viscosity and density."
            )
        return (
            1.53
            * (np.maximum(sigma * cls.g * (rho_l - rho_g), 0.0) / rho_l**2) ** 0.25
            * (0.001 / mu_l)
            * np.abs(superficial_velocity)
            * np.sqrt(np.clip(1.0 - gas_holdup, 0.0, 1.0))
        )

    def _update_bravo_drift_velocity(self):
        [
            xG_mass0_face,
            xL_mass0_face,
            sG0_face,
            sL0_face,
            rhoG0_face,
            rhoL0_face,
            _,
            muL0_face,
        ] = self.iter_phases_props0_face
        _, _, vG0, vL0 = self.velocities0
        indices = np.flatnonzero((sG0_face > 0) & (sL0_face > 0))
        self.vD0 = np.zeros(self.geometry.num_interfaces)
        self.IFT_face_filtered = np.empty(len(indices))
        direction = np.broadcast_to(
            -np.sign(np.cos(self.geometry.inclination_angle_radian)),
            self.vD0.shape,
        )
        for i, idx in enumerate(indices):
            sigma0 = self.physics.property_containers[0].IFT_ev.evaluate(
                rhoG0_face[idx], rhoL0_face[idx], xG_mass0_face[idx], xL_mass0_face[idx]
            )
            self.IFT_face_filtered[i] = sigma0
            j0 = sG0_face[idx] * vG0[idx] + sL0_face[idx] * vL0[idx]
            self.vD0[idx] = direction[idx] * self.bravo_drift_velocity(
                sG0_face[idx],
                j0,
                rhoG0_face[idx],
                rhoL0_face[idx],
                muL0_face[idx],
                sigma0,
            )

    def _closure_faces(self):
        """
        Mask of the faces of the previous timestep where the lagged drift-flux closures are evaluated: both phases
        present and rho_L > rho_G. The other faces take no slip, C00 = 1 and vD0 = 0. At rho_L <= rho_G, as for a trace
        of liquid whose OBL density lies below the gas density, N_B <= 0 lies outside the closures; no slip is their
        zero-buoyancy value and the limit of shi_t2well as rho_L - rho_G -> 0+. A NaN density keeps its face.
        """
        _, _, sG, sL, rhoG, rhoL, _, _ = self.iter_phases_props0_face
        return (sG > 0) & (sL > 0) & ~(rhoL - rhoG <= 0)

    def update_profile_parameter(self):
        if self.drift_flux_model == "bravo_2027":
            [_, _, sG0_face, sL0_face, _, _, _, _] = self.iter_phases_props0_face
            _, _, vG0, vL0 = self.velocities0
            mask = (sG0_face > 0) & (sL0_face > 0)
            j0 = sG0_face * vG0 + sL0_face * vL0
            self.C00 = np.ones(self.geometry.num_interfaces)
            self.C00_filtered = self.bravo_profile_parameter(j0[mask])
            self.C00[mask] = self.C00_filtered
            return
        geom = self.geometry
        num_interfaces = geom.num_interfaces
        [rhoM0_vM0, vM0_all, vG0, vL0] = self.velocities0
        [
            xG_mass0_face,
            xL_mass0_face,
            sG0_face,
            sL0_face,
            rhoG0_face,
            rhoL0_face,
            _,
            _,
        ] = self.iter_phases_props0_face
        self.IFT_face_filtered = np.array([])

        mask = self._closure_faces()
        at_least_one_true = any(mask)
        if at_least_one_true:
            indices = np.where(mask)[0]
            sG0_face_filtered = sG0_face[indices]
            rhoG0_face_filtered = rhoG0_face[indices]
            rhoL0_face_filtered = rhoL0_face[indices]
            rhoM0_vM0_filtered = rhoM0_vM0[indices]
            rhoM0_face_filtered = self.rhoM0_face[indices]
            # For IFT calculation
            xG_mass0_face_filtered = xG_mass0_face[indices]
            xL_mass0_face_filtered = xL_mass0_face[indices]

            # Constant or variable IFT using FluidModel depending on the class used by the user
            IFT0_face = np.zeros(len(indices))
            for i in range(len(indices)):
                IFT0_face[i] = self.physics.property_containers[0].IFT_ev.evaluate(
                    rhoG0_face_filtered[i],
                    rhoL0_face_filtered[i],
                    xG_mass0_face_filtered[i],
                    xL_mass0_face_filtered[i],
                )
            self.IFT_face_filtered = IFT0_face

            # self.Ku0_filtered = np.zeros(len(indices))
            # self.vC0_filtered = np.zeros(len(indices))

            # Calculate C00 from the solution of the previous time step
            vM0 = rhoM0_vM0_filtered / rhoM0_face_filtered
            NB0 = (geom.pipe_ID**2) * (
                self.g * (rhoL0_face_filtered - rhoG0_face_filtered) / IFT0_face
            )
            if self.drift_flux_model == "tang_2019":
                Dhat0 = np.sqrt(NB0)
                self.Ku0_filtered = np.clip(3.587 - 19.105 / (Dhat0 + 3.333), 0.0, 3.2)
            else:
                self.Ku0_filtered = np.sqrt(
                    self.Cku
                    / np.sqrt(NB0)
                    * (np.sqrt(1 + NB0 / (self.Cku**2 * self.Cw)) - 1)
                )
            self.vC0_filtered = (
                self.g
                * IFT0_face
                * (rhoL0_face_filtered - rhoG0_face_filtered)
                / rhoL0_face_filtered**2
            ) ** 0.25
            v_sgf0 = (
                self.Ku0_filtered
                * np.sqrt(rhoL0_face_filtered / rhoG0_face_filtered)
                * self.vC0_filtered
            )

            if self.drift_flux_model == "shi_t2well":
                flooding_fraction = self.Fv * sG0_face_filtered * abs(vM0) / v_sgf0
                beta0 = np.maximum(sG0_face_filtered, flooding_fraction)
                beta0 = np.clip(beta0, 0, 1)  # T2Well imposes 0 <= beta0 <= 1
                eta0 = (beta0 - self.B) / (1 - self.B)
                eta0 = np.clip(eta0, 0, 1)  # Shi et al. impose 0 <= eta <= 1
                C00_filtered = self.profile_A / (1 + (self.profile_A - 1) * eta0**2)
            elif self.drift_flux_model == "tang_2019":
                flooding_fraction = sG0_face_filtered * abs(vM0) / v_sgf0
                beta0 = np.maximum(sG0_face_filtered, flooding_fraction)
                beta0 = np.clip(beta0, 0, 1)  # T2Well imposes 0 <= beta0 <= 1
                eta0 = (beta0 - self.B) / (1 - self.B)
                eta0_squared = np.minimum(eta0**2, 1.0)
                C00_filtered = self.profile_A / (
                    1 + (self.profile_A - 1) * eta0_squared
                )
            elif self.drift_flux_model in self.bhagwat_ghajar_drift_flux_models:
                muG0_face = self.iter_phases_props0_face[6]
                muL0_face = self.iter_phases_props0_face[7]
                C00_filtered = np.zeros(len(indices))
                for i, idx in enumerate(indices):
                    jG0 = sG0_face[idx] * vG0[idx]
                    jL0 = sL0_face[idx] * vL0[idx]
                    if jG0 == 0.0 and jL0 == 0.0:
                        jG0 = sG0_face[idx] * vM0_all[idx]
                        jL0 = sL0_face[idx] * vM0_all[idx]
                    C00_filtered[i] = self.bhagwat_ghajar_profile_parameter(
                        sG0_face[idx],
                        sL0_face[idx],
                        jG0,
                        jL0,
                        abs(vM0_all[idx]),
                        rhoG0_face[idx],
                        rhoL0_face[idx],
                        muG0_face[idx],
                        muL0_face[idx],
                        self.bhagwat_ghajar_theta[idx],
                    )

            C00 = np.ones(num_interfaces)  # C00 all ones first
            self.C00 = np.ones(num_interfaces)
            self.C00_filtered = np.ones(len(indices))

            for i, idx in enumerate(indices):
                C00[idx] = C00_filtered[i]

            self.C00_filtered = C00_filtered
            self.C00 = C00
            # Set all profile parameters equal to 1
            # self.C00 = np.ones(num_interfaces)

        else:
            self.C00_filtered = 1
            self.C00 = np.ones(num_interfaces)

    def update_drift_velocity(self):
        if self.drift_flux_model == "bravo_2027":
            self._update_bravo_drift_velocity()
            return
        geom = self.geometry
        num_interfaces = geom.num_interfaces
        # if np.all(self.C00 == 1):
        #     vD0 = np.zeros(num_interfaces)
        # else:
        mask = self._closure_faces()
        if mask.any():
            [_, _, sG0_face, sL0_face, rhoG0_face, rhoL0_face, _, muL0_face] = (
                self.iter_phases_props0_face
            )
            [_, vM0, vG0, vL0] = self.velocities0

            indices = np.where(mask)[0]
            sG0_face_filtered = sG0_face[indices]
            sL0_face_filtered = sL0_face[indices]
            rhoG0_face_filtered = rhoG0_face[indices]
            rhoL0_face_filtered = rhoL0_face[indices]
            vM0_filtered = vM0[indices]
            rhoM0_face_filtered = self.rhoM0_face[indices]

            if not self.enable_profile_parameter:
                # Use this function to evaluate Ku0_filtered and vC0_filtered for drift velocity;
                # reset C00 afterward because the profile parameter itself is disabled.
                self.update_profile_parameter()
                self.C00 = np.ones(num_interfaces)
                self.C00_filtered = np.ones(len(indices))

            if self.drift_flux_model in self.bhagwat_ghajar_drift_flux_models:
                vD0 = np.zeros(num_interfaces)
                for index, value in enumerate(indices):
                    jG0 = sG0_face[value] * vG0[value]
                    jL0 = sL0_face[value] * vL0[value]
                    if jG0 == 0.0 and jL0 == 0.0:
                        jG0 = sG0_face[value] * vM0[value]
                        jL0 = sL0_face[value] * vM0[value]
                    vD0[value] = self.bhagwat_ghajar_drift_velocity(
                        sL0_face[value],
                        jG0,
                        rhoG0_face[value],
                        rhoL0_face[value],
                        muL0_face[value],
                        self.IFT_face_filtered[index],
                        self.bhagwat_ghajar_theta[value],
                    )
                self.vD0 = vD0
                return

            # Calculate the K function to make a smooth transition of drift velocity between
            # the bubble-rise and film-flooding stages
            K0_filtered = np.zeros(len(self.C00_filtered))
            # If type of self.Ku0_filtered is float, this if block turns it into a list.
            if type(self.Ku0_filtered) is float:
                self.Ku0_filtered = [self.Ku0_filtered]

            for index, value in enumerate(indices):
                if sG0_face[value] <= self.a1:
                    K0_filtered[index] = 1.53
                elif self.a1 < sG0_face[value] < self.a2:
                    K0_filtered[index] = 1.53 + (
                        self.C00_filtered[index] * self.Ku0_filtered[index] - 1.53
                    ) / 2 * (
                        1
                        - np.cos(
                            math.pi * (sG0_face[value] - self.a1) / (self.a2 - self.a1)
                        )
                    )
                elif sG0_face[value] >= self.a2:
                    K0_filtered[index] = (
                        self.C00_filtered[index] * self.Ku0_filtered[index]
                    )

            if self.drift_flux_model == "tang_2019":
                eps = np.finfo(float).eps
                safe_rhoG_face = np.maximum(rhoG0_face_filtered, eps)
                safe_rhoL_face = np.maximum(rhoL0_face_filtered, eps)
                safe_muL_face = np.maximum(muL0_face[indices], eps)

                tang_params = self.tang_df_params
                theta_filtered = self.tang_theta[indices]

                denominator_vd = (
                    self.C00_filtered
                    * sG0_face_filtered
                    * np.sqrt(safe_rhoG_face / safe_rhoL_face)
                    + 1
                    - self.C00_filtered * sG0_face_filtered
                )
                vDv = (
                    (1 - self.C00_filtered * sG0_face_filtered)
                    * self.vC0_filtered
                    * K0_filtered
                    / np.maximum(denominator_vd, eps)
                )

                N_l = safe_muL_face / np.maximum(
                    (safe_rhoL_face - safe_rhoG_face)
                    * np.power(geom.pipe_ID, 1.5)
                    * math.sqrt(self.g),
                    eps,
                )
                N_Eo = (
                    self.g
                    * (safe_rhoL_face - safe_rhoG_face)
                    * (geom.pipe_ID**2)
                    / np.maximum(self.IFT_face_filtered, eps)
                )
                vDh = (
                    np.sqrt(self.g * geom.pipe_ID)
                    * (
                        tang_params.N1
                        - tang_params.N2
                        * (N_l**tang_params.N4)
                        / np.maximum(
                            N_Eo**tang_params.N3,
                            eps,
                        )
                    )
                    * sG0_face_filtered
                    * sL0_face_filtered
                )

                transition_angle = theta_filtered + np.deg2rad(
                    tang_params.m2 * vM0_filtered
                )
                transition_argument = 50.0 * np.sin(transition_angle)
                transition = 1 - 2 / (
                    1 + np.exp(np.clip(transition_argument, -700.0, 700.0))
                )
                Re_L = (
                    np.abs(vM0_filtered) * safe_rhoL_face * geom.pipe_ID / safe_muL_face
                )
                low_re_multiplier = (1 + 1000.0 / (Re_L + 1000.0)) ** tang_params.m3

                vD_filtered = (
                    tang_params.m1 * vDv * np.sin(theta_filtered)
                    + transition * vDh * np.cos(theta_filtered)
                ) * low_re_multiplier

                vD0 = np.zeros(num_interfaces)
                vD0[indices] = vD_filtered
                self.vD0 = vD0
                return

            # Calculate the adjustment function for the mist flow regime
            Xm1 = self.adjustment_func_params.Xm1
            Xm2 = self.adjustment_func_params.Xm2
            Gm1 = self.adjustment_func_params.Gm1
            Gm2 = self.adjustment_func_params.Gm2
            alpha = self.adjustment_func_params.alpha
            lambdaa = self.adjustment_func_params.lambdaa

            # I'm not sure if X should be multiplied by C0 or not.
            # Calculate gas mass fraction [dimensionless]
            X0 = (
                sG0_face_filtered
                * rhoG0_face_filtered
                / (
                    sG0_face_filtered * rhoG0_face_filtered
                    + sL0_face_filtered * rhoL0_face_filtered
                )
            )

            # Calculate G0: the total mass flux (or total mass flow rate per unit cross-sectional area) [kg/m2/s]
            G0 = rhoM0_face_filtered * abs(vM0_filtered)

            # Determinant of the matrix
            numerator = alpha * (
                X0 * (Gm1 - Gm2) - G0 * (Xm1 - Xm2) + (Xm1 * Gm2 - Xm2 * Gm1)
            )

            denominator = np.sqrt((Xm2 - Xm1) ** 2 + (alpha * Gm2 - alpha * Gm1) ** 2)
            Dm = numerator / denominator
            f0 = np.maximum(
                0.0, 1 - np.minimum(1, G0 / Gm1) * np.exp(-lambdaa * Dm * abs(Dm))
            )

            # Calculate drift velocity
            vD0 = np.zeros(num_interfaces)  # vD0 all zeros first
            for index, value in enumerate(indices):
                vD0[value] = (
                    (1 - self.C00_filtered[index] * sG0_face_filtered[index])
                    * self.vC0_filtered[index]
                    * K0_filtered[index]
                    * self.m[value]
                    * f0[index]
                    / (
                        self.C00_filtered[index]
                        * sG0_face_filtered[index]
                        * np.sqrt(
                            rhoG0_face_filtered[index] / rhoL0_face_filtered[index]
                        )
                        + 1
                        - self.C00_filtered[index] * sG0_face_filtered[index]
                    )
                )
                # vD0[value] = (1 - self.C00_filtered[index] * sG0_face_filtered[index]) * self.vC0_filtered[index] * K0_filtered[index] * self.m[value] / (self.C00_filtered[index] * sG0_face_filtered[index] * np.sqrt(rhoG0_face_filtered[index] / rhoL0_face_filtered[index]) + 1 - self.C00_filtered[index] * sG0_face_filtered[index])
        else:
            vD0 = np.zeros(num_interfaces)
        self.vD0 = -vD0  # I multiplied the drift velocity by -1 because I changed the positive direction of the well from top to bottom.

    def eval_phase_vels_and_ders(
        self, Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter
    ):
        """
        Evaluate pipe phase velocities and their derivatives with respect to primary variables

        :param Xn_dfm_well: Vector containing the state of pipe segments (ordered block by block) of the previous time step
        :type Xn_dfm_well: np.ndarray
        :param X_dfm_well: Vector containing the state of pipe segments (ordered block by block) of the current time step
        :type X_dfm_well: np.ndarray
        :param dt: Time step size [day]
        :type dt: float
        :param simulation_time: Simulation time [day]
        :type simulation_time: float
        :param iter_counter: Iteration counter of the current time step
        :type iter_counter: int
        :return: Tuple (phases_vels, phases_vels_ders) in the layout of ``ms_well.phases_vels`` and
            ``ms_well.phases_vels_ders`` [m/day], built from vG, vL and, with diff_method 'OBL', vG_der and vL_der
        """
        phase_vels = self.eval_phase_vels(
            Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter, flag=1
        )
        vG, vL = self.vG, self.vL
        if self.diff_method == "OBL":
            return self._engine_layout(vG, vL, self.vG_der, self.vL_der)

        vel_der_matrix_G, vel_der_matrix_L = self.differentiate_phase_vels_with_perturb(
            phase_vels, Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter
        )
        # Extract the dense matrix of phase velocity derivatives
        return self._engine_layout(
            vG,
            vL,
            vel_der_matrix_G[self.conn_row_idx, self.conn_local_col_idx],
            vel_der_matrix_L[self.conn_row_idx, self.conn_local_col_idx],
        )

    def _engine_layout(self, vG, vL, vG_der=None, vL_der=None):
        """
        Arrange interface velocities and their derivatives as the engine reads them.

        :param vG: Gas velocities at the interfaces [m/s]
        :param vL: Liquid velocities at the interfaces [m/s]; with three mobile phases, those of both liquids
        :param vG_der: Derivatives of vG [m/day], shape (num_interfaces, 2 * n_vars), or None
        :param vL_der: Derivatives of vL [m/day], shape (num_interfaces, 2 * n_vars), or None
        :return: Tuple (phases_vels, phases_vels_ders) in the layout of ``ms_well.phases_vels`` and
            ``ms_well.phases_vels_ders`` [m/day]; phases_vels_ders is None if vG_der is None
        """
        n_conns = self.geometry.num_interfaces
        n_vars = self.physics.n_vars
        nph = self.physics.nph

        # Process phase velocities for two- and three-phase flow, converting m/s to m/day
        phase_vels = np.zeros((n_conns, nph), dtype=np.float64)
        phase_vels[:, self.g_idx] = vG * 24 * 60 * 60
        if self.n_mobile_phases == 2:
            phase_vels[:, self.l_idx] = vL * 24 * 60 * 60
        elif self.n_mobile_phases == 3:
            phase_vels[:, self.la_idx] = vL * 24 * 60 * 60
            phase_vels[:, self.lb_idx] = vL * 24 * 60 * 60
        phase_vels = phase_vels.ravel(order="F")
        if vG_der is None:
            return phase_vels, None

        # Process derivatives of phase velocities for two- and three-phase flow
        phase_vels_ders = np.zeros((n_conns * 2 * n_vars, nph), dtype=np.float64)
        phase_vels_ders[:, self.g_idx] = vG_der.ravel()
        if self.n_mobile_phases == 2:
            phase_vels_ders[:, self.l_idx] = vL_der.ravel()
        elif self.n_mobile_phases == 3:
            phase_vels_ders[:, self.la_idx] = vL_der.ravel()
            phase_vels_ders[:, self.lb_idx] = vL_der.ravel()
        phase_vels_ders = phase_vels_ders.ravel(order="F")

        return phase_vels, phase_vels_ders

    def _get_local_op_derivatives(self, op_idx: int) -> np.ndarray:
        """
        Return each segment's operator derivatives with respect to its own state.

        The engine stores derivatives for all mesh blocks. Slice the contiguous
        blocks of this well, starting at its well-head block, without expanding
        them into a full-well Jacobian. The result is a view of the engine array.

        :param op_idx: Operator index in the engine's per-block operator array.
        :return: Array of shape (num_segments, n_vars). Entry (i, j) is the
            derivative of operator op_idx in segment i with respect to that
            segment's primary variable j.
        """
        n = self.geometry.num_segments
        well_obj = self.reservoir.get_well(self.name)
        start = well_obj.well_head_idx
        arr = np.asarray(self.physics.engine.op_ders_arr).reshape(
            self.reservoir.mesh.n_blocks, self.physics.n_ops, self.physics.n_vars
        )
        return arr[start : start + n, op_idx, :]

    def _interface_derivative_blocks(
        self, local: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Place segment derivatives into the left and right blocks of each interface.

        At interface i, the first n_vars columns belong to segment i and the
        last n_vars columns to segment i + 1. Columns belonging to the other
        segment are zero in each returned array, so the arrays can be combined
        to differentiate interface averages and side-selection rules.

        :param local: Segment derivatives of shape (num_segments, n_vars).
        :return: Tuple (left, right), each with shape (num_interfaces, 2 * n_vars).
            left[i, :n_vars] contains local[i]; right[i, n_vars:] contains
            local[i + 1]. All remaining entries are zero.
        """
        n_vars = self.physics.n_vars
        left = np.zeros((self.geometry.num_interfaces, 2 * n_vars), dtype=local.dtype)
        right = np.zeros_like(left)
        left[:, :n_vars] = local[:-1]
        right[:, n_vars:] = local[1:]
        return left, right

    def differentiate_phase_vels_with_perturb(
        self, phase_vels, Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter
    ):
        """
        Differentiate phase velocities using the perturbation-based numerical differentiation of a copy of
        X_dfm_well, which stays unchanged
        """
        n_conns = self.geometry.num_interfaces
        n_vars = self.physics.n_vars
        n_phase_vels = n_conns * 2
        n_primary_vars = len(X_dfm_well)
        n_segments = self.geometry.num_segments

        # Preallocate the matrix of derivatives of phase velocities
        vel_der_matrix = np.zeros((n_phase_vels, n_primary_vars))
        X = np.array(X_dfm_well)

        for i in range(n_segments):
            # Derivatives of all the phase velocities with respect to the pressure of segment i
            X[i * n_vars] += self.eps_p
            vel_der_matrix[:, i * n_vars] = (
                self.eval_phase_vels(
                    Xn_dfm_well, X, dt, simulation_time, iter_counter, flag=0
                )
                - phase_vels
            ) / self.eps_p
            X[i * n_vars] = X_dfm_well[i * n_vars]

            for j in range(1, self.physics.nc):
                # Derivatives of all the phase velocities with respect to the mole fraction of component j in segment i
                X[i * n_vars + j] += self.eps_z
                vel_der_matrix[:, i * n_vars + j] = (
                    self.eval_phase_vels(
                        Xn_dfm_well, X, dt, simulation_time, iter_counter, flag=0
                    )
                    - phase_vels
                ) / self.eps_z
                X[i * n_vars + j] = X_dfm_well[i * n_vars + j]

            if not self.isothermal:
                # Derivatives of all the phase velocities with respect to the temperature of segment i
                X[i * n_vars + n_vars - 1] += self.eps_temp
                vel_der_matrix[:, i * n_vars + n_vars - 1] = (
                    self.eval_phase_vels(
                        Xn_dfm_well, X, dt, simulation_time, iter_counter, flag=0
                    )
                    - phase_vels
                ) / self.eps_temp
                X[i * n_vars + n_vars - 1] = X_dfm_well[i * n_vars + n_vars - 1]

        # Update properties at the current time step with the original primary variables (original X_dfm_well)
        # unaffected by eps_p, eps_temp, and eps_z
        _ = self.eval_phase_vels(
            Xn_dfm_well, X_dfm_well, dt, simulation_time, iter_counter, flag=0
        )

        vel_der_matrix_G = vel_der_matrix[: n_phase_vels // 2, :]
        vel_der_matrix_L = vel_der_matrix[n_phase_vels // 2 :, :]

        return vel_der_matrix_G, vel_der_matrix_L
