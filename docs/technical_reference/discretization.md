# Discretization and approximations

`model.discretization` is the place where a model chooses its discretizations and
approximations and sets their parameters: the flow flux family, the advective face value,
single flux and accumulation terms, the mechanics discretizer and its options, the contact
solver and the time integration of the flow equations. It selects and parametrizes the
existing implementations; it does not change them.

```python
from darts.discretization import MPFA, WENO2

class Model(DartsModel):
    def __init__(self):
        super().__init__()
        self.discretization.flux = MPFA()
        self.discretization.transport = WENO2(face_bound=4.0)
        self.discretization.terms.permporo = True
        ...
```

## What can be set

Each approximation is a class that carries its parameters; a choice is an instance of it.
A term is a bool, or a scalar for which 0 switches it off. `None` everywhere means *keep
what is stored*: the native value in brackets, or a value written the legacy way.

```text
model.discretization : DiscretizationSpec
├─ flux: TPFA() | MPFA() | None                  [tpfa]   engine family; the reservoir builds the stencils
├─ transport: SPU() | WENO2(...) | None          [spu]
│    WENO2.epsilon [1e-12], power [2], bound_fallback [True], face_bound [2.0; 0 = no bound]
│    WENO2.condition_limit [1e8; inf = no limit], max_candidates [16; at most 64]
├─ upwinding: PPU() | IHU(...) | None            [ppu]    donor cells of the phase mobilities
│    IHU.smoothing [2.0; 0 = mean of the two cells], reference_density [1000.0 kg/m3]
├─ terms: TermsSpec
│    permporo [False], phase_existence_tolerance [1e-6], phase_existence_ramp [0.0 = step]
│    fickian_energy_transport [True], potential_energy_gravity [0.0 = off]
│    gravity_face_density ['mean'] | 'saturation'
│    absent_phase_density: AbsentPhaseDensity(incipient_z, ...) | None     [None = density 0]
│       rule ['injected'] | 'binary' | 'nfp', face [None] | 'present' | 'signed'
│       tie_line_flash (rules 'binary' and 'nfp'), gas ['V'], brine ['Aq']
├─ mechanics: MechDiscretizer(...) | PMDiscretizer(...) | None      THMCModel only
│    both: neumann_boundaries_grad_reconstruction [True]
│    MechDiscretizer: gradients_extended_stencil [False]  (poroelasticity only)
│    PMDiscretizer: scheme ['default'], min_alpha_stabilization [0.01; 0 = no floor]
├─ contact: ContactSpec
│    solver ['return_mapping'] | 'flux_from_previous_iteration'
└─ time: TimeSpec
     flow: BackwardEuler()
```

The registries `FLUX`, `TRANSPORT`, `UPWINDING`, `MECHANICS` and `FLOW_TIME` map names to
classes, for models that take a string argument: `self.discretization.transport =
TRANSPORT[name]()`. Field meanings and native values are in the class docstrings. A misspelt
attribute, a wrong type or an out-of-range value raises `TypeError` or `ValueError` naming
the field.

Three choices concern buoyant two-phase flow. `IHU()` takes the viscous,
gravity and capillary parts of a two-phase flux from their own donor cells (Bosma et al.
2022). `gravity_face_density = 'saturation'` weights the face density of a phase with the
saturations of the two cells. `absent_phase_density` gives a phase absent from a state the
density of the phase that would form there, instead of 0. For a binary that density is the
one tie-line at the cell pressure; with more components the `rule` picks the tie-line
(`AbsentPhaseDensity` docstring).

## When settings take effect

| Field | Consumed | Set it |
|---|---|---|
| `flux`, `transport` and the WENO2 `condition_limit`, `max_candidates`, `terms.potential_energy_gravity` | once, in `init()` (engine class, WENO2 geometry, `init_wells()`) | before `init()` |
| `terms.absent_phase_density` | by `physics.set_operators()`, in `init()` and in every parallel-evaluation worker, which rebuilds the model from its constructor arguments | in the constructor; before `init()` without `parallel_evaluation` |
| WENO2 `epsilon`, `power`, `bound_fallback`, `face_bound`; `upwinding` and its parameters; `terms.permporo`, `phase_existence_tolerance`, `phase_existence_ramp`, `fickian_energy_transport`, `gravity_face_density` | at every assembly | any time; an edit applies from the next `run()` or `update_discretization()` |
| `mechanics` and its options | when the reservoir computes its stencils, in the constructor | in a `THMCModel` subclass before `super().__init__()`; `self.discretizer_name = 'pm_discretizer'` is the short form |
| `contact.solver` | `THMCModel.reinit()`, after the equilibrium stage | before `reinit()` |

A field changed after its consumer ran raises at the next sync (`reset()`, the start of
`run()`, or `update_discretization()`). A model with its own Newton loop calls
`update_discretization()` to apply live edits.

`print_config()` lists the configuration the engine runs, each value followed by its
source when the spec does not set it. `darts.discretization.effective(model)` returns the
same configuration as a spec; its `to_dict()` is the key for caches and traces, while
`model.discretization.to_dict()` is the request as written. Persist specs with
`to_dict()`.

## Support checks

The engine family decides what is implemented. A request the engine would ignore raises
`UnsupportedApproximationError` (a `NotImplementedError` and a `ValueError`) before the
expensive setup, listing every problem at once; defaults pass on every engine.
`darts.discretization.support_table()` prints the table:

| request | tpfa_cpu | tpfa_gpu | mpfa_cpu | mpfa_gpu | elastic | pm |
| --- | --- | --- | --- | --- | --- | --- |
| `flux` | yes | yes | yes | yes |  |  |
| `transport=weno2` | yes | yes | yes | yes |  |  |
| `upwinding=ihu` | yes | yes |  |  |  |  |
| `terms.permporo` | yes | yes |  |  |  |  |
| `terms.phase_existence_tolerance` | yes | yes | yes | yes |  |  |
| `terms.phase_existence_ramp` | yes | yes |  |  |  |  |
| `terms.fickian_energy_transport=True` | yes | yes |  |  |  |  |
| `terms.fickian_energy_transport=False` | yes |  | yes | yes | yes |  |
| `terms.potential_energy_gravity` | yes | yes |  |  |  |  |
| `terms.gravity_face_density=saturation` | yes | yes |  |  |  |  |
| `terms.absent_phase_density` | yes | yes | yes | yes |  |  |
| `kinetics and sources (KIN_OP)` | yes | yes |  |  |  |  |
| `molecular diffusion` | yes | yes | yes | yes |  |  |
| `velocity reconstruction and dispersion` | yes | yes |  |  |  |  |
| `DFM wells` | yes |  |  |  |  |  |
| `mechanics` |  |  |  |  | yes | yes |
| `contact.solver` |  |  |  |  |  | yes |

Besides the table, `init()` checks that the reservoir's connection list matches the flux
family, `THMCModel` checks that the physics, the reservoir and the spec name the same
mechanics discretizer and that the options reached the discretizer before its stencils
were computed, and `reinit()` checks the contact solver against what the contacts hold
(`flux_from_previous_iteration` needs the `PENALIZED` normal condition, no rate-and-state
friction and no radiation damping). Combinations are checked too. `IHU()` needs two phases
and does not take DFM wells, adjoints, WENO2 transport, or velocity reconstruction on the
GPU. `gravity_face_density = 'saturation'` and `phase_existence_ramp` do not take adjoints.
An `AbsentPhaseDensity.face` needs `gravity_face_density = 'saturation'` and takes no DFM
wells or potential energy of a thermal model, which read the saturations it replaces. A
worker whose rebuilt model lacks the absent-phase density of the main process makes the
parallel evaluation fall back to serial, with a warning.

## Legacy spellings

| Legacy | Now |
|---|---|
| `params.transport_scheme = sim_params.weno2`, `params.weno_*` | `discretization.transport = WENO2(...)` |
| `params.enable_permporo`, `params.phase_existence_tolerance` | `discretization.terms.permporo`, `.phase_existence_tolerance` |
| `init(discr_type='mpfa')` | `discretization.flux = MPFA()`; the argument still works and must agree |
| `self.discretizer_name = ...` | `discretization.mechanics = PMDiscretizer(...)`; the name is an alias |
| `set_scheme_pm_discretizer('stabilized')` | `PMDiscretizer(scheme='apply_eigen_splitting_new', min_alpha_stabilization=0.5)` |
| `reservoir.grav_acceleration_for_spe = g` | `discretization.terms.potential_energy_gravity = g` |
| `params.gravity_face_density = sim_params.grav_density_saturation`, `params.phase_existence_ramp` | `discretization.terms.gravity_face_density = 'saturation'`, `.phase_existence_ramp` |
| `engine.flux_scheme = 'ihu'`, `engine.ihu_smoothing`, `engine.ihu_reference_density` | `discretization.upwinding = IHU(smoothing=..., reference_density=...)` |
| `AbsentPhaseDensity(...).install(physics)` in a `set_operators()` override | `discretization.terms.absent_phase_density = AbsentPhaseDensity(...)` in the constructor, no override |

Direct writes to `sim_params` still work and emit a `DeprecationWarning` at the user's
line; `sim_params` is being phased out. A direct write that disagrees with an explicit spec
value raises *set it in one place*.

## Adding an approximation

1. A `@dataclass(slots=True)` class in `darts/discretization/specs.py` with a `NAME`, its
   parameters (`None` where the value already has storage) and `validate()`; add it to its
   registry.
2. For each stored field, an entry `(attribute, spec path, to C++, from C++)` in the
   binding (`_params_pairs` or the class's `pairs()`) and its native value in `NATIVE`;
   a setup field is frozen at its consumer.
3. A row in `SUPPORT` and its request in `_requested()`.
4. Extend `tests/test_discretization.py`: the native values, the support table, the
   binding.
