"""GPUSolverSpec -> sim_params translation of the GPU chain options.

Exercises ``LinearSolver._apply_gpu_solver`` / ``_clear_gpu_factory_params`` on a
stub model (no engine, no GPU): the spec fields (cell order, ILU(0) well-row
decoupling, CPR global stage and its FSAI parameters, SpMV kernel) must reach ``sim_params``,
invalid values must be rejected before the engine builds a chain, and a solver
re-selection must not inherit them. The tests are skipped on a ``darts.engines``
build whose ``sim_params`` lacks the fields. The orderings module itself is
covered by ``test_linear_solver_orderings.py``.
"""

import pytest

from darts.linear_solvers.orderings import tile_red_black_permutation

N_VARS = 5
N_CELLS = 12  # 4 x 3 grid
N_WELL_BLOCKS = 2


class _Physics:
    n_vars = N_VARS
    engine = None  # LinearSolver._block_size then falls back to n_vars


class _Mesh:
    n_res_blocks = N_CELLS
    n_blocks = N_CELLS + N_WELL_BLOCKS


class _Reservoir:
    mesh = _Mesh()


class _Model:
    platform = "gpu"

    def __init__(self, sim_params, with_mesh=True):
        self.params = sim_params()
        self.physics = _Physics()
        if with_mesh:
            self.reservoir = _Reservoir()


@pytest.fixture()
def sim_params():
    pytest.importorskip("darts.engines")
    from darts.engines import sim_params

    for name in (
        "cell_perm",
        "ilu0_decouple_rows",
        "cpr_global_stage",
        "fsai_pattern_power",
        "fsai_filter",
        "fsai_hub_degree",
        "spmv_kernel",
    ):
        if not hasattr(sim_params(), name):
            pytest.skip(f"darts.engines built without sim_params.{name}")
    return sim_params


@pytest.fixture()
def model(sim_params):
    return _Model(sim_params)


def _apply(model, spec):
    from darts.linear_solvers import LinearSolver

    solver = LinearSolver(spec, model=model)
    solver._apply_gpu_solver()
    return solver


def _full_perm():
    return tile_red_black_permutation(4, 3, 1, tile=2, n_extra=N_WELL_BLOCKS)


# --- spec -> sim_params ------------------------------------------------------


def test_defaults_leave_engine_defaults(model, sim_params):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec())
    p = model.params
    assert list(p.cell_perm) == []
    assert p.ilu0_decouple_rows == 0
    assert (
        p.cpr_global_stage == ""
    )  # engine default: DARTS_CPR_STAGE2 hook, else ILU(0)
    assert p.fsai_pattern_power == 1
    assert p.fsai_filter == 0.0
    assert p.fsai_hub_degree == 0
    assert p.spmv_kernel == ""  # engine default: cuSPARSE
    assert p.linear_type == sim_params.gpu_gmres_cpr_amgx_ilu


def test_fields_reach_sim_params(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    perm = _full_perm()
    _apply(
        model,
        AMGXCPRSolverSpec(
            cell_perm=perm,
            ilu0_decouple_rows=5,
            cpr_global_stage="fsai",
            fsai_pattern_power=2,
            fsai_filter=1e-3,
            fsai_hub_degree=8,
            spmv_kernel="custom",
            schur_elim_count=1,
            schur_elim_rows=[0],
            schur_elim_cols=[1],
        ),
    )
    p = model.params
    assert list(p.cell_perm) == perm.tolist()
    assert p.ilu0_decouple_rows == 5
    assert p.cpr_global_stage == "fsai"
    assert p.fsai_pattern_power == 2
    assert p.fsai_filter == pytest.approx(1e-3)
    assert p.fsai_hub_degree == 8
    assert p.spmv_kernel == "custom"
    assert p.schur_elim_count == 1  # combines with the Schur-reduced chain


def test_stage_name_is_case_insensitive(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec(cpr_global_stage="MCSGS"))
    assert model.params.cpr_global_stage == "mcsgs"


def test_spmv_kernel_names(model):
    from darts.linear_solvers import AMGXCPRSolverSpec, CuDSSSolverSpec

    _apply(model, AMGXCPRSolverSpec(spmv_kernel="Custom"))
    assert model.params.spmv_kernel == "custom"  # case-insensitive
    _apply(model, AMGXCPRSolverSpec(spmv_kernel="cusparse"))
    assert model.params.spmv_kernel == "cusparse"
    # the kernel is a property of the Jacobian, so every GPU family carries it
    _apply(model, CuDSSSolverSpec(spmv_kernel="custom"))
    assert model.params.spmv_kernel == "custom"
    _apply(model, AMGXCPRSolverSpec())
    assert model.params.spmv_kernel == ""


def test_cell_perm_accepts_python_list(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    perm = _full_perm().tolist()[::-1]
    _apply(model, AMGXCPRSolverSpec(cell_perm=perm))
    assert list(model.params.cell_perm) == perm


def test_cell_perm_array_is_stored_as_a_list(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    spec = AMGXCPRSolverSpec(cell_perm=_full_perm())
    assert spec.cell_perm == _full_perm().tolist()
    assert spec == AMGXCPRSolverSpec(cell_perm=_full_perm().tolist())
    assert spec.to_dict()["cell_perm"] == _full_perm().tolist()
    _apply(model, spec)
    assert list(model.params.cell_perm) == _full_perm().tolist()


def test_empty_cell_perm_is_the_natural_order(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    _apply(model, AMGXCPRSolverSpec(cell_perm=_full_perm()))
    _apply(model, AMGXCPRSolverSpec(cell_perm=[]))
    assert list(model.params.cell_perm) == []


def test_cell_perm_without_mesh_is_checked_against_its_own_length(sim_params):
    from darts.linear_solvers import AMGXCPRSolverSpec

    model = _Model(sim_params, with_mesh=False)
    _apply(model, AMGXCPRSolverSpec(cell_perm=[2, 0, 1]))
    assert list(model.params.cell_perm) == [2, 0, 1]
    with pytest.raises(ValueError):
        _apply(model, AMGXCPRSolverSpec(cell_perm=[2, 0, 2]))


def test_reselection_does_not_inherit(model):
    from darts.linear_solvers import AMGXCPRSolverSpec, CuDSSSolverSpec

    _apply(
        model,
        AMGXCPRSolverSpec(
            cell_perm=_full_perm(),
            ilu0_decouple_rows=5,
            cpr_global_stage="fsai",
            fsai_pattern_power=2,
            fsai_hub_degree=8,
            spmv_kernel="custom",
        ),
    )
    _apply(model, AMGXCPRSolverSpec())
    p = model.params
    assert list(p.cell_perm) == []
    assert p.ilu0_decouple_rows == 0
    assert p.cpr_global_stage == ""
    assert p.fsai_pattern_power == 1
    assert p.fsai_hub_degree == 0
    assert p.spmv_kernel == ""
    # another GPU family carries the same base fields and clears them too
    _apply(model, AMGXCPRSolverSpec(cpr_global_stage="mcsgs", ilu0_decouple_rows=3))
    _apply(model, CuDSSSolverSpec())
    assert p.cpr_global_stage == ""
    assert p.ilu0_decouple_rows == 0


def test_clear_gpu_factory_params_resets_everything(model):
    from darts.linear_solvers import AMGXCPRSolverSpec

    solver = _apply(
        model,
        AMGXCPRSolverSpec(
            cell_perm=_full_perm(),
            ilu0_decouple_rows=5,
            cpr_global_stage="mcsgs",
            fsai_filter=0.5,
            spmv_kernel="custom",
        ),
    )
    solver._clear_gpu_factory_params()
    p = model.params
    assert list(p.cell_perm) == []
    assert p.ilu0_decouple_rows == 0
    assert p.cpr_global_stage == ""
    assert p.fsai_filter == 0.0
    assert p.spmv_kernel == ""


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cpr_global_stage="ilu1"),
        dict(cpr_global_stage="amgx"),
        dict(cpr_global_stage="amgx_bs1"),
        dict(cpr_global_stage="fsai", fsai_pattern_power=3),
        dict(cpr_global_stage="fsai", fsai_filter=-1.0),
        dict(cpr_global_stage="fsai", fsai_hub_degree=-1),
        dict(ilu0_decouple_rows=-1),
        dict(spmv_kernel="custom_f32"),
        dict(spmv_kernel=""),
        dict(cell_perm=[0, 1, 2]),  # not every block of the mesh
        dict(cell_perm=list(range(N_CELLS + N_WELL_BLOCKS - 1)) + [0]),  # duplicate
    ],
)
def test_invalid_values_raise(model, kwargs):
    from darts.linear_solvers import AMGXCPRSolverSpec

    with pytest.raises(ValueError):
        _apply(model, AMGXCPRSolverSpec(**kwargs))


def test_stage_names_are_the_documented_ones():
    from darts.linear_solvers import GPUSolverSpec

    assert GPUSolverSpec.CPR_GLOBAL_STAGES == ("ilu0", "fsai", "mcsgs")
    assert GPUSolverSpec.SPMV_KERNELS == ("cusparse", "custom")
