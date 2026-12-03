from __future__ import annotations

import os
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from darts.engines import redirect_darts_output, well_control_iface

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from darts.linear_solvers import SuperLUSolverSpec
from darts.models.darts_model import DartsModel
from darts.physics.base.physics import PhysicsBase
from darts.physics.base.property_container import PropertyContainer
from darts.physics.properties.basic import ConstFunc, PhaseRelPerm
from darts.physics.properties.density import DensityBasic
from darts.physics.properties.flash import ConstantK
from darts.reservoirs.struct_reservoir import StructReservoir
from darts.reservoirs.struct_reservoir_with_lgr import LGRPatch, StructReservoirWithLGR

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "models" / "lgr" / "lgr_comparison_output"

PARENT_NX = 9
PARENT_NY = 5
PARENT_NZ = 1
REFINE = (5, 5, 1)
DX_PARENT = 20.0
DY_PARENT = 20.0
DZ_PARENT = 10.0
DEPTH = 1000.0

LGR_SPECS = {
    "inj_lgr": (3, 3),
    "prod_lgr": (7, 3),
}
CASE_NAMES = ("lgr_normal", "lgr_steady")
PLOT_CASE_NAMES = ("fine", "coarse", *CASE_NAMES)
WELL_NAMES = ("I1", "P1")
RATE_PHASES = ("gas", "aqueous")
REPORT_STEPS = np.full(20, 0.5)


def coarse_permeability() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a deliberately heterogeneous parent-grid permeability field."""
    kx = np.array(
        [
            [80, 80, 90, 140, 220],
            [90, 70, 80, 130, 210],
            [110, 80, 70, 120, 190],
            [130, 100, 90, 140, 180],
            [180, 170, 160, 150, 170],
            [260, 230, 210, 190, 160],
            [340, 300, 260, 220, 180],
            [420, 360, 300, 240, 190],
            [500, 420, 340, 260, 200],
        ],
        dtype=float,
    )
    ky = np.array(
        [
            [60, 120, 220, 120, 70],
            [70, 140, 260, 140, 80],
            [80, 160, 320, 160, 90],
            [90, 180, 360, 180, 100],
            [100, 210, 410, 210, 110],
            [110, 190, 330, 190, 120],
            [120, 170, 270, 170, 130],
            [130, 150, 220, 150, 140],
            [140, 140, 180, 140, 150],
        ],
        dtype=float,
    )
    kz = 0.1 * kx
    return kx[:, :, None], ky[:, :, None], kz[:, :, None]


def fine_grid_property(parent_property: np.ndarray) -> np.ndarray:
    rx, ry, _ = REFINE
    return np.repeat(np.repeat(parent_property, rx, axis=0), ry, axis=1)


class FlowComparisonModel(DartsModel):
    def __init__(self, grid_kind: str, lgr_mode: str = "flow_based"):
        super().__init__()
        self.grid_kind = grid_kind
        self.lgr_mode = lgr_mode
        self.zero = 1e-8

        self.timer.node["initialization"].start()
        self.set_reservoir()
        self.set_physics()
        self.ts_control.dt_first = 1e-3
        self.ts_control.dt_min = 1e-15
        self.ts_control.dt_mult = 2
        self.ts_control.dt_max = 0.5
        self.ts_control.runtime = 10.0
        self.timer.node["initialization"].stop()

    def set_solver(self):
        if self.platform == "cpu":
            self.linear_solver.spec = SuperLUSolverSpec()
        super().set_solver()
        self.nonlinear_solver.spec.tolerance = 1e-3
        self.nonlinear_solver.spec.max_iterations = 12
        self.linear_solver.spec.tolerance = 1e-4
        self.linear_solver.spec.max_iterations = 80

    def set_reservoir(self):
        kx, ky, kz = coarse_permeability()
        if self.grid_kind in {"fine", "coarse"}:
            rx, ry, _ = REFINE
            refine_ratio = rx if self.grid_kind == "fine" else 1
            self.reservoir = StructReservoir(
                self.timer,
                nx=PARENT_NX * refine_ratio,
                ny=PARENT_NY * refine_ratio,
                nz=PARENT_NZ,
                dx=DX_PARENT / refine_ratio,
                dy=DY_PARENT / refine_ratio,
                dz=DZ_PARENT,
                permx=fine_grid_property(kx) if self.grid_kind == "fine" else kx,
                permy=fine_grid_property(ky) if self.grid_kind == "fine" else ky,
                permz=fine_grid_property(kz) if self.grid_kind == "fine" else kz,
                poro=0.3,
                depth=DEPTH,
                hcap=2200.0,
                rcond=120.0,
            )
            return

        parent = StructReservoir(
            self.timer,
            nx=PARENT_NX,
            ny=PARENT_NY,
            nz=PARENT_NZ,
            dx=DX_PARENT,
            dy=DY_PARENT,
            dz=DZ_PARENT,
            permx=kx,
            permy=ky,
            permz=kz,
            poro=0.3,
            depth=DEPTH,
            hcap=2200.0,
            rcond=120.0,
        )
        lgrs = [
            LGRPatch(name, (i, i), (j, j), (1, 1), REFINE)
            for name, (i, j) in LGR_SPECS.items()
        ]
        self.reservoir = StructReservoirWithLGR(
            self.timer,
            parent,
            lgrs,
            lgr_coarse_fine_tran_mode=self.lgr_mode,
        )

    def set_wells(self):
        for well_name, patch_name in (("I1", "inj_lgr"), ("P1", "prod_lgr")):
            self.reservoir.add_well(well_name)
            if self.grid_kind in {"fine", "coarse"}:
                self.reservoir.add_perforation(
                    well_name,
                    res_cell_idx=structured_well_cell(self.grid_kind, patch_name),
                    well_diameter=0.1524,
                )
            else:
                self.reservoir.add_perforation(
                    well_name,
                    lgr_name=patch_name,
                    lgr_cell_idx=(3, 3, 1),
                    well_diameter=0.1524,
                    well_indexD=None,
                )

    def set_physics(self):
        epsilon = 1e-9
        components = ["CO2", "C1", "H2O"]
        phases = ["gas", "aqueous"]
        molecular_weights = [44.01, 16.04, 18.015]

        property_container = PropertyContainer(
            phases_name=phases,
            components_name=components,
            Mw=molecular_weights,
            eps_z=epsilon,
            temperature=1.0,
        )
        property_container.flash_ev = ConstantK(
            len(components), [4.0, 2.0, 0.1], self.zero
        )
        property_container.density_ev = {
            "gas": DensityBasic(compr=1e-3, dens0=200.0),
            "aqueous": DensityBasic(compr=1e-5, dens0=600.0),
        }
        property_container.viscosity_ev = {
            "gas": ConstFunc(0.05),
            "aqueous": ConstFunc(0.5),
        }
        property_container.rel_perm_ev = {
            "gas": PhaseRelPerm("gas"),
            "aqueous": PhaseRelPerm("oil"),
        }

        composition_step = (1.0 - 3.0 * epsilon) / 199
        self.physics = PhysicsBase(
            components,
            phases,
            self.timer,
            state_spec=PhysicsBase.StateSpecification.P,
            axes_origin=[1.0, epsilon, epsilon],
            axes_step=[299.0 / 199, composition_step, composition_step],
            epsilon_z=epsilon,
            extrapolation_flag=True,
        )
        self.physics.add_property_region(property_container)

    def set_initial_conditions(self):
        input_distribution = {
            self.physics.vars[0]: 100.0,
            self.physics.vars[1]: 0.1,
            self.physics.vars[2]: 0.2,
        }
        self.physics.set_initial_conditions_from_array(
            mesh=self.reservoir.mesh,
            input_distribution=input_distribution,
        )

    def set_well_controls(self):
        injection_composition = [1.0 - 2.0 * self.zero, self.zero]
        for idx, well in enumerate(self.reservoir.wells):
            if idx == 0:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=True,
                    target=140.0,
                    inj_composition=injection_composition,
                )
            else:
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.BHP,
                    is_inj=False,
                    target=80.0,
                )


def structured_well_cell(grid_kind: str, patch_name: str) -> tuple[int, int, int]:
    parent_i, parent_j = LGR_SPECS[patch_name]
    if grid_kind == "coarse":
        return parent_i, parent_j, 1

    rx, ry, _ = REFINE
    fine_i = (parent_i - 1) * rx + rx // 2 + 1
    fine_j = (parent_j - 1) * ry + ry // 2 + 1
    return fine_i, fine_j, 1


def run_case(case_name: str, grid_kind: str, lgr_mode: str = "flow_based") -> dict:
    output_dir = OUTPUT_ROOT / case_name
    output_dir.mkdir(parents=True, exist_ok=True)
    redirect_darts_output(os.devnull)

    model = FlowComparisonModel(grid_kind=grid_kind, lgr_mode=lgr_mode)
    model.init(platform="cpu")
    model.set_output(output_folder=str(output_dir))
    reset_reservoir_vtk(case_name)
    write_reservoir_vtk(case_name, model, ith_step=0)

    for ith_step, dt in enumerate(REPORT_STEPS, start=1):
        model.run(
            float(dt),
            save_well_data=False,
            save_well_data_after_run=True,
            save_reservoir_data=False,
            verbose=False,
        )
        write_reservoir_vtk(case_name, model, ith_step=ith_step)

    well_time_data = model.output.store_well_time_data(
        phase_molar_rate=True,
        phase_mass_rate=False,
        phase_volumetric_rate=False,
        component_molar_rate=False,
        component_mass_rate=False,
        energy_rate=False,
        save_output_files=False,
    )
    return {
        "model": model,
        "well_time_data": pd.DataFrame(well_time_data),
    }


def reset_reservoir_vtk(case_name: str) -> None:
    vtk_dir = OUTPUT_ROOT / "vtk" / case_name
    if vtk_dir.exists():
        shutil.rmtree(vtk_dir)


def write_reservoir_vtk(
    case_name: str,
    model: FlowComparisonModel,
    ith_step: int,
) -> None:
    vtk_dir = OUTPUT_ROOT / "vtk" / case_name
    output_props = model.physics.vars + model.output.properties
    model.output.output_to_vtk(
        ith_step=ith_step,
        output_directory=str(vtk_dir),
        output_properties=output_props,
        engine=True,
    )


def write_well_timeseries_comparison(cases: dict[str, dict]) -> None:
    fine_well_df = cases["fine"]["well_time_data"]
    fine_time = fine_well_df["time"].to_numpy(dtype=float)
    long_rows = []

    for well_name, metric_name, column in comparison_columns():
        fine_values = fine_well_df[column].to_numpy(dtype=float)
        row_data = {
            "time": fine_time,
            "well": np.full_like(fine_time, well_name, dtype=object),
            "metric": np.full_like(fine_time, metric_name, dtype=object),
            "fine": fine_values,
        }
        for case_name in ("coarse", *CASE_NAMES):
            case_well_df = cases[case_name]["well_time_data"]
            case_values = interpolate_column_to_time(case_well_df, column, fine_time)
            row_data[case_name] = case_values

        long_rows.append(pd.DataFrame(row_data))

    plot_well_timeseries_comparison(pd.concat(long_rows, ignore_index=True))


def comparison_columns() -> list[tuple[str, str, str]]:
    columns = []
    for well_name in WELL_NAMES:
        columns.append((well_name, "BHP", f"well_{well_name}_BHP"))
        for phase in RATE_PHASES:
            metric_name = f"{phase}_phase_molar_rate_by_sum_perfs"
            column = f"well_{well_name}_molar_rate_{phase}_by_sum_perfs"
            columns.append((well_name, metric_name, column))
    return columns


def plot_well_timeseries_comparison(timeseries_df: pd.DataFrame) -> None:
    plot_dir = OUTPUT_ROOT / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    case_labels = {
        "fine": "fine grid",
        "coarse": "coarse grid",
        "lgr_normal": "LGR normal",
        "lgr_steady": "LGR steady flow-based",
    }
    colors = {
        "fine": "black",
        "coarse": "tab:orange",
        "lgr_normal": "tab:blue",
        "lgr_steady": "tab:green",
    }
    linestyles = {
        "fine": "-",
        "coarse": (0, (3, 1, 1, 1)),
        "lgr_normal": "--",
        "lgr_steady": "-.",
    }

    for well_name in WELL_NAMES:
        fig, axes = plt.subplots(3, 1, figsize=(8.5, 8.0), sharex=True)
        plot_specs = [
            ("BHP", "BHP [bar]"),
            ("gas_phase_molar_rate_by_sum_perfs", "gas molar rate"),
            ("aqueous_phase_molar_rate_by_sum_perfs", "aqueous molar rate"),
        ]
        for axis, (metric, ylabel) in zip(axes, plot_specs, strict=True):
            df = timeseries_df[
                (timeseries_df["well"] == well_name)
                & (timeseries_df["metric"] == metric)
            ]
            for case_name in PLOT_CASE_NAMES:
                axis.plot(
                    df["time"],
                    df[case_name],
                    label=case_labels[case_name],
                    color=colors[case_name],
                    linestyle=linestyles[case_name],
                    linewidth=1.8,
                )
            axis.set_ylabel(ylabel)
            axis.grid(True, linewidth=0.4, alpha=0.5)
        axes[-1].set_xlabel("time [days]")
        axes[0].legend(loc="best", fontsize=8)
        fig.suptitle(f"{well_name}: BHP and phase rates")
        fig.tight_layout()
        fig.savefig(plot_dir / f"{well_name}_bhp_phase_rates.png", dpi=180)
        plt.close(fig)


def interpolate_column_to_time(
    well_df: pd.DataFrame, column: str, target_time: np.ndarray
) -> np.ndarray:
    return np.interp(
        target_time,
        well_df["time"].to_numpy(dtype=float),
        well_df[column].to_numpy(dtype=float),
    )


def cleanup_non_plot_outputs() -> None:
    for path in OUTPUT_ROOT.iterdir():
        if path.name in {"plots", "vtk"}:
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    vtk_root = OUTPUT_ROOT / "vtk"
    if vtk_root.exists():
        shutil.rmtree(vtk_root)

    cases = {
        "fine": run_case("fine", "fine"),
        "coarse": run_case("coarse", "coarse"),
        "lgr_normal": run_case("lgr_normal", "lgr_steady", lgr_mode="normal"),
        "lgr_steady": run_case("lgr_steady", "lgr_steady"),
    }
    write_well_timeseries_comparison(cases)
    cleanup_non_plot_outputs()

    print(f"Plots written to {OUTPUT_ROOT / 'plots'}")
    print(f"Reservoir VTK files written to {OUTPUT_ROOT / 'vtk'}")


if __name__ == "__main__":
    main()
