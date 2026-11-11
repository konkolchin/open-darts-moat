import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import h5py


def _save(fig, folder: Path, name: str, *, tight: bool = False):
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight" if tight else None)
    plt.close(fig)


def _selected_reports(days: np.ndarray) -> np.ndarray:
    targets = [0, 1, 30, 365, 5 * 365, 10 * 365, days[-1]]
    return np.unique([int(np.abs(days - min(target, days[-1])).argmin()) for target in targets])


def _read_states(path: Path):
    with h5py.File(path, "r") as saved:
        dynamic = saved["dynamic"]
        names = [name.decode() if isinstance(name, bytes) else name
                 for name in dynamic["variable_names"][:]]
        states = dynamic["X"][:, :, [names.index("pressure"), names.index("temperature")]]
        centers = saved["static/cell_centers"][:] if "static/cell_centers" in saved else None
        return dynamic["time"][:], dynamic["cell_id"][:], states, centers


def _read_vtk_geometry(output_folder: Path, n_segments: int, n_radial: int) -> dict:
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkIOXML import vtkXMLPolyDataReader, vtkXMLUnstructuredGridReader

    well_files = list((output_folder / "vtp_files").glob("solution_well_*_ts0.vtp"))
    reservoir_file = output_folder / "vtk_files/solution_ts0.vtu"
    if len(well_files) != 1 or not reservoir_file.is_file():
        raise FileNotFoundError("Plotting needs the initial well VTP and reservoir VTU outputs")
    reader = vtkXMLPolyDataReader()
    reader.SetFileName(str(well_files[0]))
    reader.Update()
    well = reader.GetOutput()
    if well.GetNumberOfPoints() != n_segments + 1 or well.GetNumberOfCells() != n_segments:
        raise ValueError("Initial VTP trajectory does not match the HDF5 well")
    vtk_nodes = vtk_to_numpy(well.GetPoints().GetData()).copy()
    initial_states = np.column_stack([
        vtk_to_numpy(well.GetCellData().GetArray(name))
        for name in ("pressure", "temperature")
    ])
    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(reservoir_file))
    reader.Update()
    reservoir = reader.GetOutput()
    # The swept radial writer stores radial faces consecutively at each trajectory node.
    points = vtk_to_numpy(reservoir.GetPoints().GetData())[:n_radial + 1]
    offsets = points - vtk_nodes[0]
    radial_faces = np.linalg.norm(offsets, axis=1)
    tangent = vtk_nodes[1] - vtk_nodes[0]
    tangent /= np.linalg.norm(tangent)
    if np.any(np.diff(radial_faces) <= 0) or not np.allclose(offsets @ tangent, 0, atol=1e-6):
        raise ValueError("Unexpected radial-face ordering in the initial VTU geometry")
    xyz_nodes = vtk_nodes.copy()
    xyz_nodes[:, 2] *= -1.0
    return {"xyz_nodes": xyz_nodes, "radial_faces_m": radial_faces,
            "initial_well_states": initial_states}


def _load_plot_data(source) -> tuple[Path, dict]:
    """
    Read state histories from HDF5 and geometry from the supplied model.
    """
    from_model = not isinstance(source, (str, Path))
    if from_model:
        model = source
        folder = Path(model.output_folder) / "analysis"
    else:
        folder = Path(source)
        if (folder / "well_data.h5").is_file():
            folder = folder / "analysis"
    data = {}
    report_days, reservoir_ids, reservoir_states, centers = _read_states(
        folder.parent / "reservoir_solution.h5"
    )
    times, well_ids, well_states, _ = _read_states(folder.parent / "well_data.h5")
    physical_well_ids = np.setdiff1d(well_ids, reservoir_ids)
    n_segments = len(physical_well_ids)
    if n_segments < 2:
        raise ValueError("Expected a saved DFM well with at least two segments")
    n_radial, remainder = divmod(len(reservoir_ids), n_segments)
    if remainder:
        raise ValueError("Plotting geometry does not match the HDF5 reservoir grid")
    if from_model:
        geometry = model.well_geometry
        if geometry.num_segments != n_segments:
            raise ValueError("Model segment count does not match the saved HDF5 well")
        dr = model.completion.radial_cell_sizes
        pipe = model.wells[model.well_name]
        data.update(
            md_faces_m=np.r_[0.0, np.cumsum(geometry.segment_lengths)],
            xyz_nodes=np.asarray(geometry.xyz_nodes),
            radial_faces_m=np.r_[geometry.pipe_IR, geometry.pipe_IR + np.cumsum(dr)],
            initial_well_states=np.asarray(
                pipe.initial_conditions.initial_conditions_vector
            ).reshape(n_segments, model.physics.n_vars),
        )
    else:
        data.update(_read_vtk_geometry(folder.parent, n_segments, n_radial))
        survey = np.genfromtxt(Path(__file__).with_name("u_shaped_trajectory.txt"), names=True)
        if np.any(np.diff(survey["MD"]) <= 0):
            raise ValueError("Survey measured depths must be strictly increasing")
        # PETREL_PipeGeometry divides this survey into equal measured-depth segments.
        face_md = np.linspace(survey["MD"][0], survey["MD"][-1], n_segments + 1)
        survey_nodes = np.column_stack([
            np.interp(face_md, survey["MD"], survey[name]) for name in ("X", "Y", "Z")
        ])
        survey_nodes -= survey_nodes[0].copy()
        if not np.allclose(data["xyz_nodes"], survey_nodes, rtol=0, atol=1e-7):
            raise ValueError("Current trajectory survey does not match the saved VTP")
        data["md_faces_m"] = face_md - face_md[0]
    if len(data["radial_faces_m"]) != n_radial + 1:
        raise ValueError("Current radial geometry does not match the saved HDF5 grid")
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected nonempty, strictly increasing saved well-state times")
    order = np.argsort(reservoir_ids)
    if not np.array_equal(reservoir_ids[order], np.arange(len(reservoir_ids))):
        raise ValueError("Expected the complete trajectory-following reservoir grid")
    reservoir_states = reservoir_states[:, order]
    centers = centers[order].reshape(n_segments, n_radial, 3)[:, 0]
    expected_centers = 0.5 * (data["xyz_nodes"][:-1] + data["xyz_nodes"][1:])
    if not np.allclose(centers, expected_centers, rtol=0, atol=1e-7):
        raise ValueError("Plotting trajectory does not match the saved HDF5 cell centers")
    positions = {int(cell): index for index, cell in enumerate(well_ids)}
    well_states = well_states[:, [positions[int(cell)] for cell in physical_well_ids]]
    if not len(report_days) or report_days[0] != 0:
        raise ValueError("Initial reservoir temperatures are required for cooling plots")
    initial_states = data["initial_well_states"]
    profiles = []
    for time in report_days:
        if time == 0:
            profiles.append(initial_states)
        else:
            index = int(np.abs(times - time).argmin())
            if not np.isclose(times[index], time, rtol=0, atol=1e-9):
                raise ValueError(f"No accepted well state matches reservoir report at day {time}")
            profiles.append(well_states[index])
    inlet_pressure = well_states[:, 0, 0]
    outlet_pressure = well_states[:, -1, 0]
    data.update(
        columns=np.asarray(["time_days", "inlet_temperature_C", "outlet_temperature_C",
                            "inlet_pressure_bar", "outlet_boundary_pressure_bar",
                            "pressure_difference_bar"]),
        history=np.column_stack([times, well_states[:, 0, 1] - 273.15,
                                 well_states[:, -2, 1] - 273.15, inlet_pressure,
                                 outlet_pressure, inlet_pressure - outlet_pressure]),
        report_days=report_days, well_states=np.asarray(profiles),
        formation_temperature_K=reservoir_states[:, :, 1].reshape(
            len(report_days), n_segments, n_radial
        ),
        measured_depth_m=0.5 * (data["md_faces_m"][:-1] + data["md_faces_m"][1:]),
        radial_centers_m=0.5 * (data["radial_faces_m"][:-1] + data["radial_faces_m"][1:]),
        depth_m=centers[:, 2],
    )
    folder.mkdir(parents=True, exist_ok=True)
    return folder, data


def plot_results(source):
    """
    Create temperature, pressure, well-profile, and cooling figures.

    :param source: Completed model instance or a saved simulation output directory.
    """
    folder, data = _load_plot_data(source)
    history = dict(zip(data["columns"], data["history"].T))
    if not history or not len(history["time_days"]):
        raise ValueError("No accepted timesteps are available for plotting")
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    for startup in (False, True):
        time = history["time_days"]
        mask = time <= 1 if startup else np.ones(len(time), dtype=bool)
        x = time[mask] * 24 if startup else time[mask] / 365
        label = "Time [hours]" if startup else "Time [years]"
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        for key, name in (("inlet_temperature_C", "Injection"), ("outlet_temperature_C", "Production")):
            axes[0].plot(x, history[key][mask], label=name)
        axes[0].set_ylabel("Fluid temperature [°C]")
        axes[0].legend()
        for key, name in (("inlet_pressure_bar", "Injection"),
                          ("outlet_boundary_pressure_bar", "Outlet boundary")):
            axes[1].plot(x, history[key][mask], label=name)
        axes[1].set_ylabel("Pressure [bar]")
        axes[1].legend()
        axes[2].plot(x, history["pressure_difference_bar"][mask])
        axes[2].set_ylabel("Inlet − outlet boundary pressure [bar]")
        for axis in axes.flat:
            axis.set_xlabel(label)
            if startup:
                axis.set_xscale("log")
        fig.suptitle("Wellhead time series during startup" if startup else "Wellhead time series")
        _save(fig, folder, "wellhead_time_series_startup" if startup else "wellhead_time_series")

    days = data["report_days"]
    selected = _selected_reports(days)
    md = data["measured_depth_m"]
    states = data["well_states"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for index in selected:
        label = f"{days[index] / 365:.3g} years" if days[index] >= 365 else f"{days[index]:.3g} days"
        axes[0].plot(md[:-1], states[index, :-1, 1] - 273.15, label=label)
        axes[1].plot(md[:-1], states[index, :-1, 0], label=label)
        axes[2].plot(md[1:-1], states[index, 1:-1, 1] - states[0, 1:-1, 1], label=label)
    axes[0].set_ylabel("Water temperature [°C]")
    axes[1].set_ylabel("Pressure [bar]")
    axes[2].set_ylabel("Water temperature change from initial [K]")
    for axis in axes.flat:
        axis.set_xlabel("Measured depth [m]")
    axes[0].legend(fontsize=8)
    fig.suptitle("Well profiles (artificial outlet cell excluded)")
    _save(fig, folder, "well_profiles")

    temperature = data["formation_temperature_K"]
    locations = [len(md) // 4, int(data["depth_m"].argmax()), 3 * len(md) // 4]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for axis, location in zip(axes, locations):
        for index in selected:
            axis.semilogx(data["radial_centers_m"], temperature[index, location] - 273.15,
                          label=f"{days[index] / 365:.3g} years")
        axis.set(xlabel="Radius from well axis [m]", ylabel="Temperature [°C]",
                 title=f"MD {md[location]:.0f} m; depth {data['depth_m'][location]:.0f} m")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Completion and formation temperatures; outer boundary held at initial temperature")
    _save(fig, folder, "radial_temp_profiles")

    cooling_indices = np.unique([int(np.abs(days - min(year * 365, days[-1])).argmin())
                                 for year in (1, 5, 20)])
    fig, axes = plt.subplots(1, len(cooling_indices), figsize=(5 * len(cooling_indices), 5),
                             squeeze=False, layout="constrained")
    drawdown = temperature[0] - temperature
    limit = max(float(np.abs(drawdown[cooling_indices]).max()), 0.01)
    for axis, index in zip(axes.flat, cooling_indices):
        image = axis.pcolormesh(data["md_faces_m"], data["radial_faces_m"], drawdown[index].T,
                                cmap="RdBu", vmin=-limit, vmax=limit, rasterized=True)
        axis.set(yscale="log", xlabel="Measured depth [m]", ylabel="Radius [m]",
                 title=f"{days[index] / 365:.3g} years")
        fig.colorbar(image, ax=axis, label="Cooling from initial [K]")
    fig.suptitle("Thermal drawdown around the well")
    _save(fig, folder, "formation_cooling")

    fig, axis = plt.subplots(figsize=(5, 7), layout="constrained")
    xyz = data["xyz_nodes"]
    axis.plot(xyz[:, 0], xyz[:, 2], color="0.7", label="Trajectory")
    centers = 0.5 * (xyz[:-1] + xyz[1:])
    image = axis.scatter(centers[:-1, 0], centers[:-1, 2], c=states[-1, :-1, 1] - 273.15,
                         cmap="plasma", s=25)
    axis.invert_yaxis()
    axis.set(xlabel="X [m]", ylabel="Depth [m]", title="Final well temperature\nalong the trajectory")
    axis.set_aspect("equal", adjustable="box")
    fig.colorbar(image, ax=axis, label="Water temperature [°C]")
    _save(fig, folder, "final_well_temp_profile", tight=True)
    print(f"Analysis figures saved in {folder.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot U-well data recorded during simulation")
    parser.add_argument("folder", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "output" / "analysis")
    plot_results(parser.parse_args().folder)
