"""Adapter for open-DARTS testbench models; ``model_dir`` is ``<testbench>/models/egg``, ``.../johansen``
or ``.../unisim`` (the CO2-WAG bed on the UNISIM-I-D geology).

Inputs are read in place from the testbench data store (``TESTBENCH_STORE``) and hashed once per
study; nothing is copied.
A realization is applied to the constructed model before ``init()``, so members rebuild the model.

Egg keys: ``realization`` (index of a supplied permeability field, 0 is the base field) and
``well_ij`` ({well: [i, j]}).
Johansen keys (41x41x5 sector around the injector): ``fault_mult``, ``pv_mult``, ``rate_kg_day``,
``bhp_max``, ``perm_mult``, ``well_ij`` ([i, j] of the injector in the indices of the full grid, 28
to 68; the data set has it at [48, 48]), and the per-cell arrays ``poro`` and ``permx`` (one value
per active cell in the order of ``geometry()``; ``permx`` also sets PERMY and, at a tenth, PERMZ).
``geometry()`` gives the sector's cell centroids, thickness, (i, j, k), the trends ``poro`` and
``log10_permx`` of the data set, the injector and the cell columns (``columns``: ``xy`` per column
and ``cell_column`` per cell), which a field family and a map operator use; ``run`` records the
pressure and CO2 saturation of every cell at each report time in ``model.states`` for such an
operator (an adapter of the application computes map quantities from them).
The Johansen injector BHP is capped at 90 % of the fracture pressure at its top perforation (464 bar
at the 3,032 m of the data set's well), the form of the US EPA Class VI rule, with an assumed
fracture gradient (the data set has none). ``bhp_max`` defaults to the cap and may only lower it.
Optimize candidates (``infeasible``) keep the injector at least 3 columns from every column next to a
fault face and from the edge of the sector (``well_ij`` 31 to 65).
UNISIM keys (CO2-WAG bed, testbench ``models/unisim/co2wag.py``; wells NA2 and NA3D inject, NA1A and
RJS19 produce, all on BHP control): ``realization`` (petrophysical image 0 to 499; 0, the default, is
the deterministic model), ``cycle_days`` (one water and one CO2 slug, default 365.25), ``wag_ratio``
(water time over CO2 time, default 1; 0 injects CO2 only, and then ``cycle_days`` has no effect),
``inj_bhp`` (default and at most 343.2 bar, the bed's cap against fracturing), ``prod_bhp`` (default
and at least 186.3 bar).
Observed quantities are the columns of the model's well table. Egg (wells of the deck): WBHP, WOPR,
WWPR, WWIR, WOPT, WWPT, WWIT. Johansen (well ``INJ``): ``bhp`` (bar), ``bhp_cap`` (the BHP limit of the
member, bar), ``co2_injected_kg`` (CO2 injected since time zero), ``injected_fraction`` (injected CO2 over
the target mass: within 1e-4 of 1 unless the BHP limit has throttled the injection),
``co2_mass_fault_columns_kg`` and
``pressure_max_increase_fault_columns_bar`` (CO2 mass added since time zero and largest pressure
build-up in the cell columns on either side of every fault face), ``plume_area_km2``,
``plume_max_distance_m``, ``pressure_max_bar``,
``co2_mass_kg`` (CO2 in place, with the initial trace) and the other keys of the model's
``plume_metrics``. UNISIM (well ``FIELD``, at each report time): ``co2_injected_t``,
``co2_produced_t``, ``co2_stored_t`` (injected minus produced), ``oil_produced_sm3``,
``oil_recovery``, ``water_produced_sm3``, ``water_injected_sm3``, ``sweep_efficiency`` and
``sweep_efficiency_oil_zone`` (pore volume in which the added CO2 fills at least 1 % at reservoir
density, over that of the reservoir and of the initial oil zone), ``storage_efficiency`` (volume of
the added CO2 over the pore volume), ``pressure_avg_bar``, ``producer_liquid_rate_max_m3_day`` (the
largest surface liquid rate of a producer averaged over a complete quarter, 91.3 days from time zero,
so far, 0 before the first one ends; the benchmark limit is 2,000) and ``co2_in_place_change_t`` (mass-balance check of
``co2_stored_t``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from workflows.adapter import SNAPSHOT_NAME, InputSnapshot, ModelAdapter
from workflows.journal import atomic_write_json, file_sha256
from workflows.spec import ObservationSpec


def johansen_cells(model) -> dict:
    """Active cells of a constructed Johansen sector from its grid arrays: global indices
    (``active``, the cell order of the model), 0-based ``i``, ``j``, ``k``, centre ``x``, ``y``,
    ``z`` [m] (depth) and thickness ``dz`` [m] from COORD and ZCORN."""
    nx, ny, nz = model.dims
    arrays = model.grid_arrays
    actnum = np.asarray(arrays.get("ACTNUM", np.ones(nx * ny * nz)), dtype=float)
    active = np.flatnonzero(actnum > 0)
    i, j, k = active % nx, (active // nx) % ny, active // (nx * ny)
    _, centre = model.column_geometry()  # (ny, nx, 2)
    zc = np.asarray(arrays["ZCORN"], dtype=float).reshape(2 * nz, 2 * ny, 2 * nx)
    corners = zc.reshape(
        nz, 2, ny, 2, nx, 2
    )  # (k, top/bottom, j, south/north, i, west/east)
    top = corners[:, 0].mean(axis=(2, 4)).reshape(-1)
    bottom = corners[:, 1].mean(axis=(2, 4)).reshape(-1)
    return {
        "active": active,
        "i": i,
        "j": j,
        "k": k,
        "x": centre[j, i, 0],
        "y": centre[j, i, 1],
        "z": 0.5 * (top + bottom)[active],
        "dz": (bottom - top)[active],
    }


# cells i 28 to 68, j 28 to 68, k 6 to 10 of the full grid
JOHANSEN_BOX = (28, 68, 28, 68, 6, 10)
# constructor arguments of the Johansen model that a realization may set
JOHANSEN_KNOBS = ("fault_mult", "pv_mult", "rate_kg_day", "bhp_max")
# ``files`` of the Johansen constructor, under the MatMoRA ``extracted`` folder of the store
JOHANSEN_FILES = {
    "grdecl": "NPD5/NPD5.grdecl",
    "poro": "NPD5/NPD5_Porosity.txt",
    "perm": "NPD5/NPD5_Permeability.txt",
    "faults": "NPD5/NPD5_Faults.txt",
    "well": "NPD5/NPD5_Well.txt",
    "pvt_co2": "PVT/PVT_CO2.txt",
    "pvt_water": "PVT/PVT_Water.txt",
    "kr_co2": "RelPerm/Original_RelPermCO2.txt",
    "kr_water": "RelPerm/Original_RelPermWater.txt",
}
# fracture-pressure gradient (bar/m) and the share of the fracture pressure that the injector BHP
# may reach
FRACTURE_GRADIENT, FRACTURE_SHARE = 0.17, 0.9
# realization keys per model folder
KEYS = {
    "egg": {"realization", "well_ij"},
    "johansen": {*JOHANSEN_KNOBS, "perm_mult", "well_ij", "poro", "permx"},
    "unisim": {"realization", "cycle_days", "wag_ratio", "inj_bhp", "prod_bhp"},
}
# seconds per member for estimates (Johansen: 10 years alone to the benchmark's 110 years with
# a member on every core; UNISIM: a few years of CO2-WAG)
MEMBER_SECONDS = {"egg": (5.0, 60.0), "johansen": (5.0, 90.0), "unisim": (150.0, 600.0)}
# UNISIM-I-D well limits [bar] (testbench co2wag.BHP_INJ_MAX, BHP_PROD_MIN) and its number of images
UNISIM_BHP, UNISIM_IMAGES = (343.2, 186.3), 500


class Adapter(ModelAdapter):
    """Testbench models through the classes of their own modules; the name of the model folder
    selects Egg, Johansen or the UNISIM CO2-WAG bed."""

    def cost_hint(self) -> tuple:
        return MEMBER_SECONDS.get(self.model_dir.name, (5.0, 60.0))

    def realization_keys(self) -> set | None:
        return set(KEYS.get(self.model_dir.name, ())) or None

    def inputs(self) -> dict:
        """Input files in the testbench store; makes tbkit and this model's modules importable."""
        for name in ("model", "reference", "main", "co2wag", "history", "validation"):
            sys.modules.pop(name, None)  # another testbench model may be loaded
        sys.path[:0] = [str(self.model_dir.parents[1]), str(self.model_dir)]
        from tbkit.data import ensure

        if self.model_dir.name == "egg":
            data = ensure(self.model_dir, "ensemble")
            folders = data["egg-eclipse-deck"], data["egg-perm-realizations"]
            return {p.name: p for folder in folders for p in sorted(folder.iterdir())}
        if self.model_dir.name == "unisim":
            return {k: Path(v) for k, v in ensure(self.model_dir, "d_co2wag").items()}
        root = Path(ensure(self.model_dir, "smoke")["johansen-fluid"])
        return {key: root / name for key, name in JOHANSEN_FILES.items()}

    def infeasible(self, realization: dict) -> str | None:
        """Johansen: an injector column off the sector or near a fault; UNISIM: a BHP beyond the
        well limits, a bad schedule or image."""
        r = realization
        if self.model_dir.name == "unisim":
            if r.get("inj_bhp", UNISIM_BHP[0]) > UNISIM_BHP[0]:
                return f"inj_bhp {r['inj_bhp']} is above the cap of {UNISIM_BHP[0]} bar"
            if r.get("prod_bhp", UNISIM_BHP[1]) < UNISIM_BHP[1]:
                return f"prod_bhp {r['prod_bhp']} is below the limit of {UNISIM_BHP[1]} bar"
            if r.get("prod_bhp", UNISIM_BHP[1]) >= r.get("inj_bhp", UNISIM_BHP[0]):
                return "prod_bhp is not below inj_bhp: the producers would inject"
            if r.get("cycle_days", 1.0) <= 0 or r.get("wag_ratio", 0.0) < 0:
                return "cycle_days must be positive and wag_ratio non-negative"
            image = r.get("realization", 0)
            whole = isinstance(image, int | float) and not isinstance(image, bool)
            if not (whole and float(image).is_integer() and 0 <= image < UNISIM_IMAGES):
                return f"realization {image!r} is not an image 0 to {UNISIM_IMAGES - 1}"
            return None
        if self.model_dir.name != "johansen" or "well_ij" not in r:
            return None
        ij = r["well_ij"]
        pair = isinstance(ij, list | tuple) and len(ij) == 2
        whole = pair and all(
            isinstance(v, int | float)
            and not isinstance(v, bool)
            and float(v).is_integer()
            for v in ij
        )
        if not whole:
            return f"well_ij {ij!r} is not [i, j]"
        ij = [int(v) for v in ij]
        i0, i1, j0, j1 = JOHANSEN_BOX[:4]
        if not (i0 + 3 <= ij[0] <= i1 - 3 and j0 + 3 <= ij[1] <= j1 - 3):
            return f"well_ij {ij} is less than 3 columns from the edge of the sector"
        if not hasattr(self, "_fault_columns"):
            faults = self.inputs()["faults"]  # puts the model's module on the path
            from model import read_fault_records

            self._fault_columns = set()
            for records in read_fault_records(faults).values():
                for f in records:
                    di, dj = (1, 0) if f.face.startswith("X") else (0, 1)
                    di, dj = (-di, -dj) if f.face.endswith("-") else (di, dj)
                    for a in range(f.i1, f.i2 + 1):
                        for b in range(f.j1, f.j2 + 1):
                            self._fault_columns |= {(a, b), (a + di, b + dj)}
        near = [
            c
            for c in self._fault_columns
            if max(abs(c[0] - ij[0]), abs(c[1] - ij[1])) < 3
        ]
        if near:
            return f"well_ij {ij} is less than 3 columns from the fault column {list(min(near))}"
        return None

    def geometry(self, snapshot: InputSnapshot) -> dict | None:
        """Johansen: cells of the sector (cached as ``geometry.json`` next to the snapshot);
        ``None`` for the other models."""
        if self.model_dir.name != "johansen":
            return None
        cache = Path(snapshot.root) / "geometry.json"
        if cache.exists():
            with open(cache, encoding="utf-8") as handle:
                return json.load(handle)
        files = self.inputs()
        from model import Johansen

        model = Johansen(files, box=JOHANSEN_BOX)  # constructed, not initialized
        cells = johansen_cells(model)
        i, j = cells["i"], cells["j"]
        column = j * model.dims[0] + i
        _, centre = model.column_geometry()
        xy = centre.reshape(-1, 2)
        wi, wj = model.well_ijk[0][0] - 1, model.well_ijk[0][1] - 1
        perforated = (i == wi) & (j == wj)
        perm = np.asarray(model.grid_arrays["PERMX"], dtype=float)[cells["active"]]
        geometry = {
            "n_cells": int(cells["active"].size),
            "centroids": np.column_stack([cells["x"], cells["y"], cells["z"]]).tolist(),
            "dz": cells["dz"].tolist(),
            "ijk": np.column_stack([i, j, cells["k"]]).tolist(),
            "trends": {
                "poro": np.asarray(model.grid_arrays["PORO"], dtype=float)[
                    cells["active"]
                ].tolist(),
                "log10_permx": np.log10(np.maximum(perm, 1e-3)).tolist(),
            },
            "wells": {
                "INJ": {
                    "xyz": [
                        float(centre[wj, wi, 0]),
                        float(centre[wj, wi, 1]),
                        float(cells["z"][perforated].mean()),
                    ],
                    "ij": [  # in the indices of the full grid, as ``well_ij``
                        int(model.well_ijk[0][0] + model.origin[0] - 1),
                        int(model.well_ijk[0][1] + model.origin[1] - 1),
                    ],
                }
            },
            "columns": {"xy": xy.tolist(), "cell_column": column.tolist()},
            "dims": list(model.dims),
        }
        atomic_write_json(cache, geometry)
        return geometry

    def snapshot(self, snapshot_dir: str | Path) -> InputSnapshot:
        """Hash the store files under their logical names, independent of the store's path."""
        hashes = {k: file_sha256(p) for k, p in self.inputs().items() if p.is_file()}
        snapshot = InputSnapshot(root=str(Path(snapshot_dir).resolve()), files=hashes)
        Path(snapshot.root).mkdir(parents=True, exist_ok=True)
        atomic_write_json(Path(snapshot.root) / SNAPSHOT_NAME, snapshot.to_dict())
        return snapshot

    def stage(self, snapshot, workdir, mode="symlink") -> dict:
        """Members read the store in place: nothing is copied or linked."""
        return {"workdir": Path(workdir).resolve()}

    def build(self, paths: dict, realization: dict):
        """Construct the model, apply the realization and initialize on the member's platform."""
        from darts.engines import redirect_darts_output

        files, r = self.inputs(), realization
        if unknown := set(r) - KEYS[self.model_dir.name]:
            raise KeyError(f"unknown realization keys {sorted(unknown)}")
        redirect_darts_output(str(Path(paths["workdir"]) / "darts.log"))
        if self.model_dir.name == "egg":
            from model import Model

            deck, index = str(files["Egg_Model_ECL.DATA"]), int(r.get("realization", 0))
            perm_file = str(files[f"PERM{index}_ECL.INC"]) if index else None
            model = Model(deck_file=deck, perm_file=perm_file)
            for well, ij in r.get("well_ij", {}).items():
                model.schedule.wells[well].head_ij = (int(ij[0]), int(ij[1]))
        elif self.model_dir.name == "unisim":
            from co2wag import Co2WagModel
            from main import history_case

            # the deck and the image are extracted into the member folder and removed after reading
            image = int(r.get("realization", 0))
            deck = history_case("I-D", files, Path(paths["workdir"]), 1461.0, image)[0]
            bhp = (r.get("inj_bhp", UNISIM_BHP[0]), r.get("prod_bhp", UNISIM_BHP[1]))
            model = Co2WagModel(
                deck,
                bhp=bhp,
                cycle_days=r.get("cycle_days", 365.25),
                wag_ratio=r.get("wag_ratio", 1.0),
            )
        else:
            from model import Johansen

            knobs = {k: r[k] for k in JOHANSEN_KNOBS if k in r}
            model = Johansen(files, box=JOHANSEN_BOX, **knobs)
            arrays, mult = model.reservoir.arrays, r.get("perm_mult", 1.0)
            if (
                "poro" in r or "permx" in r
            ):  # per active cell, in the order of geometry()
                active = johansen_cells(model)["active"]
                for key, names in (("poro", ("PORO",)), ("permx", ("PERMX", "PERMY"))):
                    if key not in r:
                        continue
                    values = np.asarray(r[key], dtype=float)
                    if values.shape != active.shape:
                        raise ValueError(
                            f"{key}: {values.size} values for {active.size} active cells"
                        )
                    for name in names:
                        arrays[name] = np.array(arrays[name], dtype=float)
                        arrays[name][active] = values
                if "permx" in r:
                    arrays["PERMZ"] = 0.1 * np.array(arrays["PERMX"], dtype=float)
                model.check_cell_order = active
            for key in ("PERMX", "PERMY", "PERMZ"):
                arrays[key] = mult * arrays[key]
            if "well_ij" in r:  # column in the indices of the full grid
                i = int(r["well_ij"][0]) - model.origin[0] + 1
                j = int(r["well_ij"][1]) - model.origin[1] + 1
                model.well_ijk = [(i, j, k) for _, _, k in model.well_ijk]
        model.init(platform=os.environ.get("WORKFLOWS_PLATFORM", "cpu"))
        if getattr(model, "check_cell_order", None) is not None and not np.array_equal(
            model.local_to_global(), model.check_cell_order
        ):
            raise RuntimeError("the active cells are not in the order of geometry()")
        if self.model_dir.name == "johansen":  # the well head is the top perforation
            depth = model.reservoir.get_well("INJ").well_head_depth
            cap = FRACTURE_SHARE * FRACTURE_GRADIENT * depth
            if r.get("bhp_max", cap) > cap:
                raise ValueError(
                    f"bhp_max {r['bhp_max']} bar is above the cap {cap:.1f} bar"
                )
            model.bhp_max = r.get("bhp_max", cap)
            model.set_injection(model.rate_kg_day)
        output = str(Path(paths["workdir"]) / "output")
        model.set_output(output_folder=output, save_initial=False)
        return model

    def run(self, model, report_times) -> None:
        """Run to each report time; Johansen rows (BHP, ``plume_metrics``) and UNISIM rows
        (``field_metrics``) come from the state."""
        model.rows, model.states, current = [], [], 0.0
        if self.model_dir.name == "johansen":  # the initial state holds a trace of CO2
            initial = model.plume_metrics()
        for target in report_times:
            if (
                self.model_dir.name == "unisim"
            ):  # the WAG schedule switches streams in between
                model.advance(float(target))
                metrics = model.field_metrics()
                model.rows.append(
                    {"time_days": float(target), "well": "FIELD", **metrics}
                )
                current = float(target)
                continue
            model.run(float(target) - current, verbose=False, save_reservoir_data=False)
            current = float(target)
            if self.model_dir.name == "johansen":
                row = {
                    "time_days": current,
                    "well": "INJ",
                    "bhp": model.bhp(),
                    "bhp_cap": model.bhp_max,
                }
                row.update(model.plume_metrics())
                row["co2_injected_kg"] = row["co2_mass_kg"] - initial["co2_mass_kg"]
                row["injected_fraction"] = row["co2_injected_kg"] / (
                    model.rate_kg_day * current
                )
                row["co2_mass_fault_columns_kg"] -= initial["co2_mass_fault_columns_kg"]
                model.rows.append(row)
                p, _, sg, _, _ = model.reservoir_state()
                model.states.append(
                    {
                        "time": current,
                        "p": p.astype(np.float32),
                        "sg": sg.astype(np.float32),
                    }
                )

    def observe(self, model, observation: ObservationSpec | None) -> dict:
        """Well-table columns at the report times (Egg: ``tbkit.report``, the others: ``run``)."""
        if observation is None:
            return {"time": [], "values": {}}
        if observation.maps:
            raise RuntimeError(
                "map quantities need an adapter that computes them from the states "
                "(the application's adapters, e.g. clrm.adapters.johansen4d)"
            )
        import pandas as pd

        if self.model_dir.name == "egg":
            from reference import simulated_vectors
            from tbkit.report import well_table

            table = simulated_vectors(well_table(model))
        else:
            table = pd.DataFrame(model.rows)
        report = np.asarray(observation.report_times, dtype=float)
        values = {}
        for well in observation.wells:
            rows = table[table["well"] == well]
            for quantity in observation.quantities:
                series = np.interp(report, rows["time_days"], rows[quantity])
                if not np.all(np.isfinite(series)):
                    raise RuntimeError(f"non-finite {well}:{quantity}")
                values[f"{well}:{quantity}"] = series.tolist()
        return {"time": report.tolist(), "values": values}
