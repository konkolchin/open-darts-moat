"""Adapter for open-DARTS testbench models; ``model_dir`` is ``<testbench>/models/egg`` or ``.../johansen``.

Inputs are read in place from the testbench data store (``TESTBENCH_STORE``) and hashed once per
study; nothing is copied.
A realization is applied to the constructed model before ``init()``, so members rebuild the model.

Egg keys: ``realization`` (index of a supplied permeability field, 0 is the base field) and
``well_ij`` ({well: [i, j]}).
Johansen keys (41x41x5 sector around the injector): ``fault_mult``, ``pv_mult``, ``rate_kg_day``,
``bhp_max``, ``perm_mult``, ``well_ij`` ([i, j] of the injector in the indices of the full grid, 28
to 68; the data set has it at [48, 48]).
The Johansen injector BHP is capped at 90 % of the fracture pressure at its top perforation (464 bar
at the 3,032 m of the data set's well), the form of the US EPA Class VI rule, with an assumed
fracture gradient (the data set has none). ``bhp_max`` defaults to the cap and may only lower it.
Observed quantities are the columns of the model's well table. Egg (wells of the deck): WBHP, WOPR,
WWPR, WWIR, WOPT, WWPT, WWIT. Johansen (well ``INJ``): ``bhp`` (bar), ``co2_mass_kg``,
``injected_fraction`` (injected CO2 over the target mass: within 1e-6 of 1 unless the BHP limit has
throttled the injection), ``plume_area_km2``, ``plume_max_distance_m``, ``pressure_max_bar`` and the other
keys of the model's ``plume_metrics``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from workflows.adapter import SNAPSHOT_NAME, InputSnapshot, ModelAdapter
from workflows.journal import atomic_write_json, file_sha256
from workflows.spec import ObservationSpec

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
    "johansen": {*JOHANSEN_KNOBS, "perm_mult", "well_ij"},
}


class Adapter(ModelAdapter):
    """Testbench models through the classes of their own ``model.py``; the name of the model
    folder selects Egg or Johansen."""

    member_seconds = (5.0, 60.0)

    def realization_keys(self) -> set | None:
        return set(KEYS.get(self.model_dir.name, ())) or None

    def inputs(self) -> dict:
        """Input files in the testbench store; makes tbkit and this model's modules importable."""
        for name in ("model", "reference"):  # another testbench model may be loaded
            sys.modules.pop(name, None)
        sys.path[:0] = [str(self.model_dir.parents[1]), str(self.model_dir)]
        from tbkit.data import ensure

        if self.model_dir.name == "egg":
            data = ensure(self.model_dir, "ensemble")
            folders = data["egg-eclipse-deck"], data["egg-perm-realizations"]
            return {p.name: p for folder in folders for p in sorted(folder.iterdir())}
        root = Path(ensure(self.model_dir, "smoke")["johansen-fluid"])
        return {key: root / name for key, name in JOHANSEN_FILES.items()}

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
        else:
            from model import Johansen

            knobs = {k: r[k] for k in JOHANSEN_KNOBS if k in r}
            model = Johansen(files, box=JOHANSEN_BOX, **knobs)
            arrays, mult = model.reservoir.arrays, r.get("perm_mult", 1.0)
            for key in ("PERMX", "PERMY", "PERMZ"):
                arrays[key] = mult * arrays[key]
            if "well_ij" in r:  # column in the indices of the full grid
                i = int(r["well_ij"][0]) - model.origin[0] + 1
                j = int(r["well_ij"][1]) - model.origin[1] + 1
                model.well_ijk = [(i, j, k) for _, _, k in model.well_ijk]
        model.init(platform=os.environ.get("WORKFLOWS_PLATFORM", "cpu"))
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
        """Run to each report time; Johansen rows (BHP, ``plume_metrics``) come from the state."""
        model.rows, current = [], 0.0
        if self.model_dir.name == "johansen":  # the initial state holds a trace of CO2
            initial = model.plume_metrics()["co2_mass_kg"]
        for target in report_times:
            model.run(float(target) - current, verbose=False, save_reservoir_data=False)
            current = float(target)
            if self.model_dir.name == "johansen":
                row = {"time_days": current, "well": "INJ", "bhp": model.bhp()}
                row.update(model.plume_metrics())
                injected = row["co2_mass_kg"] - initial
                row["injected_fraction"] = injected / (model.rate_kg_day * current)
                model.rows.append(row)

    def observe(self, model, observation: ObservationSpec | None) -> dict:
        """Well-table columns at the report times (Egg: ``tbkit.report``, Johansen: ``run``)."""
        if observation is None:
            return {"time": [], "values": {}}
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
