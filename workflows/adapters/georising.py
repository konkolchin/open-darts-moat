"""Adapter for the geothermal doublet ``models/GeoRising`` (60x60x3 cells of 30 m, single-phase water).

Realization keys: ``realization`` (index 1 to 100 of an Egg permeability field in the testbench
store ``TESTBENCH_STORE``, first three layers, with permy = permx and permz = 0.1 permx as in the
model; 0 keeps the model's field, which is field 1 mirrored in j), ``spacing_m`` (600 to 1,200 m,
default 960) and ``azimuth_deg`` (default 0) of the doublet, ``wells`` ({"INJ": [i, j], "PRD":
[i, j]}; in place of the two geometry keys; no parameter family sets it), ``rate`` (m3/day, both
wells) and ``inj_temp`` (K).
The injector and producer sit ``spacing_m`` apart on a line through cell (30, 30) at
``azimuth_deg`` from the j axis, which is the channel direction of the Egg fields: 0 places the
wells along the channels, 90 across them. Wells go to the nearest cells and stay at least 285 m
from the grid edges. The defaults give the model's wells, INJ (30, 14) and PRD (30, 46).
The Egg fields are read from the store and are not part of the input hash. Observed quantities of
the wells INJ and PRD: ``BHP`` (bar) and ``BHT`` (K).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from workflows.adapter import ModelAdapter
from workflows.spec import ObservationSpec

# permeability fields of the Egg data set in the testbench store
EGG_FIELDS = "raw/egg/*/extracted/*/Permeability_Realizations/PERM{}_ECL.INC"
# realization keys
KEYS = {"realization", "spacing_m", "azimuth_deg", "wells", "rate", "inj_temp"}
# centre cell of the doublet and the bounds of the well spacing (m) on the 30 m cells
CENTRE, SPACING_M = np.array([30, 30]), (600.0, 1200.0)


def well_cells(r: dict) -> dict:
    """Cells (i, j) of INJ and PRD of realization ``r``: the producer half the spacing from
    ``CENTRE`` at ``azimuth_deg`` from the j axis, the injector opposite."""
    spacing, angle = r.get("spacing_m", 960.0), np.radians(r.get("azimuth_deg", 0.0))
    if "wells" in r and ("spacing_m" in r or "azimuth_deg" in r):
        raise KeyError("wells replaces spacing_m and azimuth_deg; set one or the other")
    if not SPACING_M[0] <= spacing <= SPACING_M[1]:
        raise ValueError(f"spacing_m {spacing} is outside {SPACING_M}")
    half = 0.5 * spacing / 30.0 * np.array([np.sin(angle), np.cos(angle)])
    cells = {"INJ": np.rint(CENTRE - half), "PRD": np.rint(CENTRE + half)}
    return {**cells, **r.get("wells", {})}


def doublet(model_dir: Path, r: dict):
    """The GeoRising model with the permeability, wells and controls of realization ``r``."""
    sys.modules.pop("model", None)  # another adapter's model may be loaded
    sys.path.insert(0, str(model_dir))
    from model import Model

    from darts.engines import well_control_iface
    from darts.tools.keyword_file_tools import load_single_keyword

    class Doublet(Model):
        def set_reservoir(self):
            """Permeability: Egg field ``realization`` in place of the model's own (0 keeps it)."""
            super().set_reservoir()
            if index := int(r.get("realization", 0)):
                store = Path(os.environ["TESTBENCH_STORE"])
                files = {p.name: p for p in store.glob(EGG_FIELDS.format("*"))}
                file = str(files[f"PERM{index}_ECL.INC"])
                dims = (self.reservoir.nx, self.reservoir.ny, self.reservoir.nz)
                perm = load_single_keyword(file, "PERMX")[: np.prod(dims)]
                perm, data = perm.reshape(dims, order="F"), self.reservoir.global_data
                data["permx"], data["permy"], data["permz"] = perm, perm, 0.1 * perm

        def set_wells(self):
            """Injector and producer of the member, perforated in layers 2 and 3."""
            for name, (i, j) in well_cells(r).items():
                self.reservoir.add_well(name)
                for k in (2, 3):
                    cell = (int(i), int(j), k)
                    self.reservoir.add_perforation(
                        name, res_cell_idx=cell, well_diameter=0.32, ms_epm=True
                    )

        def set_well_controls(self):
            """Both wells on the same volumetric rate; the injector at ``inj_temp``."""
            for well in self.reservoir.wells:  # the producer ignores the temperature
                self.physics.set_well_controls(
                    wctrl=well.control,
                    control_type=well_control_iface.VOLUMETRIC_RATE,
                    is_inj=well.name == "INJ",
                    target=r.get("rate", 8000.0),
                    phase_name="L",
                    inj_composition=[],
                    inj_temp=r.get("inj_temp", 300.0),
                )

    return Doublet("PT")


class Adapter(ModelAdapter):
    """The doublet through a subclass of the model's own class; the model files are snapshotted
    and each member imports its staged copy."""

    input_patterns = ("model.py", "permXVanEssen.in")
    member_seconds = (2.0, 10.0)

    def realization_keys(self) -> set:
        return set(KEYS)

    def build(self, paths: dict, realization: dict):
        """Construct the member's model from the staged inputs and initialize on its platform."""
        wells = set(realization.get("wells", {})) - {"INJ", "PRD"}
        if unknown := set(realization) - KEYS | wells:
            raise KeyError(f"unknown realization keys {sorted(unknown)}")
        cwd = os.getcwd()
        # the model reads its base permeability by a relative path
        os.chdir(paths["inputs"])
        try:
            model = doublet(paths["inputs"], realization)
            model.init(platform=os.environ.get("WORKFLOWS_PLATFORM", "cpu"))
        finally:
            os.chdir(cwd)
        output = str(Path(paths["workdir"]) / "output")
        model.set_output(output_folder=output, save_initial=False)
        return model

    def observe(self, model, observation: ObservationSpec) -> dict:
        """Columns ``well_<well>_<quantity>`` of the well time data at the report times."""
        data = model.output.store_well_time_data(save_output_files=False)
        report = np.asarray(observation.report_times, dtype=float)
        values = {
            f"{w}:{q}": np.interp(report, data["time"], data[f"well_{w}_{q}"]).tolist()
            for w in observation.wells
            for q in observation.quantities
        }
        return {"time": report.tolist(), "values": values}
