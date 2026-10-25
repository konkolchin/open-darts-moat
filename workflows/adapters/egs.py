"""Adapter for Fervo-type multistage EGS doublets of the fevro model (D. Voskov, private-models).

``model_dir`` is a fevro folder: ``input_data.py``, ``fracture_geometry.py``, ``gen_mesh.py``,
``gen_mesh_hybrid.py``, ``fast_discretizer.py``, ``model.py``, ``fluids.py`` and ``economics.py``; each
member imports its staged copy. A member is one doublet of two horizontal laterals (injector ``I1``,
producer ``P1``) along Shmin, connected by propped hydraulic fractures that strike along SHmax and
alternate between the wells, with single-phase water or CO2 (P-T, no flash) on the stacked prism mesh
H1 of the fevro paper (fracture cells 70 m, first layer 1 m, growth 3, far field 250 m). The injector
runs at its rate under a BHP cap of the initial pressure plus the site's ``inj_dp_max`` (150 bar), the
producer at the initial pressure minus 30 bar. Every member runs 30 years on the report schedule of the
fevro driver (``main.py``), so its result does not depend on the study's report times.

Realization keys (defaults: the SE Pannonian reference design of the fevro paper draft):
- ``site``: a site card of the model's ``SITES`` (``pannonian``, ``basel``, ``forge``, ``munich``,
  ``californie``) or a dict with the keys of such a card for another site (``well_depth``,
  ``T_ref_C`` at ``depth_ref``, ``T_grad`` K/m, ``P_ref`` bar, ``perm_m2``, ``poro``, ``cond_W``,
  ``hcap``, stresses, ``aper_med``, ``inj_temp_C``, ``inj_dp_max`` ...); default ``pannonian``.
- ``fluid``: ``water`` (binary ORC, 0.2 m wells) or ``co2`` (direct turbine, 0.3 m wells, injection
  10 K warmer than the site's: ``dT_inj`` 10); default ``water``.
- Decisions: ``depth`` (m TVD of both laterals, default the site's), ``n_stages`` (default 60; the
  lateral is (n_stages - 1) x stage_spacing + 100 m), ``stage_spacing`` (m, default 50),
  ``well_spacing`` (m, default 150), ``rate`` (water only, L/s, default 80), ``mass_rate`` (CO2 only,
  kg/s, default 200), ``dT_inj`` (K added to the site's injection temperature).
- Uncertainty: ``seed`` (fracture realization: sizes, outlines, orientation and stage apertures,
  default 1), ``aper_scale`` (aperture factor), ``het`` (in-plane aperture heterogeneity, 0 to 1) and
  ``poor_prop`` (probability of a poorly propped fracture), as in ``input_data.apply_design``.

Model rules (``infeasible``): depth at most 5,000 m and an initial temperature at the laterals of at most
230 C (completions and downhole pumps), ``rate`` with water and ``mass_rate`` with CO2 only, at least two
stages, positive spacings and rates.

Observed quantities of the pseudo-well ``DOUBLET`` at the report times (days, at most 30 years), from every
time step: ``T_prod_C``, ``BHP_prod_bar``, ``BHP_inj_bar``, ``inj_dp_bar`` (injector BHP above its
initial pressure), ``rate_fraction`` (injected over target rate: below 1 when the BHP cap throttles the
injector), ``m_prod_kg_s``, ``P_thermal_MW`` (produced heat above the injection temperature) and
``P_net_MW`` (net electric power at the plant: ORC for water, turbine for CO2, after the pumps; wellbore
columns as in ``economics.evaluate``). One value for the 30 years, repeated at every report time:
``lcoe_eur_mwh`` and ``lcoe_us_eur_mwh`` (levelized cost of electricity of the Fervo method,
``economics.lcoe_fervo``, NOAK costs, European or US market), ``P1_MW`` (net power in year 1),
``E_GWh`` (net electricity over 30 years at 95 % availability), ``capex_meur`` and ``wellfield_meur``
(European initial capex and its wells and stimulation).

Objective ``lcoe`` (minimized): the European NOAK LCOE (``market="US"``: the US one); it
needs both ``lcoe_eur_mwh`` and ``lcoe_us_eur_mwh`` observed.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from workflows.adapter import ModelAdapter
from workflows.spec import ObservationSpec

MODULES = "input_data fracture_geometry gen_mesh gen_mesh_hybrid fast_discretizer model fluids economics".split()
DESIGN = set("depth n_stages stage_spacing well_spacing rate mass_rate dT_inj".split())
KEYS = set("site fluid seed aper_scale het poor_prop".split()) | DESIGN
# the paper's reference design; strike and dip scatter of 2.5 and 2.0 degrees become 1.25 and
# 1.0 at 50 m stages (stress shadowing, input_data.apply_design)
REFERENCE = dict(
    n_stages=60, stage_spacing=50.0, well_spacing=150.0, strike_sigma=2.5, dip_sigma=2.0
)
H1 = dict(lc_frac=70.0, lc_well=35.0, lc_far=250.0, h0=1.0, growth=3.0)
YEARS, MAX_DEPTH, MAX_TEMP_C = 30.0, 5000.0, 230.0
# the keys a site card of another site needs
SITE_KEYS = {"well_depth", "T_ref_C", "T_grad", "P_ref", "inj_temp_C"}
QUANTITIES = (
    "T_prod_C BHP_prod_bar BHP_inj_bar inj_dp_bar rate_fraction m_prod_kg_s P_thermal_MW P_net_MW "
    "lcoe_eur_mwh lcoe_us_eur_mwh P1_MW E_GWh capex_meur wellfield_meur"
).split()


def lcoe(observed: dict, realization: dict, market: str = "EU") -> dict:
    """Levelized cost of electricity [EUR/MWh] of a member, NOAK costs of the ``market`` (EU or US)."""
    key = {"EU": "DOUBLET:lcoe_eur_mwh", "US": "DOUBLET:lcoe_us_eur_mwh"}[market]
    return {"value": float(observed["values"][key][-1])}


# both markets: the plan check cannot see ``market``
lcoe.requires = ("DOUBLET:lcoe_eur_mwh", "DOUBLET:lcoe_us_eur_mwh")
lcoe.sense = "min"


def schedule(years: float = YEARS) -> np.ndarray:
    """Report times of the fevro driver [days]: 1, 3, 7, 15, 30, 60 and 91 days, then every half year."""
    t = [1.0, 3.0, 7.0, 15.0, 30.0, 60.0, 91.3125, 182.625, 365.25]
    t += list(np.arange(1, 2 * years + 1) * 182.625)[2:]
    return np.array(sorted({x for x in t if x <= years * 365.25 + 1e-6}))


def import_model(directory, names=MODULES) -> dict:
    """The fevro modules ``names`` of ``directory`` (copies imported before are dropped first)."""
    for name in MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(directory))
    try:
        return {name: __import__(name) for name in names}
    finally:
        sys.path.remove(str(directory))


class Adapter(ModelAdapter):
    """A fevro doublet per member: fractures, mesh and model are built in the worker from the staged
    model files; the mesh is deleted after the run."""

    input_patterns = tuple(f"{name}.py" for name in MODULES)
    # H1 with 60 stages: about 2 min on the GPU, up to 10 min as a 4-thread CPU member
    member_seconds = (130.0, 600.0)
    objectives = {"lcoe": lcoe}
    observables = {f"DOUBLET:{q}" for q in QUANTITIES}

    def realization_keys(self) -> set:
        return set(KEYS)

    def inputs(self, realization: dict, mods: dict) -> dict:
        """The fevro input dict of ``realization`` (site, fluid, design, H1 mesh sizes)."""
        r = dict(realization)
        if unknown := set(r) - KEYS:
            raise KeyError(f"unknown realization keys {sorted(unknown)}")
        fluid = r.pop("fluid", "water")
        if fluid not in ("water", "co2"):
            raise ValueError(f"fluid {fluid!r} is not water or co2")
        rate = "mass_rate" if fluid == "co2" else "rate"
        if (wrong := "rate" if fluid == "co2" else "mass_rate") in r:
            raise ValueError(
                f"{wrong} does not apply to {fluid}, use {rate} (a grid over both rate keys "
                "refuses every candidate: one decision set per fluid)"
            )
        data = mods["input_data"]
        d = data.get_input(int(r.pop("seed", 1)), False, "uneven")
        d["fluid"] = fluid
        site = r.pop("site", "pannonian")
        if isinstance(site, dict):
            # another site: its card, with the slab 350 m around the wells by default
            if missing := SITE_KEYS - set(site):
                raise KeyError(f"site needs {sorted(missing)}")
            if unknown := set(site) - set().union(*data.SITES.values()):
                raise KeyError(f"unknown site keys {sorted(unknown)}")
            depth = float(site["well_depth"])
            card = {
                "depth_ref": depth,
                "box_depth": [depth - 350.0, depth + 350.0],
                **site,
            }
            data.SITES = {**data.SITES, "custom": card}
            site = "custom"
        elif site not in data.SITES:
            raise KeyError(
                f"site {site!r} is not one of {sorted(data.SITES)} or a site card"
            )
        data.apply_site(d, site)
        design = {**REFERENCE, rate: 200.0 if fluid == "co2" else 80.0, **r}
        if fluid == "co2":  # direct cycle: compression warms the injected CO2
            design.setdefault("dT_inj", 10.0)
        for key in DESIGN & set(design):
            if float(design[key]) <= 0 and key not in ("dT_inj",):
                raise ValueError(f"{key} {design[key]} must be positive")
        if int(design["n_stages"]) < 2:
            raise ValueError("n_stages must be at least 2")
        data.apply_design(d, design)
        if d["well_depth"] > MAX_DEPTH:
            raise ValueError(f"depth {d['well_depth']:g} m is beyond {MAX_DEPTH:g} m")
        if (
            t := d["T_ref"] - 273.15 + d["T_grad"] * (d["well_depth"] - d["depth_ref"])
        ) > MAX_TEMP_C:
            raise ValueError(
                f"initial temperature {t:.0f} C at {d['well_depth']:g} m is above {MAX_TEMP_C:g} C"
            )
        d.update(H1, mesh_type="hybrid")
        return d

    def infeasible(self, realization: dict) -> str | None:
        """A rule of the module docstring that ``realization`` breaks, before it is simulated."""
        try:
            self.inputs(realization, import_model(self.model_dir, ("input_data",)))
        except (KeyError, TypeError, ValueError) as exc:
            return str(exc).strip("'\"")
        return None

    def build(self, paths: dict, realization: dict):
        """Fractures, stacked prism mesh and model of the member, initialized on its platform."""
        mods = import_model(paths["inputs"])
        d = self.inputs(realization, mods)
        fracs = mods["fracture_geometry"].generate_fractures(d)
        work = Path(paths["workdir"])
        mesh = work / "mesh" / "egs.msh"
        # fevro reuses a discretization cached next to the mesh: drop an old one
        shutil.rmtree(mesh.parent, ignore_errors=True)
        mesh.parent.mkdir()
        mods["gen_mesh_hybrid"].build_hybrid_mesh(
            d, fracs, str(mesh), h0=d["h0"], growth=d["growth"]
        )
        model = mods["model"].Model(d, str(mesh), fracs)
        model.init(platform=os.environ.get("WORKFLOWS_PLATFORM", "cpu"))
        model.set_output(output_folder=str(work / "output"), save_initial=False)
        model.egs = dict(mods=mods, inputs=d, design=realization, mesh=mesh.parent)
        return model

    def run(self, model, report_times) -> None:
        """The 30 years of the fevro schedule, without reservoir snapshots."""
        if max(report_times) > YEARS * 365.25 + 1e-6:
            raise ValueError(f"report times end after {YEARS:g} years")
        super().run(model, schedule())

    def observe(self, model, observation: ObservationSpec | None) -> dict:
        """The ``DOUBLET`` quantities at the report times (module docstring); the economics of the
        fevro driver read ``summary.csv`` and ``run_info.json`` written to the member's output."""
        import pandas as pd

        if observation is None:
            return {"time": [], "values": {}}
        egs, d = model.egs, model.egs["inputs"]
        econ = egs["mods"]["economics"]
        data = model.output.store_well_time_data(save_output_files=False)
        t = np.asarray(data["time"], dtype=float)
        p_inj, t_prod = np.asarray(data["well_I1_BHP"]), np.asarray(data["well_P1_BHT"])
        p_prod = np.asarray(data["well_P1_BHP"])
        mass = np.abs(np.asarray(data["well_P1_mass_rate_L_at_wh"])) / 86400.0  # kg/s
        # produced enthalpy above the injection temperature at the producer's BHP [kJ/kg]
        dh = [
            (
                model.eos_h.evaluate(p, x, [1.0])
                - model.eos_h.evaluate(p, d["inj_temp"], [1.0])
            )
            / model.Mw
            for p, x in zip(p_prod, t_prod, strict=True)
        ]
        heat = mass * np.asarray(dh)
        if "inj_mass_rate" in d:
            fraction = (
                np.asarray(data["well_I1_mass_rate_L_at_wh"]) / d["inj_mass_rate"]
            )
        else:
            fraction = (
                np.asarray(data["well_I1_volumetric_rate_L_at_wh"]) / d["inj_rate"]
            )
        series = dict(
            time_days=t,
            T_prod_C=t_prod - 273.15,
            BHP_prod_bar=p_prod,
            BHP_inj_bar=p_inj,
            m_prod_kg_s=mass,
            P_thermal_MW=heat * 1e-3,
        )
        out = Path(model.output_folder)
        pd.DataFrame(series).to_csv(out / "summary.csv", index=False)
        info = dict(args=dict(fluid=d["fluid"], design=egs["design"]), input=d)
        text = json.dumps(info, default=lambda o: np.asarray(o).tolist())
        (out / "run_info.json").write_text(text, encoding="utf-8")
        route, diameter = ("turbine", 0.3) if d["fluid"] == "co2" else ("orc", 0.2)
        _, power = econ.evaluate(str(out), D=diameter)
        if not np.all(np.isfinite(power[route])):
            raise RuntimeError(
                "the producer wellhead falls below 10 bar (friction-choked): no power"
            )
        eu, x = econ.lcoe_fervo(power, d, route, diameter, "NOAK", "EU")
        us, _ = econ.lcoe_fervo(power, d, route, diameter, "NOAK", "US")
        p_init = model.initial_pressure_at(d["well_depth"] + d["well_dz"]["I1"])
        lifetime = dict(
            lcoe_eur_mwh=eu,
            lcoe_us_eur_mwh=us,
            P1_MW=x["P1_MW"],
            E_GWh=x["E_GWh"],
            capex_meur=x["capex0_MEUR"],
            wellfield_meur=x["doublet_MEUR"],
        )
        report = np.asarray(observation.report_times, dtype=float)
        years = np.asarray(power["t"], dtype=float) * 365.25
        series.update(inj_dp_bar=p_inj - p_init, rate_fraction=fraction)
        values = {}
        for well in observation.wells:
            for q in observation.quantities:
                if well != "DOUBLET" or q not in QUANTITIES:
                    raise KeyError(
                        f"{well}:{q} is not observed; wells DOUBLET, quantities {QUANTITIES}"
                    )
                if q in lifetime:
                    v = np.full(report.size, float(lifetime[q]))
                elif q == "P_net_MW":
                    v = np.interp(report, years, np.asarray(power[route], dtype=float))
                else:
                    v = np.interp(report, t, series[q])
                values[f"{well}:{q}"] = v.tolist()
        # the mesh takes 30 MB per member and is rebuilt from the realization
        shutil.rmtree(egs["mesh"], ignore_errors=True)
        return {"time": report.tolist(), "values": values}
