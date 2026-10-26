"""Analytic adapter for the ES-MDA driver tests: no simulation, the data follow from the realization.

Cells on a 12 x 12 grid of 100 m; wells INJ in the centre and OBS1 400 m east. ``bhp`` is the mean
log10 permeability over all cells (a global datum), ``sg`` the mean over the cells within 200 m of
the well (a local datum), both ramping in time; the map ``SEIS:a`` holds the 3 x 3 block means of the
log10 anomaly, one vector per map time (``ObservationSpec.vintages``), also recorded as diagnostics.
"""

import numpy as np

from workflows.adapter import ModelAdapter

N, DX = 12, 100.0
_IJ = np.array([(i, j) for j in range(N) for i in range(N)])
XY = (_IJ + 0.5) * DX
WELLS = {"INJ": (600.0, 600.0), "OBS1": (1000.0, 600.0)}
BLOCK = _IJ[:, 1] // 4 * 3 + _IJ[:, 0] // 4
CENTRES = np.array([XY[BLOCK == b].mean(axis=0) for b in range(9)])


class Adapter(ModelAdapter):
    member_seconds = (0.0, 0.1)

    def realization_keys(self):
        return {"permx"}

    def geometry(self, snapshot):
        return {
            "n_cells": N * N,
            "centroids": np.c_[XY, np.zeros(N * N)].tolist(),
            "wells": {w: {"xyz": [x, y, 0.0]} for w, (x, y) in WELLS.items()},
            "maps": {"SEIS:a": CENTRES.tolist()},
        }

    def build(self, paths, realization):
        return {"log10k": np.log10(np.asarray(realization["permx"], dtype=float))}

    def run(self, model, report_times):
        model["times"] = [float(t) for t in report_times]

    def observe(self, model, observation):
        x, times = model["log10k"] - 2.0, np.asarray(model["times"])
        ramp = times / times[-1]
        values = {}
        for w, (wx, wy) in WELLS.items():
            near = np.hypot(XY[:, 0] - wx, XY[:, 1] - wy) <= 200.0
            values[f"{w}:bhp"] = (100.0 + 10.0 * x.mean() * ramp).tolist()
            values[f"{w}:sg"] = (0.3 + 0.5 * x[near].mean() * ramp).tolist()
        blocks = np.array([x[BLOCK == b].mean() for b in range(9)])
        maps = [(blocks * ramp[k]).tolist() for k in observation.vintages()]
        if observation.maps:
            values["SEIS:a"] = maps
        return {
            "time": times.tolist(),
            "map_time": [float(times[k]) for k in observation.vintages()],
            "values": values,
            "diagnostics": {"SEIS:a": maps},
        }
