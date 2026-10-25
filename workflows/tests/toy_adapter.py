"""Analytic adapter for driver tests: no simulation, the observed series follow from the realization.

``W:q`` grows linearly in time to ``-(x - 2)^2 - (y - 1)^2 + noise`` (largest at x = 2, y = 1), ``W:p``
is ``10 x + y`` at every report time. ``x`` above 3 is refused before simulation; ``fail`` makes the
member fail.
"""

from workflows.adapter import ModelAdapter


def scaled_final(observed, realization, scale=2.0):
    return {
        "value": scale * observed["values"]["W:q"][-1],
        "x": realization.get("x", 0.0),
    }


scaled_final.requires = ("W:q",)


def fragile(observed, realization):
    """W:q at the end, but an error for x = 1 (an objective that fails on some members)."""
    if realization.get("x") == 1:
        raise AttributeError("no value for x = 1")
    return {"value": observed["values"]["W:q"][-1]}


def cost(observed, realization):
    """-W:q at the end: a cost, lowest at x = 2, y = 1 (a minimized objective)."""
    return {"value": -observed["values"]["W:q"][-1]}


cost.sense = "min"


class Adapter(ModelAdapter):
    member_seconds = (0.0, 0.1)
    objectives = {"scaled_final": scaled_final, "fragile": fragile, "cost": cost}

    def realization_keys(self):
        return {"x", "y", "noise", "fail"}

    def infeasible(self, realization):
        return "x above 3" if realization.get("x", 0) > 3 else None

    def build(self, paths, realization):
        if realization.get("fail"):
            raise RuntimeError("member failed on purpose")
        return dict(realization)

    def run(self, model, report_times):
        model["times"] = list(report_times)

    def observe(self, model, observation):
        x, y, noise = model.get("x", 0.0), model.get("y", 0.0), model.get("noise", 0.0)
        q, times = -((x - 2) ** 2) - (y - 1) ** 2 + noise, model["times"]
        return {
            "time": times,
            "values": {
                "W:q": [q * t / times[-1] for t in times],
                "W:p": [10 * x + y] * len(times),
            },
        }
