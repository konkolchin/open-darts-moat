# the well controls of a schedule case are read by darts.tools.well_rates.add_well_controls_from_sch
# the schedule files of the cases, meshes/<grid>/<name>.DATA; a case uses the one whose name it contains
SCHEDULE_CASES = ['wsch_daily', 'wsch_monthly', 'whist', 'wsch_bhp']


def schedule_name(case):
    """The schedule file of a case name, e.g. '40x40x10_wsch_daily_coarse' -> 'wsch_daily'; None if it has none."""
    return next((name for name in SCHEDULE_CASES if name in case), None)
