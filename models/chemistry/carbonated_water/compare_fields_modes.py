"""Compare the reservoir-operator evaluation modes of the carbonated-water model on
the 1D core: full-state OBL table (``obl``), fluid-space table (``table``) and
per-cell flash with finite differences (``direct``).

    python compare_fields_modes.py --case caldol --mode table --mult 1 --out run_table

Runs the no-injection equilibration followed by the 1D injection schedule of
``main.run_simulation`` (truncated at ``--inj-days``) and writes ``result.json``
(timestep/Newton counts, wall time, flashes) and the final state ``X.npy`` to
``--out``, from where OBL caches are also read/written.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

CASES = {  # minerals, flash, database, equilibration days
    'calcite': (['calcite'], 'phreeqc', 'phreeqc', 0.1),
    'caldol': (['calcite', 'dolomite'], 'phreeqc', 'phreeqc', 20.0),
    '3min': (['calcite', 'dolomite', 'magnesite'], 'reaktoro', 'supcrtbl', 60.0),
}
SCHEDULE = [(0.002, True), (0.008, True), (0.010, True), (0.02, True), (0.1, True), (0.86, False)] + [(2.0, False)] * 7


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--case', choices=CASES, default='calcite')
    ap.add_argument('--mode', choices=['obl', 'table', 'direct'], default='table')
    ap.add_argument('--mult', type=int, default=1, help='OBL resolution multiplier n_obl_mult')
    ap.add_argument('--nx', type=int, default=200)
    ap.add_argument('--init-days', type=float, default=None)
    ap.add_argument('--inj-days', type=float, default=15.0)
    ap.add_argument('--n-workers', type=int, default=0, help='parallel point evaluation workers (0 = serial)')
    ap.add_argument('--co2', type=float, default=0.1, help='CO2 volume in the injected mixture (1.1: two-phase)')
    ap.add_argument('--clamp', action='store_true', help='clamp Newton updates to the OBL box (Model.enable_obl_axis_clamp)')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    model_dir = os.path.dirname(os.path.abspath(__file__))
    minerals, flash, database, init_default = CASES[args.case]
    init_days = init_default if args.init_days is None else args.init_days
    out = args.out or f'compare_{args.case}_{args.mode}_m{args.mult}_co2{args.co2:g}'
    os.makedirs(out, exist_ok=True)
    os.chdir(out)
    sys.path.insert(0, model_dir)
    from model import Model
    from darts.engines import redirect_darts_output

    redirect_darts_output('log.txt')
    m = Model(domain='1D', nx=args.nx, minerals=minerals, flash=flash, database=database, n_obl_mult=args.mult,
              co2_injection=args.co2, fields_mode=None if args.mode == 'obl' else args.mode)
    m.init(itor_type='multilinear', platform='cpu', n_solid=len(minerals),
           parallel_evaluation=args.n_workers > 0, n_workers=args.n_workers or None)
    m.set_output(output_folder='out', sol_filename='x.h5')
    if args.clamp:
        m.enable_obl_axis_clamp()
    m.n_good_ts, m.ni_dt_increase_cutoff, m.ni_dt_decrease_cutoff = 10, 5, 8
    t0 = time.time()
    # equilibration without injection (as run_simulation): 5-day ceiling on dt
    rate, m.inj_rate = m.inj_rate, 0.0
    m.ts_control.dt_max, saved = 5.0, m.n_good_ts
    m.n_good_ts = 10**18
    m.run(days=init_days)
    m.n_good_ts = saved
    st = m.nonlinear_solver.stats
    init = dict(TS=st.n_timesteps_total, TSw=st.n_timesteps_wasted, NI=st.n_newton_total, NIw=st.n_newton_wasted)
    # injection
    max_ts = 1e-3
    m.inj_rate, m.physics.engine.t = rate, 0.0
    m.ts_control.dt_max, m.ts_control.dt_first, m.ts_control.dt_mult = max_ts, 1e-6, 1.5
    done = 0.0
    for days, restart in SCHEDULE:
        if done >= args.inj_days:
            break
        days = min(days, args.inj_days - done)
        m.run(days=days, **({'restart_dt': max_ts} if restart else {}))
        done += days
    st = m.nonlinear_solver.stats
    phys = m.physics
    # supporting points of the reservoir table (the flashes of this run only from an empty
    # cache), or the points the direct provider flashed; probes and other tables excluded
    if args.mode == 'obl':
        flashes = len(getattr(phys.acc_flux_itor[0], 'point_data_full', []))
    elif args.mode == 'table':
        flashes = len(getattr(phys.fluid_fields_provider[0], 'point_data_full', []))
    else:
        flashes = phys.fluid_fields_provider[0].n_flash
    res = dict(case=args.case, mode=args.mode, mult=args.mult, nx=args.nx, init_days=init_days, inj_days=done,
               wall_s=time.time() - t0, init=init, TS=st.n_timesteps_total, TSw=st.n_timesteps_wasted,
               NI=st.n_newton_total, NIw=st.n_newton_wasted, LI=st.n_linear_total, flashes=flashes,
               n_vars=phys.n_vars, n_ops=phys.n_ops, t_end=m.physics.engine.t)
    np.save('X.npy', np.array(m.physics.engine.X, copy=True))
    json.dump(res, open('result.json', 'w'), indent=1)
    print('RESULT', json.dumps(res))
    m.print_timers()


if __name__ == '__main__':
    main()
