# Run one THM_vs_nucleus_of_strain case and dump the linear systems of chosen Newton steps; solve_jacobian.py reads them.
#   python dump_jacobian.py <case> <out_dir> [timesteps]      (run from the model folder)
# timesteps: comma list of 1-based timestep indices; the first Newton iteration of each is dumped
# (default 1,2,4,8,16,24,32). Each dump is the engine's own text block-CSR export plus RHS and the
# FS-CPR solution, renamed to <out_dir>/sys_<k>.{csr,rhs,sol}; <out_dir>/index.json holds the partition
# (n_res, n_fracs, n_wells, block size) and per dump the timestep, time, dt and linear iterations.
import sys, os, json, glob, shutil
sys.path.insert(0, os.getcwd())
from darts.engines import set_num_threads
set_num_threads(1)
case, out_dir = sys.argv[1], os.path.abspath(sys.argv[2])
want = set(int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else '1,2,4,8,16,24,32').split(','))
os.environ['CONTACT_LINEAR'] = 'fs_cpr'
os.makedirs(out_dir, exist_ok=True)
for f in glob.glob('jac_nc_dar_*'):
    os.remove(f)

from darts.nonlinear_solvers.mechanics import MechanicsNewtonSolver
from darts.linear_solvers.solver import LinearSolver

state = {'ts': 0, 'it': 0, 't': 0.0, 'dt': 0.0, 'model': None, 'dumps': []}

# main.run_python calls the nonlinear solver directly; count its timesteps (the equilibrium step is 1)
orig_run_timestep = MechanicsNewtonSolver.run_timestep
def run_timestep(self, dt, t, verbose=None):
    state['ts'] += 1
    state['it'] = 0
    state['t'], state['dt'], state['model'] = t, dt, self.model
    return orig_run_timestep(self, dt, t, verbose)
MechanicsNewtonSolver.run_timestep = run_timestep

orig_solve = LinearSolver._solve_linear_equation
def solve(self):
    state['it'] += 1
    engine = self.model.physics.engine
    dump = state['it'] == 1 and state['ts'] in want
    if dump:
        engine.print_linear_system = True
    rc, n_it, res = orig_solve(self)
    if dump:
        engine.print_linear_system = False
        k = len(state['dumps'])
        src = sorted(glob.glob('jac_nc_dar_*.csr'), key=os.path.getmtime)[-1]
        stem = src[:-4]
        for ext in ('csr', 'rhs', 'sol'):
            shutil.move(f'{stem}.{ext}', os.path.join(out_dir, f'sys_{k}.{ext}'))
        state['dumps'].append(dict(k=k, timestep=state['ts'], t=state['t'], dt=state['dt'],
                                   lin_iters=int(n_it), lin_res=float(res), rc=int(rc)))
        print(f'[dump] sys_{k}: timestep {state["ts"]} t={state["t"]:.4g} dt={state["dt"]:.4g} '
              f'lin {n_it}', flush=True)
        write_index()
    return rc, n_it, res
LinearSolver._solve_linear_equation = solve

def write_index():
    m = state['model']
    mesh = m.reservoir.mesh
    n_fracs = int(getattr(m.reservoir, 'n_fracs', 0)) if getattr(m.idata.other, 'contact', False) else 0
    info = dict(case=case, contact=bool(getattr(m.idata.other, 'contact', False)),
                n_vars=int(m.physics.n_vars), n_blocks=int(mesh.n_blocks),
                n_res=int(mesh.n_res_blocks) - n_fracs, n_fracs=n_fracs,
                n_wells=int(mesh.n_blocks - mesh.n_res_blocks),
                vars=list(m.physics.vars), dumps=state['dumps'])
    with open(os.path.join(out_dir, 'index.json'), 'w') as f:
        json.dump(info, f, indent=1)

import main
sim_time, report_step = (750, 30) if '_thm' in case else (150, 10)
main.run(model_folder=case, sim_time=sim_time, report_step=report_step)
print('RUN DONE', flush=True)
