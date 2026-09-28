"""3D anisotropic elastic wave benchmark: a plane velocity impulse started at the centre of a box (see README.md).

Usage: python main.py [--medium homogeneous|two_layer] [--mesh hex|tet] [--n 32] [--out results]
Regression entry point (models/run_test_suite2.py convention): run_test([medium, overwrite], platform).
"""

import argparse
import json
import os
import time

import numpy as np

from darts.engines import redirect_darts_output
from darts.nonlinear_solvers import configure_time_integration

import analytics as A
from meshes import box_mesh
from model import Model

DAY, L, AMP = 86400.0, 1000.0, 1e-2  # s, box edge [m], impulse velocity [m/s]
MARGIN, PAD = 0.05 * L, L / 16  # distance of the impulse and of layer 2 to the walls; padding of the measurement box
# per medium: layers (rotation Rz Ry Rx [deg], stiffness scale) below / above the interface s = sI, direction n, slab
# centre s0 and width w (its edges lie between the cell centres of the hex grids with n = 8 m / n = 32 m), run length
# c t_end (s = n.(x - centre), lengths in units of L), lateral cells of the hex meshes (default n)
MEDIA = {'homogeneous': dict(layers=[((30, 40, 0), 1.0)] * 2, n=np.array([1.0, 2.0, 2.0]) / 3, s0=0.0, w=0.25,
                             sI=0.125, ct=0.15, nxy=None),
         'two_layer': dict(layers=[((30, 40, 0), 1.0), ((60, -30, 0), 0.5)], n=np.array([0.0, 0.0, 1.0]), s0=-5 / 32,
                           w=0.25, sI=0.0, ct=0.195, nxy=24)}
SCHEMES = {'backward_euler': {}, 'newmark': {}, 'generalized_alpha': {'rho_inf': 0.5}, 'bathe': {}}
# Kelvin-Voigt damped variants: kv_damping q adds q K (u^{n+1} - u^n) per engine call, i.e. the viscosity eta = q dt
# (Bathe: two calls over dt / 2, eta = q dt / 2); KV_SWEEP only on one grid per study
KV = {f'{s}_kv0.1': dict(SCHEMES[s], kv_damping=0.1) for s in ('newmark', 'generalized_alpha', 'bathe')}
KV_SWEEP = {f'newmark_kv{q:g}': {'kv_damping': q} for q in (0.02, 0.05, 0.2, 0.5)}
PULSES = ('rect', 'smooth')
NORMS = ('l1', 'l2', 'linf')
HERE = os.path.dirname(os.path.abspath(__file__))


def norms(v, vol):
    """Volume-weighted L1, L2 and max norms of the vector field v (n, 3)."""
    a = np.linalg.norm(v, axis=1)
    return np.array([np.sum(vol * a), np.sqrt(np.sum(vol * a ** 2)), a.max()])


def run(medium='homogeneous', mesh='hex', n=32, out='results', nxy=None, schemes=SCHEMES, tag=''):
    """All pulses and schemes on one mesh. Returns (and saves to out/<medium>_<mesh>_n<n><tag>.json) the velocity
    profiles v(s) at four times and the relative L1, L2, Linf errors, both taken over the measurement box. Damped
    schemes (kv_damping q, viscosity eta) also get the damped exact profiles and the errors against them: to leading
    order in eta, the exact solution blurred in time by a Gaussian of variance eta t and shifted by eta / 2."""
    M = MEDIA[medium]
    nd, s0, w, sI = M['n'], M['s0'] * L, M['w'] * L, M['sI'] * L
    h = L / n
    C = [A.stiffness(*layer) for layer in M['layers']]
    c = A.modes(C[0], nd)[0][0]
    t_end = M['ct'] * L / c
    t0 = time.time()
    inside = lambda x: np.all(np.abs(x) < L / 2 - MARGIN, axis=1)
    m = Model(box_mesh(n, mesh, L, (nxy or M['nxy']) if mesh == 'hex' else n),
              lambda x: np.where((((x - L / 2) @ nd > sI) & inside(x - L / 2))[:, None, None], *C[::-1]))
    m.init()
    os.makedirs(out, exist_ok=True)
    name = os.path.join(out, f'{medium}_{mesh}_n{n}{tag}')
    redirect_darts_output(name + '.log')
    e, r = m.physics.engine, m.reservoir
    e.scale_rows = True
    r.apply_geomechanics_mode(physics=m.physics, mode=2)
    e.momentum_inertia = A.RHO

    x, nm = r.centroids - L / 2, r.n_matrix
    vol, s = np.array(r.mesh.volume)[:nm], x @ nd
    # measurement box |x_i| < R_i: signals from outside the impulse region |x_i| < L/2 - MARGIN, which travel at
    # most with the qP speed ca_i along the axis i, stay PAD away from it until t_end
    ca = np.array([max(A.modes(Ci, ei)[0][0] for Ci in C) for ei in np.eye(3)])
    R = L / 2 - MARGIN - PAD - 1.1 * ca * t_end
    S = (R[nd != 0] / np.abs(nd[nd != 0])).min()  # extent of the box along the ray through the centre
    box = np.all(np.abs(x) < R, axis=1)
    ds = h * np.abs(nd[nd != 0]).min()  # spacing of the s-lattice of a hex grid
    line = box & (np.abs(s) < S)
    k = np.floor(s[line] / ds).astype(int)
    k0, k = k.min(), k - k.min()

    sb = (np.arange(k.max() + 1) + k0 + 0.5) * ds  # bin centres
    ray = np.outer((s[line][:, None] + (np.arange(32) - 15.5) / 32 * ds).ravel(), nd)  # 32 points around each cell

    def profile(v):
        """Mean of v, given in the cells of the line, over each s-bin."""
        return np.stack([np.bincount(k, v[:, d]) / np.bincount(k) for d in range(3)], axis=1)

    nsteps = 4 * round(n / 8)  # c dt / h = 2 ct for n = 8 m
    dt = t_end / nsteps
    res = dict(medium=medium, mesh=mesh, n=n, h=h, n_cells=int(nm), c=c, dt=dt, nsteps=nsteps, ds=ds,
               s=sb.tolist(), t=(np.arange(1, 5) * t_end / 4).tolist(), build_s=time.time() - t0)

    def exact(pulse, t, eta=0.0):
        """Exact v(x, t) at the points x (damped for eta > 0)."""
        f = A.impulse(*C, nd, 0, A.pulse(pulse, w / c, np.sqrt(eta * t)), AMP, s0, w, sI)[0]
        return lambda x: f(x, t + eta / 2)

    def sampled(f):
        """Bin means of f on the central ray."""
        return profile(f(ray).reshape(-1, 32, 3).mean(axis=1)).tolist()

    def rel(v, ve):
        """Relative L1, L2, Linf errors of v against ve over the measurement box."""
        return (norms((v - ve)[box], vol[box]) / norms(ve[box], vol[box])).tolist()

    for pulse in PULSES:
        v0 = exact(pulse, 0.0)(x) * inside(x)[:, None]
        res[pulse] = {'exact': [sampled(exact(pulse, t)) for t in res['t']]}
        for scheme, params in schemes.items():
            for a in ('X', 'Xn', 'Xn1', 'fluxes', 'fluxes_n'):  # state at t = 0: u = 0, v = v0
                np.array(getattr(e, a), copy=False)[:] = 0.0
            base = scheme.split('_kv')[0]
            configure_time_integration(e, base, **params)
            eta = params.get('kv_damping', 0.0) * dt * (0.5 if base == 'bathe' else 1.0)
            kv = {'exact_kv': [], 'err_kv': []} if eta else {}
            np.array(e.vel, copy=False).reshape(-1, 3)[:nm] = v0 * DAY
            np.array(e.Xn1, copy=False).reshape(-1, 4)[:nm, :3] = -v0 * dt  # backward Euler: u^-1
            e.dt1 = dt / DAY
            t0, vs, err = time.time(), [], []
            for i in range(1, nsteps + 1):
                if not m.nonlinear_solver.run_timestep(dt / DAY, (i - 1) * dt / DAY):
                    raise RuntimeError(f'{name} {pulse} {scheme}: step {i} did not converge')
                if i % (nsteps // 4) == 0:
                    v = np.array(e.vel).reshape(-1, 3)[:nm] / DAY
                    vs.append(profile(v[line]).tolist())
                    err.append(rel(v, exact(pulse, i * dt)(x)))
                    if eta:
                        ek = exact(pulse, i * dt, eta)
                        kv['exact_kv'].append(sampled(ek))
                        kv['err_kv'].append(rel(v, ek(x)))
            res[pulse][scheme] = {'v': vs, 'err': err, 'wall_s': time.time() - t0, **kv}
            print(f'{name} {pulse} {scheme}: {nm} cells, {nsteps} steps, {time.time() - t0:.1f} s, errors {err[-1]}')
    with open(name + '.json', 'w') as f:
        json.dump(res, f)
    return res


def run_test(args: list = None, platform='cpu'):
    """args = [medium, overwrite]; overwrite '1' rewrites ref/<medium>.json. Compares the velocity profiles of a
    16^3 hex run with the reference. Returns (fail_flag, simulation_time)."""
    medium, overwrite = args[0], len(args) > 1 and str(args[-1]) == '1'
    t0 = time.time()
    res = run(medium, 'hex', 16, os.path.join(HERE, 'results_test'), nxy=16)
    v = {f'{p}_{s}': res[p][s]['v'] for p in PULSES for s in SCHEMES}
    ref = os.path.join(HERE, 'ref', medium + '.json')
    if overwrite or not os.path.isfile(ref):
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        with open(ref, 'w') as f:
            f.write(json.dumps(v) + '\n')
        print(f'{medium}: reference written to {ref}')
        return 0, 0.0
    with open(ref) as f:
        bad = [key for key, val in json.load(f).items() if not np.allclose(v[key], val, rtol=1e-6, atol=1e-9 * AMP)]
    print(f'{medium}: {"FAIL " + str(bad) if bad else "OK"}')
    return int(bool(bad)), time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--medium', default='homogeneous', choices=list(MEDIA))
    ap.add_argument('--mesh', default='hex', choices=['hex', 'tet'])
    ap.add_argument('--n', type=int, default=32)
    ap.add_argument('--out', default=os.path.join(HERE, 'results'))
    a = ap.parse_args()
    run(a.medium, a.mesh, a.n, a.out)
