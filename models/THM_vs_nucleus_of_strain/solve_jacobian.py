"""Load linear systems dumped by dump_jacobian.py and solve them offline.

    python solve_jacobian.py <dump_dir> [<dump_dir> ...] [--k 0,1,2] [--p-stage exact,sa,sa_sym]
                             [--u-stage exact|ilu] [--scale-rows]

Each dump directory holds sys_<k>.csr/.rhs/.sol (the engine's text block-CSR export, its RHS and
the FS-CPR solution of the run) and index.json with the partition of the blocks:
[matrix cells n_res | fault cells n_fracs | well blocks n_wells]. Per block the unknowns are
[flow (p, T) | ux uy uz]; the displacement unknowns of the fault cells are the gap unknowns.

Per system the script prints
  * the direct solution (pypardiso, SuperLU without it): true residual and the difference to the
    FS-CPR solution of the run, per unknown kind;
  * properties of the flow block A_PP that matter for AMG: row scaling, asymmetry and the
    asymmetry left after removing a row scaling;
  * the residual reduction of one smoothed-aggregation V-cycle on A_PP;
  * GMRES iterations with a Python FS_UPG preconditioner (block lower-triangular: flow stage, then
    the displacement stage with the gap unknowns eliminated by their 3x3 diagonal blocks) for each
    requested pressure stage.

Pressure stages: exact (direct solve of A_PP), sa (smoothed-aggregation V-cycle on A_PP as given),
sa_sym (the same V-cycle on diag(s) A_PP, where s is the row scaling that makes A_PP closest to
symmetric; diag(s) A_PP is symmetric when A_PP is a symmetric operator with rows scaled by 1/s).

--scale-rows divides every row and its RHS entry by the largest |entry| of the row, as the engine
does with engine.scale_rows = True (the contact runs); applied to a dump of a run without it, it
shows what that equilibration alone does to the solvers.

The smoothed-aggregation AMG stands in for BoomerAMG, which the C++ FS-CPR uses; it is not the
same method, so compare variants with each other rather than with the iteration counts of a run.
The fixed-stress probe is left out: it is zero for one-way coupled (decouple_geomech) runs.
"""

import argparse
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from darts.tools.jacobian import read_jacobian_from_csr, read_vector  # noqa: E402

N_DIM = 3


# ------------------------------------------------------------------ loading and partition


class LinearSystem:
    def __init__(self, folder, k, scale_rows=False):
        with open(os.path.join(folder, 'index.json')) as f:
            self.info = json.load(f)
        stem = os.path.join(folder, f'sys_{k}')
        bsr = read_jacobian_from_csr(stem + '.csr')
        self.bs = bsr.blocksize[0]
        self.A = bsr.tocsr()
        self.A.eliminate_zeros()
        self.b = read_vector(stem + '.rhs')
        self.x_run = read_vector(stem + '.sol')
        self.label = f'{self.info["case"]} sys_{k}'
        if scale_rows:
            row_max = abs(self.A).max(axis=1).toarray().ravel()
            row_max[row_max == 0] = 1.0
            self.A = (sp.diags(1.0 / row_max) @ self.A).tocsr()
            self.b = self.b / row_max
            self.label += ' (rows scaled)'
        dump = next((d for d in self.info['dumps'] if d['k'] == k), {})
        self.meta = {key: dump.get(key) for key in ('timestep', 't', 'dt', 'lin_iters')}

        n_res, n_fracs, n_wells = self.info['n_res'], self.info['n_fracs'], self.info['n_wells']
        assert (n_res + n_fracs + n_wells) * self.bs == self.A.shape[0], 'partition does not match'
        n_flow = self.bs - N_DIM
        cell = np.arange(self.A.shape[0]) // self.bs
        var = np.arange(self.A.shape[0]) % self.bs
        is_flow = var < n_flow
        is_frac = (cell >= n_res) & (cell < n_res + n_fracs)
        is_well = cell >= n_res + n_fracs
        self.P = np.flatnonzero(is_flow)
        # the displacement rows of the well blocks are identity rows; they ride along in the U stage
        self.U = np.flatnonzero(~is_flow & ~is_frac)
        self.G = np.flatnonzero(~is_flow & is_frac)
        self.p_region = np.where(is_frac[self.P], 'fault', np.where(is_well[self.P], 'well', 'matrix'))

    def block(self, rows, cols):
        return self.A[rows][:, cols].tocsr()


# ------------------------------------------------------------------ direct solve


def direct_solve(A, b):
    try:
        import pypardiso

        return pypardiso.spsolve(A.tocsr(), b)
    except ImportError:
        return spla.splu(A.tocsc()).solve(b)


def rel(a, b):
    nb = np.linalg.norm(b)
    return np.linalg.norm(a - b) / nb if nb > 0 else np.linalg.norm(a)


# ------------------------------------------------------------------ flow-block diagnostics


def symmetrizing_row_scale(A):
    """Positive s minimizing the asymmetry of diag(s) A in the log sense.

    For every off-diagonal pair (i, j) with both entries non-zero, s_i a_ij = s_j a_ji asks for
    log s_i - log s_j = log|a_ji| - log|a_ij|; the least-squares solution is defined up to a
    constant per connected component, fixed by mean(log s) = 0.
    """
    C = sp.triu(A, k=1).tocoo()
    At = A.T.tocsr()
    a_ij = np.abs(C.data)
    a_ji = np.abs(np.asarray(At[C.row, C.col]).ravel())
    keep = (a_ij > 0) & (a_ji > 0)
    i, j = C.row[keep], C.col[keep]
    rhs = np.log(a_ji[keep]) - np.log(a_ij[keep])
    n, m = A.shape[0], i.size
    D = sp.csr_matrix(
        (np.r_[np.ones(m), -np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[i, j])), shape=(m, n)
    )
    log_s = spla.lsqr(D, rhs, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    log_s -= log_s.mean()
    return np.exp(log_s)


def asymmetry(A):
    return spla.norm(A - A.T) / spla.norm(A)


def flow_block_report(ls, App):
    absA = abs(App)
    row_max = absA.max(axis=1).toarray().ravel()
    diag = App.diagonal()
    off = App - sp.diags(diag)
    pos_off = np.asarray((off > 0).sum(axis=1)).ravel()
    s = symmetrizing_row_scale(App)
    Asym = sp.diags(s) @ App
    print(f'  A_PP: n={App.shape[0]} nnz={App.nnz}')
    print(f'    row max |a|      : min {row_max.min():.3e} max {row_max.max():.3e}')
    print(f'    diagonal         : min {diag.min():.3e} max {diag.max():.3e}')
    for region in ('matrix', 'fault', 'well'):
        r = ls.p_region == region
        if r.any():
            print(
                f'    {region:6s} rows {r.sum():5d}: diag {np.median(diag[r]):.3e} (median), '
                f'row max {np.median(row_max[r]):.3e}, rows with positive off-diagonals {np.sum(pos_off[r] > 0)}'
            )
    print(f'    asymmetry ||A-A^T||/||A|| : {asymmetry(App):.3e}')
    print(f'    after row scaling diag(s)A: {asymmetry(Asym):.3e}  (s spans {s.max() / s.min():.3e})')
    return s


# ------------------------------------------------------------------ smoothed-aggregation AMG


def _aggregate(S):
    """Standard greedy aggregation on the strength graph S (CSR, no diagonal)."""
    n = S.shape[0]
    agg = -np.ones(n, dtype=np.int64)
    indptr, indices = S.indptr, S.indices
    n_agg = 0
    for i in range(n):  # pass 1: a root and all its free neighbours
        if agg[i] >= 0:
            continue
        nbrs = indices[indptr[i] : indptr[i + 1]]
        if np.all(agg[nbrs] < 0):
            agg[i] = n_agg
            agg[nbrs] = n_agg
            n_agg += 1
    for i in range(n):  # pass 2: join a neighbouring aggregate
        if agg[i] >= 0:
            continue
        nbrs = indices[indptr[i] : indptr[i + 1]]
        joined = agg[nbrs][agg[nbrs] >= 0]
        if joined.size:
            agg[i] = joined[0]
        else:
            agg[i] = n_agg
            n_agg += 1
    return agg, n_agg


class SmoothedAggregationAMG:
    """Scalar smoothed-aggregation AMG, V(1,1) cycle with Gauss-Seidel (forward pre, backward post)."""

    def __init__(self, A, theta=0.08, coarse_size=300, max_levels=12):
        self.levels = []
        A = A.tocsr()
        while A.shape[0] > coarse_size and len(self.levels) < max_levels:
            d = np.abs(A.diagonal())
            M = abs(A).tocoo()
            strong = (M.row != M.col) & (M.data >= theta * np.sqrt(d[M.row] * d[M.col]))
            S = sp.csr_matrix((np.ones(strong.sum()), (M.row[strong], M.col[strong])), shape=A.shape)
            S = ((S + S.T) > 0).astype(float).tocsr()
            agg, n_agg = _aggregate(S)
            if n_agg >= A.shape[0]:
                break
            T = sp.csr_matrix((np.ones(A.shape[0]), (np.arange(A.shape[0]), agg)), shape=(A.shape[0], n_agg))
            Dinv_A = sp.diags(1.0 / A.diagonal()) @ A
            rho = abs(spla.eigs(Dinv_A, k=1, which='LM', return_eigenvectors=False, maxiter=200, tol=1e-2)[0])
            P = (T - (4.0 / 3.0 / rho) * (Dinv_A @ T)).tocsr()
            R = P.T.tocsr()
            self.levels.append(dict(A=A, P=P, R=R, L=sp.tril(A, format='csr'), U=sp.triu(A, format='csr')))
            A = (R @ A @ P).tocsr()
        self.coarse = spla.splu(A.tocsc())

    def _cycle(self, lvl, b):
        if lvl == len(self.levels):
            return self.coarse.solve(b)
        L = self.levels[lvl]
        A = L['A']
        x = spla.spsolve_triangular(L['L'], b, lower=True)
        r = b - A @ x
        x += L['P'] @ self._cycle(lvl + 1, L['R'] @ r)
        r = b - A @ x
        x += spla.spsolve_triangular(L['U'], r, lower=False)
        return x

    def solve(self, b):
        return self._cycle(0, np.asarray(b, dtype=float))


def vcycle_reduction(A, M, b, n_cycles=10):
    """Residual reduction of the first cycle and the average per cycle over n_cycles (x0 = 0)."""
    x = np.zeros_like(b)
    r0 = np.linalg.norm(b)
    factors = []
    r_prev = r0
    for _ in range(n_cycles):
        x += M(b - A @ x)
        r = np.linalg.norm(b - A @ x)
        factors.append(r / r_prev)
        r_prev = r
    return factors[0], (r_prev / r0) ** (1.0 / n_cycles)


# ------------------------------------------------------------------ FS_UPG preconditioner


class FSUPG:
    """Block lower-triangular FS_UPG preconditioner of the dumped system.

    1. flow stage:   x_P = M_P^-1 r_P
    2. displacement: r_U -= A_UP x_P, r_G -= A_GP x_P;
                     x_U = S_U^-1 (r_U - A_UG D_GG^-1 r_G),  S_U = A_UU - A_UG D_GG^-1 A_GU
                     x_G = D_GG^-1 (r_G - A_GU x_U)
    D_GG is the 3x3 block diagonal of A_GG (one block per fault cell).
    """

    def __init__(self, ls, p_solve, u_stage='exact'):
        self.ls, self.p_solve = ls, p_solve
        U, G, P = ls.U, ls.G, ls.P
        self.A_UP, self.A_GP = ls.block(U, P), ls.block(G, P)
        A_UU = ls.block(U, U)
        if G.size:
            A_GG = ls.block(G, G)
            nf = G.size // N_DIM
            blocks = np.stack(
                [A_GG[N_DIM * c : N_DIM * c + N_DIM, N_DIM * c : N_DIM * c + N_DIM].toarray() for c in range(nf)]
            )
            self.Dinv = sp.block_diag(np.linalg.inv(blocks), format='csr')
            self.A_UG, self.A_GU = ls.block(U, G), ls.block(G, U)
            S_U = (A_UU - self.A_UG @ self.Dinv @ self.A_GU).tocsc()
        else:
            S_U = A_UU.tocsc()
        if u_stage == 'exact':
            self.u_solve = spla.splu(S_U).solve
        else:
            self.u_solve = spla.spilu(S_U, drop_tol=1e-4, fill_factor=10).solve

    def __call__(self, r):
        ls = self.ls
        x = np.zeros_like(r)
        x_p = self.p_solve(r[ls.P])
        x[ls.P] = x_p
        r_u = r[ls.U] - self.A_UP @ x_p
        if ls.G.size:
            r_g = r[ls.G] - self.A_GP @ x_p
            x_u = self.u_solve(r_u - self.A_UG @ (self.Dinv @ r_g))
            x[ls.G] = self.Dinv @ (r_g - self.A_GU @ x_u)
        else:
            x_u = self.u_solve(r_u)
        x[ls.U] = x_u
        return x


def gmres_right(A, b, M, rtol=1e-6, restart=50, maxiter=200):
    """Right-preconditioned GMRES, so that the tolerance applies to the true residual."""
    n = A.shape[0]
    AM = spla.LinearOperator((n, n), matvec=lambda y: A @ M(y), dtype=float)
    count = [0]
    y, info = spla.gmres(
        AM, b, rtol=rtol, restart=restart, maxiter=maxiter, callback=lambda _: count.__setitem__(0, count[0] + 1),
        callback_type='pr_norm',
    )
    x = M(y)
    return x, count[0], rel(A @ x, b), info


# ------------------------------------------------------------------ driver


def analyse(folder, k, p_stages, u_stage, scale_rows=False):
    ls = LinearSystem(folder, k, scale_rows)
    print(f'\n=== {ls.label}  {ls.meta}  n={ls.A.shape[0]} (P {ls.P.size}, U {ls.U.size}, G {ls.G.size})')

    x = direct_solve(ls.A, ls.b)
    print(f'  direct: ||b-Ax||/||b|| = {rel(ls.A @ x, ls.b):.2e}')
    for name, idx in (('P', ls.P), ('U', ls.U), ('G', ls.G)):
        if idx.size:
            print(f'    run FS-CPR solution vs direct, {name}: {rel(ls.x_run[idx], x[idx]):.2e}')

    App = ls.block(ls.P, ls.P)
    s = flow_block_report(ls, App)

    p_solvers = {}
    rng = np.random.default_rng(0)
    b_rand = rng.standard_normal(App.shape[0])
    for stage in p_stages:
        if stage == 'exact':
            p_solvers[stage] = spla.splu(App.tocsc()).solve
        elif stage == 'sa':
            amg = SmoothedAggregationAMG(App)
            p_solvers[stage] = amg.solve
        elif stage == 'sa_sym':
            amg_sym = SmoothedAggregationAMG(sp.diags(s) @ App)
            p_solvers[stage] = lambda r, amg_sym=amg_sym: amg_sym.solve(s * r)
        else:
            raise ValueError(stage)
        if stage != 'exact':
            first, avg = vcycle_reduction(App, p_solvers[stage], ls.b[ls.P])
            first_r, avg_r = vcycle_reduction(App, p_solvers[stage], b_rand)
            print(
                f'  P V-cycle [{stage}]: residual factor rhs {first:.3f} (1st), {avg:.3f} (avg of 10); '
                f'random rhs {first_r:.3f}, {avg_r:.3f}'
            )

    for stage, p_solve in p_solvers.items():
        M = FSUPG(ls, p_solve, u_stage)
        xg, it, res, info = gmres_right(ls.A, ls.b, M)
        print(
            f'  GMRES + FS_UPG [P {stage}, U {u_stage}]: {it} iterations, ||b-Ax||/||b|| {res:.1e}, '
            f'diff to direct {rel(xg, x):.1e}{"" if info == 0 else f" (info {info})"}'
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--k', default=None, help='comma list of dump indices (default: all)')
    ap.add_argument('--p-stage', default='exact,sa,sa_sym')
    ap.add_argument('--u-stage', default='exact', choices=('exact', 'ilu'))
    ap.add_argument('--scale-rows', action='store_true', help='equilibrate rows as engine.scale_rows does')
    args = ap.parse_args()
    for folder in args.dirs:
        with open(os.path.join(folder, 'index.json')) as f:
            ks = [d['k'] for d in json.load(f)['dumps']]
        if args.k is not None:
            ks = [int(v) for v in args.k.split(',') if int(v) in ks]
        for k in ks:
            analyse(folder, k, args.p_stage.split(','), args.u_stage, args.scale_rows)


if __name__ == '__main__':
    main()
