"""Reproduce eval_stresses_and_velocities' total stress with the old (adj_matrix_offset) and the
fixed (non-fault face offset) indexing at the equilibrium state of a THM_vs_nucleus_of_strain case.

usage (from the model folder): python stress_index_analysis.py <case> <out.npz>
"""
import sys
import numpy as np
import main
import darts.models.thmc_model as tm
from darts.discretizer import elem_loc

case, out = sys.argv[1], sys.argv[2]
orig_reinit = tm.THMCModel.reinit
ND, NSYM, MAT_FRAC = 3, 6, 2


def probe(self, *a, **k):
    orig_reinit(self, *a, **k)  # runs write_to_vtk -> engine.eval_stresses_and_velocities (fixed)
    r, e = self.reservoir, self.physics.engine
    dm, d, em = r.discr_mesh, r.discr, r.mesh
    n_mat = dm.region_ranges[elem_loc.MATRIX][1]
    off = np.array(dm.adj_matrix_offset)
    adj = np.array(dm.adj_matrix)
    ctype = np.array([c.type for c in dm.conns])
    bm = np.array(em.block_m, copy=False)
    bp = np.array(em.block_p, copy=False)
    n_res, n_blocks = em.n_res_blocks, em.n_blocks
    sa = np.array(d.stress_approx)
    trac = -(np.array(e.hooke_forces) + np.array(e.biot_forces))
    if hasattr(e, 'thermal_forces') and len(e.thermal_forces) == len(trac):
        trac -= np.array(e.thermal_forces)
    eng = -np.array(e.total_stresses, copy=False)[:NSYM * n_mat].reshape(-1, NSYM)

    is_frac_face = ctype[adj] == MAT_FRAC
    nf = np.array([np.count_nonzero(~is_frac_face[off[i]:off[i + 1]]) for i in range(n_mat)])
    face_off = np.concatenate([[0], np.cumsum(nf)])
    starts = np.searchsorted(bm, np.arange(n_mat))

    def stress(old):
        s = np.full((n_mat, NSYM), np.nan)
        cnt = np.zeros(n_mat, int)
        oob = np.zeros(n_mat, bool)
        for i in range(n_mat):
            c, face, t = starts[i], 0, []
            while c < len(bm) and bm[c] == i:
                if n_res <= bp[c] < n_blocks:
                    c += 1
                    continue
                if not old and is_frac_face[off[i] + face]:
                    c += 2
                    face += 1
                    continue
                t.append(trac[ND * c:ND * c + ND])
                c += 1
                face += 1
            t = np.concatenate(t)
            n = len(t) // ND
            cnt[i] = n
            base = NSYM * ND * (off[i] if old else face_off[i])
            for comp in range(NSYM):
                lo = base + comp * ND * n
                hi = lo + ND * n
                if hi > len(sa):
                    oob[i] = True
                    continue
                s[i, comp] = sa[lo:hi] @ t
        return -s, cnt, oob

    s_new, cnt_new, _ = stress(old=False)
    s_old, cnt_old, oob_old = stress(old=True)
    cen = np.array([np.array(c.values) for c in dm.centroids])[:n_mat]
    print('ANALYSIS max |python fixed - engine| =', np.nanmax(np.abs(s_new - eng)),
          ' max |engine| =', np.abs(eng).max())
    print('ANALYSIS cells with old counter != faces:', int(np.count_nonzero(cnt_old != nf)),
          ' old reads past the end in cells:', int(oob_old.sum()),
          ' first shifted cell:', int(np.argmax(off[:n_mat] != face_off[:n_mat])))
    np.savez(out, s_new=s_new, s_old=s_old, eng=eng, cen=cen, off=off[:n_mat + 1], face_off=face_off,
             nf=nf, cnt_old=cnt_old, cnt_new=cnt_new, oob_old=oob_old, n_sa=len(sa),
             frac_cells=np.unique(np.nonzero([is_frac_face[off[i]:off[i + 1]].any() for i in range(n_mat)])[0]))
    raise SystemExit(0)


tm.THMCModel.reinit = probe
main.run(model_folder=case, plot_vtk_timesteps=[])
