"""Checks of the per-cell rock properties read from a mesh file (rock_props.py).

1. heter_k0_2D_rock_file reads, from a file with its cells shuffled, the per-tag values of heter_k0_2D written
   per cell: both cases must give the discretizer and the engine the same cell properties, to the bit.
2. The same case reads a smooth heterogeneous field: every cell gets the value at its own centroid.
3. rock_props.map_to_cells: 'match' refuses a file off the mesh; 'nearest' and 'linear' map from another grid.
4. A .msh file with $ElementData written by gmsh over the volume elements only reads like the .vtu.

Run from the model folder: python check_rock_props_file.py
"""
import os
import sys

import meshio
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)
sys.path.insert(0, BASE_DIR)

from main import generate_unstructured_mesh  # noqa: E402
from model import Model  # noqa: E402
from rock_props import VOLUME_TYPES, map_to_cells, read_cell_fields  # noqa: E402
from set_case import set_input_data  # noqa: E402

REF_CASE, FILE_CASE = 'heter_k0_2D', 'heter_k0_2D_rock_file'


def init_model(case, idata):
    generate_unstructured_mesh(case, idata=idata)
    m = Model(model_folder=case, idata=idata, generate_mesh=True, solver_type='superlu')
    m.init()
    return m


def cell_arrays(m):
    """The per-cell properties as the discretizer and the engine hold them."""
    r = m.reservoir
    out = {name: np.array([v.values for v in getattr(r.discr, name)])
           for name in ('perms', 'biots', 'stfs', 'heat_conductions', 'thermal_expansions')}
    n = r.n_matrix
    out['poro'] = np.array(r.mesh.poro, copy=False)[:n].copy()
    out['rock_compressibility'] = np.array(r.mesh.rock_compressibility, copy=False)[:n].copy()
    out['heat_capacity'] = np.array(r.mesh.heat_capacity, copy=False)[:n].copy()
    out['centroids'] = np.array([c.values for c in r.centroids[:n]])
    return out


def write_props_file(idata_ref, idata_file, fields_of_centroid=None, seed=0):
    """Write idata_file.other.rock_props_file on the case's mesh, its volume cells in a random order: the
    per-tag values of idata_ref per cell, with the fields of fields_of_centroid(centroids) on top."""
    generate_unstructured_mesh(FILE_CASE, idata=idata_file)
    mesh_file = os.path.join(BASE_DIR, idata_file.other.mesh_root, idata_file.other.mesh_dir, 'mesh.msh')
    m = meshio.read(mesh_file)
    blocks = [i for i, b in enumerate(m.cells) if b.type in VOLUME_TYPES]
    cells = [(m.cells[i].type, m.cells[i].data) for i in blocks]
    tags = np.concatenate([m.cell_data['gmsh:physical'][i] for i in blocks])
    tag_index = np.array([list(idata_ref.mesh.matrix_tags).index(t) for t in tags])
    rock = idata_ref.rock
    n_tags = len(idata_ref.mesh.matrix_tags)
    tag_vals = lambda v: np.broadcast_to(np.asarray(v, dtype=float), (n_tags,))  # noqa: E731
    # permeability as three components (kx, ky, kz): the vertical one is a tenth of the horizontal
    data = {'PERM': np.column_stack([tag_vals(k) for k in (rock.permx, rock.permy, rock.permz)])[tag_index]}
    per_tag = {'PORO': rock.porosity, 'YOUNG': rock.E, 'POISSON': rock.nu, 'BIOT': rock.biot,
               'HCAP': rock.heat_capacity, 'RCOND': rock.thermal_conductivity, 'ALPHA': rock.th_expn_orig}
    data.update({k: tag_vals(v)[tag_index] for k, v in per_tag.items()})
    centroids = np.vstack([m.points[c].mean(axis=1) for _, c in cells])
    if fields_of_centroid is not None:
        data.update(fields_of_centroid(centroids))
    # one block per cell type, each shuffled: the reader must not rely on the order
    rng = np.random.default_rng(seed)
    out_cells, out_data, start = [], {k: [] for k in data}, 0
    for ctype, conn in cells:
        idx = start + rng.permutation(len(conn))
        out_cells.append((ctype, np.asarray(conn)[idx - start]))
        for k in data:
            out_data[k].append(data[k][idx])
        start += len(conn)
    path = os.path.join(BASE_DIR, idata_file.other.rock_props_file)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    meshio.write(path, meshio.Mesh(m.points, out_cells, cell_data=out_data))
    return path


def check(name, ok):
    print('%-74s %s' % (name, 'OK' if ok else 'FAILED'))
    return ok


def main():
    results = []

    # 1. the per-tag values written per cell give the same cell properties as the per-tag path
    idata_ref, idata_file = set_input_data(REF_CASE), set_input_data(FILE_CASE)
    ref = cell_arrays(init_model(REF_CASE, idata_ref))
    write_props_file(set_input_data(REF_CASE), idata_file)
    got = cell_arrays(init_model(FILE_CASE, idata_file))
    for name in ref:
        results.append(check('1. per-tag values from a shuffled file: %s identical' % name,
                             ref[name].shape == got[name].shape and np.array_equal(ref[name], got[name])))

    # 2. a smooth field: each cell gets the value at its own centroid
    def field(c):
        x, z = c[:, 0], c[:, 2]
        return {'PERM': 10. ** (2. + np.sin(x / 700.) + np.cos(z / 90.)), 'PORO': 0.15 + 0.05 * np.sin(z / 50.)}
    idata_file = set_input_data(FILE_CASE)
    write_props_file(set_input_data(REF_CASE), idata_file, fields_of_centroid=field, seed=1)
    got = cell_arrays(init_model(FILE_CASE, idata_file))
    expected = field(got['centroids'])
    results.append(check('2. smooth field: permeability at each cell centroid (kx = ky = kz)',
                         np.allclose(got['perms'][:, [0, 4, 8]], expected['PERM'][:, None], rtol=1e-9, atol=0.)))
    results.append(check('2. smooth field: porosity at each cell centroid',
                         np.allclose(got['poro'], expected['PORO'], rtol=1e-9, atol=0.)))

    # 3. the mapping rules on their own
    g = np.stack(np.meshgrid(np.arange(5.), np.arange(4.), np.arange(3.), indexing='ij'), -1).reshape(-1, 3)
    vals = {'v': g @ np.array([1., 10., 100.])}
    sizes = np.ones(len(g))
    order = np.random.default_rng(2).permutation(len(g))
    m = map_to_cells(g[order], sizes[order], {'v': vals['v'][order]}, g, 'match')
    results.append(check('3. match: shuffled source on the same centroids', np.array_equal(m['v'], vals['v'])))
    try:
        map_to_cells(g + 0.4, sizes, vals, g, 'match')
        results.append(check('3. match: source off the mesh is refused', False))
    except ValueError:
        results.append(check('3. match: source off the mesh is refused', True))
    # nearest source centroids (1, 2, 1), (3, 0, 2) and, outside the grid, its corner (4, 3, 2)
    q = np.array([[1.2, 2.1, 0.9], [3.4, 0.4, 1.6], [10., 10., 10.]])
    m = map_to_cells(g, sizes, vals, q, 'nearest')
    results.append(check('3. nearest: value of the nearest source centroid',
                         np.array_equal(m['v'], np.array([121., 203., 234.]))))
    m = map_to_cells(g, sizes, vals, q, 'linear')
    results.append(check('3. linear: exact for a linear field inside, nearest outside',
                         np.allclose(m['v'][:2], q[:2] @ np.array([1., 10., 100.])) and m['v'][2] == 234.))

    # 4. gmsh $ElementData over the volume elements only (meshio cannot read it)
    mesh_file = os.path.join(BASE_DIR, idata_file.other.mesh_root, idata_file.other.mesh_dir, 'mesh.msh')
    out_file = os.path.join(os.path.dirname(mesh_file), 'rock_props_elementdata.msh')
    results.append(check('4. .msh with $ElementData on the volume elements: 3-component field read back',
                         check_msh(mesh_file, out_file)))

    n_ok = sum(bool(r) for r in results)
    print('%d of %d checks passed' % (n_ok, len(results)))
    return len(results) - n_ok


def check_msh(mesh_file, out_file):
    """Write a field of the centroid as gmsh $ElementData over the 3D elements of mesh_file and read it back."""
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    gmsh.open(mesh_file)
    node_tags, coords, _ = gmsh.model.mesh.getNodes()
    xyz = np.empty((int(node_tags.max()) + 1, 3))
    xyz[node_tags] = coords.reshape(-1, 3)
    tags, values = [], []
    for etype, etags, enodes in zip(*gmsh.model.mesh.getElements(dim=3)):
        n_nodes = gmsh.model.mesh.getElementProperties(etype)[3]
        c = xyz[np.asarray(enodes).reshape(-1, n_nodes)].mean(axis=1)
        tags += np.asarray(etags).tolist()
        values += np.column_stack([1e-3 * c[:, 0], 1e-3 * c[:, 1], 1e-3 * c[:, 2]]).tolist()
    v = gmsh.view.add('PERM')
    gmsh.view.addModelData(v, 0, gmsh.model.getCurrent(), 'ElementData', tags, values, numComponents=3)
    gmsh.option.setNumber('PostProcessing.SaveMesh', 1)
    gmsh.view.write(v, out_file)
    gmsh.finalize()
    centroids, _, fields = read_cell_fields(out_file, ['PERM'])
    return np.allclose(fields['PERM'], 1e-3 * centroids, rtol=1e-12, atol=0.)


if __name__ == '__main__':
    sys.exit(main())
