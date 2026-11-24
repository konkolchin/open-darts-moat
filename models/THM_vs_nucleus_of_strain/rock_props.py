"""Per-cell rock properties read from the cell data of a mesh file (.vtu, .vtk, or .msh with $ElementData).

A case names the file and the fields (cases/base.py):

    idata.other.rock_props_file = 'meshes/props.vtu'               # relative to the model folder
    idata.other.rock_props_fields = {'perm': 'PERM', 'porosity': 'PORO', 'E': 'YOUNG'}
    idata.other.rock_props_mapping = 'match'                       # or 'nearest', 'linear'

The keys of rock_props_fields are idata.rock attributes (CELL_PROPS); 'perm' sets permx, permy and permz
together. The values are the file's cell-data names. The file must use the model's units: mD, bar for E,
kJ/m3/K for heat_capacity, kJ/m/day/K for thermal_conductivity, 1/K for th_expn_orig (linear).

The discretizer orders the cells by region, not as the file does, so the file cells are found by their
centroids:
  'match'   the file holds the simulation mesh (any cell order): every model cell must have a file cell
            within a tenth of that cell's size, and no file cell may serve two model cells;
  'nearest' any grid: each model cell takes the value of the file cell with the nearest centroid;
  'linear'  any grid: linear interpolation between the file cell centroids, nearest outside their hull.
"""
import numpy as np
import meshio
from scipy.spatial import cKDTree

VOLUME_TYPES = ('tetra', 'wedge', 'hexahedron', 'pyramid')

# idata.rock attributes a file may set per cell; the rest of idata.rock stays as the case sets it
CELL_PROPS = ('porosity', 'permx', 'permy', 'permz', 'E', 'nu', 'biot', 'heat_capacity', 'thermal_conductivity',
              'th_expn_orig')

MAPPINGS = ('match', 'nearest', 'linear')


def read_cell_fields(filename, field_names):
    """Centroids (n, 3), sizes (n,) and the named cell fields of the volume cells of a mesh file.

    The centroid is the mean of the cell's nodes and the size its largest bounding-box edge; fields with
    more than one component keep them as columns.
    """
    if filename.lower().endswith('.msh'):
        return _read_msh_fields(filename, field_names)
    m = meshio.read(filename)
    blocks = [i for i, block in enumerate(m.cells) if block.type in VOLUME_TYPES]
    if not blocks:
        raise ValueError('%s has no volume cells (%s)' % (filename, ', '.join(VOLUME_TYPES)))
    nodes = [m.points[m.cells[i].data] for i in blocks]
    centroids = np.vstack([xyz.mean(axis=1) for xyz in nodes])
    sizes = np.concatenate([np.ptp(xyz, axis=1).max(axis=1) for xyz in nodes])
    fields = {}
    for name in field_names:
        if name not in m.cell_data:
            raise KeyError('%s has no cell field %r; it has %s' % (filename, name, sorted(m.cell_data)))
        fields[name] = np.concatenate([np.asarray(m.cell_data[name][i], dtype=float) for i in blocks])
    return centroids, sizes, fields


def _read_msh_fields(filename, field_names):
    """read_cell_fields for a gmsh file whose fields are $ElementData views over its 3D elements.

    Read with the gmsh API, not meshio: gmsh writes $ElementData for the elements it was given, usually the
    volume ones only, and meshio refuses data that does not cover every element block.
    """
    import gmsh
    initialized = gmsh.isInitialized()
    if not initialized:
        gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    try:
        gmsh.open(filename)
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        xyz = np.empty((int(node_tags.max()) + 1, 3))
        xyz[node_tags] = coords.reshape(-1, 3)
        elem_tags, centroids, sizes = [], [], []
        for etype, etags, enodes in zip(*gmsh.model.mesh.getElements(dim=3)):
            n_nodes = gmsh.model.mesh.getElementProperties(etype)[3]
            pts = xyz[np.asarray(enodes).reshape(-1, n_nodes)]
            elem_tags.append(np.asarray(etags))
            centroids.append(pts.mean(axis=1))
            sizes.append(np.ptp(pts, axis=1).max(axis=1))
        if not elem_tags:
            raise ValueError('%s has no volume elements' % filename)
        elem_tags = np.concatenate(elem_tags)
        views = {gmsh.option.getString('View[%d].Name' % gmsh.view.getIndex(v)): v for v in gmsh.view.getTags()}
        fields = {}
        for name in field_names:
            if name not in views:
                raise KeyError('%s has no $ElementData field %r; it has %s' % (filename, name, sorted(views)))
            data_type, tags, data, _, n_comp = gmsh.view.getModelData(views[name], 0)
            if data_type != 'ElementData':
                raise ValueError('field %r of %s is %s, not ElementData' % (name, filename, data_type))
            by_tag = dict(zip(np.asarray(tags).tolist(), data))
            missing = set(elem_tags.tolist()) - set(by_tag)
            if missing:
                raise ValueError('field %r of %s misses %d of %d volume elements'
                                 % (name, filename, len(missing), len(elem_tags)))
            values = np.array([by_tag[t] for t in elem_tags.tolist()], dtype=float)
            fields[name] = values[:, 0] if n_comp == 1 else values
        return np.vstack(centroids), np.concatenate(sizes), fields
    finally:
        if not initialized:
            gmsh.finalize()


def map_to_cells(src_centroids, src_sizes, src_fields, dst_centroids, mapping='match'):
    """The src cell fields at the dst cells, by the rule of `mapping` (see the module docstring)."""
    if mapping not in MAPPINGS:
        raise ValueError('rock_props_mapping must be one of %s, got %r' % (MAPPINGS, mapping))
    if mapping == 'linear':
        from scipy.interpolate import LinearNDInterpolator
        idx = cKDTree(src_centroids).query(dst_centroids)[1]
        out = {}
        for name, values in src_fields.items():
            v = LinearNDInterpolator(src_centroids, values)(dst_centroids)
            outside = np.isnan(v).any(axis=1) if v.ndim > 1 else np.isnan(v)
            v[outside] = values[idx[outside]]
            out[name] = v
        return out
    dist, idx = cKDTree(src_centroids).query(dst_centroids)
    if mapping == 'match':
        far = dist > 0.1 * src_sizes[idx]
        if far.any():
            i = np.flatnonzero(far)[0]
            raise ValueError("%d of %d cells have no file cell at their centroid (cell %d at %s: nearest %.3g m "
                             "away); the file is not on the simulation mesh, use rock_props_mapping = 'nearest' "
                             "or 'linear'" % (far.sum(), len(dist), i, np.round(dst_centroids[i], 1), dist[i]))
        if np.unique(idx).size != idx.size:
            raise ValueError('several cells match the same file cell; the file is not on the simulation mesh')
    return {name: values[idx] for name, values in src_fields.items()}


def expand_per_tag(rock, cell_tags, matrix_tags):
    """Turn the CELL_PROPS of idata.rock given per matrix tag (one value per tag, in matrix_tags order) into
    one value per cell; scalars and arrays of another length are left as they are."""
    matrix_tags = [int(t) for t in matrix_tags]
    tags, inverse = np.unique(cell_tags, return_inverse=True)
    missing = sorted(set(tags.tolist()) - set(matrix_tags))
    if missing:
        raise ValueError('cells with tags outside matrix_tags %s: %s' % (matrix_tags, missing))
    cell_index = np.array([matrix_tags.index(t) for t in tags.tolist()])[inverse]
    for prop in CELL_PROPS:
        val = getattr(rock, prop, None)
        if val is not None and not np.isscalar(val) and len(val) == len(matrix_tags):
            setattr(rock, prop, np.asarray(val, dtype=float)[cell_index])


def set_rock_from_fields(rock, fields, field_map):
    """Set the idata.rock attributes of field_map (attribute -> file field name) from the mapped fields."""
    for prop, name in field_map.items():
        values = fields[name]
        if prop == 'perm':
            # one value (isotropic), three (kx, ky, kz) or a 3x3 tensor in nine columns (its diagonal)
            if values.ndim == 1 or values.shape[1] == 1:
                rock.permx = rock.permy = rock.permz = values.reshape(-1)
            elif values.shape[1] in (3, 9):
                cols = (0, 1, 2) if values.shape[1] == 3 else (0, 4, 8)
                rock.permx, rock.permy, rock.permz = (values[:, c].copy() for c in cols)
            else:
                raise ValueError('perm field %r has %d components; 1, 3 or 9 expected' % (name, values.shape[1]))
        elif prop in CELL_PROPS:
            if values.ndim > 1 and values.shape[1] != 1:
                raise ValueError('field %r for %s has %d components, one expected' % (name, prop, values.shape[1]))
            setattr(rock, prop, values.reshape(-1))
        else:
            raise ValueError('rock_props_fields key %r is not one of %s' % (prop, ('perm',) + CELL_PROPS))
