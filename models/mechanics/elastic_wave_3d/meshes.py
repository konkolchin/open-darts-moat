"""gmsh meshes of the box [0, L]^3 split at z = L/2 into two layers (conforming interface): structured hexahedra
('hex') or unstructured tetrahedra ('tet') of the size L/n along z and L/nxy along x and y."""

import os

import gmsh

BND_TAGS = {'BND_X-': 991, 'BND_X+': 992, 'BND_Y-': 993, 'BND_Y+': 994, 'BND_Z-': 995, 'BND_Z+': 996}
MATRIX_TAGS = (99991, 99992)  # lower (z < L/2), upper layer


def box_mesh(n: int, kind: str = 'hex', L: float = 1.0, nxy: int = None, mesh_dir: str = None) -> str:
    mesh_dir = mesh_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'meshes')
    nxy = nxy or n
    fn = os.path.join(mesh_dir, f'box_{kind}_{nxy}x{nxy}x{n}.msh')
    if os.path.isfile(fn):
        return fn
    os.makedirs(mesh_dir, exist_ok=True)
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    occ, geo = gmsh.model.occ, gmsh.model
    D = (L * nxy / n, L * nxy / n, L)  # meshed isotropically, then stretched along x and y
    occ.fragment([(3, occ.addBox(0, 0, 0, D[0], D[1], L / 2))], [(3, occ.addBox(0, 0, L / 2, D[0], D[1], L / 2))])
    occ.synchronize()
    e = 1e-6 * L
    for i, tag in enumerate(BND_TAGS.values()):  # faces x-, x+, y-, y+, z-, z+
        b = [-e] * 3 + [d + e for d in D]
        b[i // 2], b[i // 2 + 3] = (i % 2) * D[i // 2] - e, (i % 2) * D[i // 2] + e
        geo.addPhysicalGroup(2, [t for _, t in geo.getEntitiesInBoundingBox(*b, dim=2)], tag)
    for k, (_, v) in enumerate(sorted(geo.getEntities(3), key=lambda dv: occ.getCenterOfMass(*dv)[2])):
        geo.addPhysicalGroup(3, [v], MATRIX_TAGS[k])
    gmsh.option.setNumber('Mesh.MeshSizeMax', L / n)
    gmsh.option.setNumber('Mesh.MeshSizeMin', L / n)
    if kind == 'hex':
        for _, c in geo.getEntities(1):
            geo.mesh.setTransfiniteCurve(c, round(occ.getMass(1, c) * n / L) + 1)
        for _, s in geo.getEntities(2):
            geo.mesh.setTransfiniteSurface(s)
        for _, v in geo.getEntities(3):
            geo.mesh.setTransfiniteVolume(v)
        gmsh.option.setNumber('Mesh.RecombineAll', 1)
    geo.mesh.generate(3)
    geo.mesh.affineTransform([n / nxy, 0, 0, 0, 0, n / nxy, 0, 0, 0, 0, 1, 0])
    gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
    gmsh.write(fn)
    gmsh.finalize()
    return fn
