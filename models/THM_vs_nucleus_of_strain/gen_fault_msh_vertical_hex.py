import gmsh
import math
import os

import numpy as np

# same defaults as the tetrahedral generator, so a case can switch between the two
from gen_fault_msh_no_damage_zone import (DOMAIN_W, DOMAIN_H, LAYER_DY, RESERVOIR_THICKNESS,
                                          FAULT_OFFSET, DEPTH_SHIFT, MESH_LC)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FINE = 0.1  # cell size at the fault and over its depth range, as a fraction of mesh_lc


def graded_sizes(length, h_from, h_to):
    """
    Cell sizes [m] along an interval of `length`: growing geometrically from h_from at its
    start to about h_to at its end, scaled to sum to `length`. An interval no longer than
    the larger size, or equal sizes, gives uniform cells of the smaller one.
    """
    h_min = min(h_from, h_to)
    if length <= max(h_from, h_to) or abs(h_to - h_from) < 1e-9 * length:
        n = max(1, round(length / h_min))
        return np.full(n, length / n)
    # sum of h_from * r**k over n cells is length when the last cell h_from * r**(n-1) is h_to
    r = (length - h_from) / (length - h_to)
    n = max(1, round(math.log(h_to / h_from) / math.log(r)) + 1)
    sizes = h_from * r ** np.arange(n)
    return sizes * length / sizes.sum()


def gen_fault_msh_vertical_hex(fault=False, mesh_dir='no_damage_zone', mesh_root='results',
                               domain_w=DOMAIN_W, domain_h=DOMAIN_H, layer_dy=LAYER_DY,
                               reservoir_thickness=RESERVOIR_THICKNESS, fault_offset=FAULT_OFFSET,
                               depth_shift=DEPTH_SHIFT, mesh_lc=MESH_LC, x_refine=1.0, z_refine=1.0, *,
                               bnd_tags, matrix_tags, fault_tag):
    """
    Generate the simulation mesh (fault=False) or its fault-tagged twin (fault=True) of a
    box with a vertical fault (dip 90 degrees) at x = domain_w / 2, meshed with hexahedra.
    The geometry and the parameters are those of gen_fault_msh_no_damage_zone without the dip:
    the reservoir spans z in [D - a, D + b] west of the fault and [D - b, D + a] east of it
    (a + b = reservoir_thickness, b - a = fault_offset), and the buried fault spans z in
    [D - Lplus, D + Lplus].

    The section in the y = 0 plane is a grid of rectangles: x breaks at 0, the fault and
    domain_w; z breaks at the surface, the bottom, the fault tips and the reservoir top and
    bottom of both sides. Every z break runs across the whole width, so the cell faces of
    the two sides match on the fault for any offset. Cells are fine (FINE * mesh_lc) at the
    fault and over its depth range, and grow geometrically to mesh_lc towards the domain
    sides, the surface and the bottom. The section is extruded along y in layers of
    layer_dy; each extrusion step has explicit layer heights, so all cells are hexahedra.

    :param mesh_lc: far-field cell size [m].
    :param x_refine: divides the x cell size at the fault (FINE * mesh_lc); the cells still grow to
        mesh_lc towards the domain sides, so only the cells near the fault get finer.
    :param z_refine: divides all z cell sizes, over the fault depth range and away from it.
    The other parameters: see gen_fault_msh_no_damage_zone.
    """
    gmsh.initialize()
    # gmsh's own output goes to a .log file next to the mesh (written below)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.logger.start()
    gmsh.model.add("vertical_fault_hex")
    geo = gmsh.model.geo

    W, H = domain_w, domain_h
    T = 5000.0 + depth_shift  # total thickness; the free surface stays at z = 0 (see gen_fault_msh_no_damage_zone)
    D = 2500.0 + depth_shift  # reservoir and fault mid-depth
    Z1, Z2 = 0.0, T
    a = (reservoir_thickness - fault_offset) / 2.0
    b = (reservoir_thickness + fault_offset) / 2.0
    Lplus = b + 200.0  # the fault extends 200 m beyond the deepest/shallowest reservoir boundary
    x_fault = W / 2.0
    h_fine_x = FINE * mesh_lc / x_refine  # x cell size at the fault
    h_fine_z, lc_z = FINE * mesh_lc / z_refine, mesh_lc / z_refine  # z cell sizes over and away from the fault depth range
    tol = 1e-6 * max(W, T)
    n_extrude = int(round(H / layer_dy))

    print(f"reservoir (west of the fault): top={D - a:g} bottom={D + b:g} m")
    print(f"reservoir (east of the fault): top={D - b:g} bottom={D + a:g} m")
    print(f"reservoir thickness={reservoir_thickness:g} m, fault offset={fault_offset:g} m")
    print(f"vertical fault at x={x_fault:g} m, z range=[{D - Lplus:g}, {D + Lplus:g}] m")

    # x intervals: graded towards the fault from both sides
    x_parts = [(0.0, x_fault, graded_sizes(x_fault, mesh_lc, h_fine_x)),
               (x_fault, W, graded_sizes(W - x_fault, h_fine_x, mesh_lc))]
    # z intervals: fine over the fault depth range, graded to mesh_lc above and below it
    z_breaks = [Z1, D - Lplus, D + Lplus, Z2] + [D - a, D + b, D - b, D + a]
    z_breaks = sorted(z_breaks)
    z_breaks = [z for k, z in enumerate(z_breaks) if k == 0 or z - z_breaks[k - 1] > tol]
    z_parts = []
    for z0, z1 in zip(z_breaks[:-1], z_breaks[1:]):
        if z1 <= D - Lplus + tol:
            sizes = graded_sizes(z1 - z0, lc_z, h_fine_z)
        elif z0 >= D + Lplus - tol:
            sizes = graded_sizes(z1 - z0, h_fine_z, lc_z)
        else:
            sizes = graded_sizes(z1 - z0, h_fine_z, h_fine_z)
        z_parts.append((z0, z1, sizes))

    def layers(length, sizes):
        return [1] * len(sizes), list(np.cumsum(sizes) / length)

    # top edge of the section, x = 0 .. W at z = Z1, one curve per x interval
    point = geo.addPoint(0.0, 0.0, Z1)
    row = []
    for x0, x1, sizes in x_parts:
        n, heights = layers(x1 - x0, sizes)
        out = geo.extrude([(0, point)], x1 - x0, 0, 0, numElements=n, heights=heights)
        point, curve = out[0][1], out[1][1]
        row.append(curve)
    # rows of rectangles downwards; the curves of a row are extruded together, so the
    # vertical curve on the fault is shared by both sides
    for z0, z1, sizes in z_parts:
        n, heights = layers(z1 - z0, sizes)
        out = geo.extrude([(1, c) for c in row], 0, 0, z1 - z0, numElements=n, heights=heights, recombine=True)
        row = [out[4 * k][1] for k in range(len(row))]  # per curve: top curve, surface, two side curves
    geo.synchronize()

    # extrude the whole section along y at once, so neighbouring blocks share their faces
    section = gmsh.model.getEntities(2)
    geo.extrude(section, 0, H, 0, numElements=[n_extrude], recombine=True)
    geo.synchronize()

    LEFT, RIGHT = bnd_tags['BND_X-'], bnd_tags['BND_X+']
    FRONT, BACK = bnd_tags['BND_Y-'], bnd_tags['BND_Y+']
    TOP, BOT = bnd_tags['BND_Z-'], bnd_tags['BND_Z+']
    RESERVOIR, OVERBURDEN, UNDERBURDEN = matrix_tags

    # outer boundary faces and the fault, by their bounding boxes
    boundaries = {LEFT: [], RIGHT: [], FRONT: [], BACK: [], TOP: [], BOT: []}
    fault_surfaces = []
    for _, tag in gmsh.model.getEntities(2):
        x_min, y_min, z_min, x_max, y_max, z_max = gmsh.model.getBoundingBox(2, tag)
        on = lambda lo, hi, v: abs(lo - v) < tol and abs(hi - v) < tol
        if on(x_min, x_max, 0.0):
            boundaries[LEFT].append(tag)
        elif on(x_min, x_max, W):
            boundaries[RIGHT].append(tag)
        elif on(y_min, y_max, 0.0):
            boundaries[FRONT].append(tag)
        elif on(y_min, y_max, H):
            boundaries[BACK].append(tag)
        elif on(z_min, z_max, Z1):
            boundaries[TOP].append(tag)
        elif on(z_min, z_max, Z2):
            boundaries[BOT].append(tag)
        elif on(x_min, x_max, x_fault) and z_min > D - Lplus - tol and z_max < D + Lplus + tol:
            fault_surfaces.append(tag)
    for tag, name in [(LEFT, 'LEFT'), (RIGHT, 'RIGHT'), (FRONT, 'FRONT'), (BACK, 'BACK'), (TOP, 'TOP'), (BOT, 'BOT')]:
        gmsh.model.addPhysicalGroup(2, boundaries[tag], tag=tag, name=name)
    if fault:
        gmsh.model.addPhysicalGroup(2, fault_surfaces, tag=fault_tag, name="FAULT")

    # volumes by the side of the fault and the depth of their centre
    groups = {RESERVOIR: [], OVERBURDEN: [], UNDERBURDEN: []}
    for _, tag in gmsh.model.getEntities(3):
        x_min, _, z_min, x_max, _, z_max = gmsh.model.getBoundingBox(3, tag)
        x_c, z_c = 0.5 * (x_min + x_max), 0.5 * (z_min + z_max)
        top, bottom = (D - a, D + b) if x_c < x_fault else (D - b, D + a)
        groups[RESERVOIR if top < z_c < bottom else OVERBURDEN if z_c < top else UNDERBURDEN].append(tag)
    gmsh.model.addPhysicalGroup(3, groups[RESERVOIR], tag=RESERVOIR, name="RESERVOIR")
    gmsh.model.addPhysicalGroup(3, groups[OVERBURDEN], tag=OVERBURDEN, name="OVERBURDEN")
    gmsh.model.addPhysicalGroup(3, groups[UNDERBURDEN], tag=UNDERBURDEN, name="UNDERBURDEN")

    n_x = sum(len(s) for _, _, s in x_parts)
    n_z = sum(len(s) for _, _, s in z_parts)
    print(f"FAULT={fault_surfaces} RESERVOIR={groups[RESERVOIR]} OVERBURDEN={groups[OVERBURDEN]} "
          f"UNDERBURDEN={groups[UNDERBURDEN]}")
    print(f"hexahedra: {n_x} x {n_extrude} x {n_z} = {n_x * n_extrude * n_z} (x, y, z)")

    mesh_filename = os.path.join(BASE_DIR, mesh_root, mesh_dir, "mesh_fault.msh" if fault else "mesh.msh")
    os.makedirs(os.path.dirname(mesh_filename), exist_ok=True)
    log_filename = mesh_filename[:-len('.msh')] + '.log'

    gmsh.option.setNumber("Mesh.MshFileVersion", 2.1)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.write(mesh_filename)

    with open(log_filename, 'w') as f:
        f.write('\n'.join(gmsh.logger.get()) + '\n')
    gmsh.logger.stop()
    gmsh.finalize()
    print('mesh generation is completed:', mesh_filename)


if __name__ == '__main__':
    # mesh.msh       : simulation mesh (no fault physical group)
    # mesh_fault.msh : same mesh with the fault surfaces tagged FAULT, used for post-processing (see fault.py)
    from cases.homog import homog_vertical_hex
    mesh = homog_vertical_hex().mesh
    for fault in (False, True):
        gen_fault_msh_vertical_hex(fault=fault, mesh_dir='homog_vertical_hex', bnd_tags=mesh.bnd_tags,
                                   matrix_tags=mesh.matrix_tags, fault_tag=mesh.fault_tag)
