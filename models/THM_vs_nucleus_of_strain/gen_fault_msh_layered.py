import gmsh
import math
import os

# the defaults and the geometry are those of gen_fault_msh_no_damage_zone; this generator only splits
# the reservoir into horizontal layers, each with its own volume tag
from gen_fault_msh_no_damage_zone import (DOMAIN_W, DOMAIN_H, LAYER_DY, DIP_DEGREES, RESERVOIR_THICKNESS,
                                          FAULT_OFFSET, DEPTH_SHIFT, MESH_LC)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def gen_fault_msh_layered(fault=False, mesh_dir='layered', mesh_root='results',
                          dip_degrees=DIP_DEGREES,
                          domain_w=DOMAIN_W, domain_h=DOMAIN_H, layer_dy=LAYER_DY,
                          reservoir_thickness=RESERVOIR_THICKNESS, fault_offset=FAULT_OFFSET,
                          depth_shift=DEPTH_SHIFT, mesh_lc=MESH_LC, *,
                          rsv_layer_thicknesses, bnd_tags, matrix_tags, fault_tag):
    """
    The mesh of gen_fault_msh_no_damage_zone (a dipping fault offsetting one reservoir layer, tetrahedra in
    the x-z section extruded in y) with the reservoir split into horizontal layers. Each layer keeps its
    thickness on both sides of the fault, so the fault offsets every layer by fault_offset.

    :param rsv_layer_thicknesses: thickness of each reservoir layer from the top [m]; they must add up to
        reservoir_thickness.
    :param matrix_tags: volume tags (top reservoir layer, overburden, underburden, then the reservoir
        layers below the top one). The first three keep the positions of gen_fault_msh_no_damage_zone,
        so code that reads matrix_tags[0] as the reservoir sees the top layer.
    The other parameters are those of gen_fault_msh_no_damage_zone, without the lateral reservoir limits.
    """
    n_layers = len(rsv_layer_thicknesses)
    if len(matrix_tags) != n_layers + 2:
        raise ValueError(f'{n_layers} reservoir layers need {n_layers + 2} matrix_tags, got {len(matrix_tags)}')
    if abs(sum(rsv_layer_thicknesses) - reservoir_thickness) > 1e-6:
        raise ValueError(f'rsv_layer_thicknesses {rsv_layer_thicknesses} must add up to {reservoir_thickness:g} m')
    rsv_tags = [matrix_tags[0]] + list(matrix_tags[3:])
    OVERBURDEN, UNDERBURDEN = matrix_tags[1], matrix_tags[2]

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.logger.start()
    gmsh.model.add("fault_layered")
    geo = gmsh.model.geo

    W, H = domain_w, domain_h
    T = 5000.0 + depth_shift  # total thickness; the free surface stays at z = 0
    D = 2500.0 + depth_shift  # reservoir and fault mid-depth
    Z1, Z2 = 0.0, T
    # the left (x = 0) block spans D - a .. D + b, the right (x = W) block D - b .. D + a, as in
    # gen_fault_msh_no_damage_zone
    a = (reservoir_thickness - fault_offset) / 2.0
    b = (reservoir_thickness + fault_offset) / 2.0
    Lplus = b + 200.0  # the fault spans D - Lplus .. D + Lplus
    if abs(math.sin(math.radians(dip_degrees))) < 1.0e-8 or abs(abs(dip_degrees) - 90.0) < 1.0e-8:
        raise ValueError('dip_degrees must not be 0, 90 or 180 degrees')
    phi = -abs(dip_degrees) * math.pi / 180.0
    lc = mesh_lc
    mult, mult1 = 0.5, 0.1  # reservoir boundaries; fault
    tol = 1e-6
    n_extrude = int(round(H / layer_dy))

    def fault_x(z):
        return W / 2.0 + (z - D) / math.tan(phi)

    def levels(top):  # layer boundaries of a block from its top
        z, out = top, [top]
        for t in rsv_layer_thicknesses:
            z += t
            out.append(z)
        return out
    left_levels, right_levels = levels(D - a), levels(D - b)
    print(f"reservoir layers (left,  x=0): {[round(z, 3) for z in left_levels]} m")
    print(f"reservoir layers (right, x={W:g}): {[round(z, 3) for z in right_levels]} m")

    def unique_sorted(values):
        out = []
        for v in sorted(values):
            if not out or v - out[-1] > tol:
                out.append(v)
        return out

    # points and lines along the fault, at every depth where a horizontal boundary meets it
    fault_z = unique_sorted([D - Lplus, D + Lplus] + left_levels + right_levels)
    fault_pt = {z: geo.addPoint(fault_x(z), 0, z, mult1 * lc) for z in fault_z}
    fault_line = {(z0, z1): geo.addLine(fault_pt[z0], fault_pt[z1]) for z0, z1 in zip(fault_z[:-1], fault_z[1:])}

    # points and lines along the domain sides x = 0 and x = W
    def side(x, rsv_levels):
        zs = unique_sorted([Z1, Z2] + rsv_levels)
        pts = {z: geo.addPoint(x, 0, z, (mult if Z1 < z < Z2 else 1.0) * lc) for z in zs}
        lines = {(z0, z1): geo.addLine(pts[z0], pts[z1]) for z0, z1 in zip(zs[:-1], zs[1:])}
        return zs, pts, lines
    left_z, left_pt, left_line = side(0.0, left_levels)
    right_z, right_pt, right_line = side(W, right_levels)

    def chain(zs, lines, z_from, z_to):  # signed lines from depth z_from to z_to
        def key(z):
            return min(zs, key=lambda v: abs(v - z))
        i0, i1 = zs.index(key(z_from)), zs.index(key(z_to))
        if i0 <= i1:
            return [lines[(zs[i], zs[i + 1])] for i in range(i0, i1)]
        return [-lines[(zs[i - 1], zs[i])] for i in range(i0, i1, -1)]

    def fchain(z_from, z_to):
        return chain(fault_z, fault_line, z_from, z_to)

    def fpt(z):
        return fault_pt[min(fault_z, key=lambda v: abs(v - z))]

    # horizontal reservoir boundaries, from the domain side to the fault
    left_h = {z: geo.addLine(left_pt[z], fpt(z)) for z in left_levels}
    right_h = {z: geo.addLine(right_pt[z], fpt(z)) for z in right_levels}
    bottom = geo.addLine(left_pt[Z2], right_pt[Z2])
    top = geo.addLine(right_pt[Z1], left_pt[Z1])

    # the buried fault tips are embedded in the burdens with degenerate loops, as in
    # gen_fault_msh_no_damage_zone
    deep_tip = fchain(D + b, D + Lplus)
    shallow_tip = fchain(D - b, D - Lplus)
    under_loop = geo.addCurveLoop([bottom] + chain(right_z, right_line, Z2, D + a) + [right_h[D + a]]
                                  + fchain(D + a, D + b) + [-left_h[D + b]] + chain(left_z, left_line, D + b, Z2))
    over_loop = geo.addCurveLoop(chain(right_z, right_line, D - b, Z1) + [top] + chain(left_z, left_line, Z1, D - a)
                                 + [left_h[D - a]] + fchain(D - a, D - b) + [-right_h[D - b]])
    holes_under = [geo.addCurveLoop([l, -l]) for l in deep_tip]
    holes_over = [geo.addCurveLoop([l, -l]) for l in shallow_tip]
    s_under = geo.addPlaneSurface([under_loop] + [-h for h in holes_under])
    s_over = geo.addPlaneSurface([over_loop] + [-h for h in holes_over])

    # reservoir layer k of both blocks
    layer_surfaces = [[] for _ in range(n_layers)]
    for k in range(n_layers):
        zt, zb = right_levels[k], right_levels[k + 1]
        loop = geo.addCurveLoop(chain(right_z, right_line, zb, zt) + [right_h[zt]] + fchain(zt, zb) + [-right_h[zb]])
        layer_surfaces[k].append(geo.addPlaneSurface([loop]))
        zt, zb = left_levels[k], left_levels[k + 1]
        loop = geo.addCurveLoop([left_h[zt]] + fchain(zt, zb) + [-left_h[zb]] + chain(left_z, left_line, zb, zt))
        layer_surfaces[k].append(geo.addPlaneSurface([loop]))
    geo.synchronize()

    def extrude(surf):
        out = geo.extrude([(2, surf)], 0, H, 0, [n_extrude], recombine=True)
        return out[1][1]
    under_vol, over_vol = [extrude(s_under)], [extrude(s_over)]
    layer_vols = [[extrude(s) for s in surfs] for surfs in layer_surfaces]
    geo.synchronize()

    # outer boundary faces: flat against a boundary plane
    planes = {'BND_X-': (0, 0.0), 'BND_X+': (0, W), 'BND_Y-': (1, 0.0), 'BND_Y+': (1, H),
              'BND_Z-': (2, Z1), 'BND_Z+': (2, Z2)}
    names = {'BND_X-': 'LEFT', 'BND_X+': 'RIGHT', 'BND_Y-': 'FRONT', 'BND_Y+': 'BACK', 'BND_Z-': 'TOP', 'BND_Z+': 'BOT'}
    on_plane = {k: [] for k in planes}
    internal = []
    for dim, tag in gmsh.model.getEntities(2):
        bb = gmsh.model.getBoundingBox(dim, tag)
        for k, (ax, v) in planes.items():
            if abs(bb[ax] - v) < tol and abs(bb[ax + 3] - v) < tol:
                on_plane[k].append(tag)
                break
        else:
            internal.append((tag, bb))
    for k, tags in on_plane.items():
        gmsh.model.addPhysicalGroup(2, tags, tag=bnd_tags[k], name=names[k])

    # every horizontal internal face is a reservoir or layer boundary; the rest is the fault
    fault_surfaces = [tag for tag, bb in internal if abs(bb[5] - bb[2]) > tol]
    if fault and fault_surfaces:
        gmsh.model.addPhysicalGroup(2, fault_surfaces, tag=fault_tag, name="FAULT")

    for k, vols in enumerate(layer_vols):
        gmsh.model.addPhysicalGroup(3, vols, tag=rsv_tags[k], name=f"RESERVOIR_{k + 1}")
    gmsh.model.addPhysicalGroup(3, over_vol, tag=OVERBURDEN, name="OVERBURDEN")
    gmsh.model.addPhysicalGroup(3, under_vol, tag=UNDERBURDEN, name="UNDERBURDEN")
    print(f"FAULT={fault_surfaces}")
    print(f"RESERVOIR layers={layer_vols} tags={rsv_tags} OVERBURDEN={over_vol} UNDERBURDEN={under_vol}")

    mesh_filename = os.path.join(BASE_DIR, mesh_root, mesh_dir, "mesh_fault.msh" if fault else "mesh.msh")
    os.makedirs(os.path.dirname(mesh_filename), exist_ok=True)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.1)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.removeDuplicateNodes()
    gmsh.write(mesh_filename)
    log_filename = mesh_filename[:-len('.msh')] + '.log'
    with open(log_filename, 'w') as f:
        f.write('\n'.join(gmsh.logger.get()) + '\n')
    gmsh.logger.stop()
    print('Gmsh output is written to the file', log_filename)
    gmsh.finalize()
    print('mesh generation is completed')
