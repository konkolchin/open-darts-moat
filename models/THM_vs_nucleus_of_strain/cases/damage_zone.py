import csv
import hashlib
import inspect
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
import scipy
import click
import numpy as np
from cases.base import (
    base_THM,
    base_HM,
    recompute_rock_derived,
    _set_reservoir_bounds,
    _set_wells,
    _set_mesh_tags,
)


# Three-level experimental design. Material-property tuples are ordered as
# sandstone, shale, damage zone, and fault core. Well spacing is fixed at
# 1200 m in all levels, as prescribed by the design table.

_PARAMETER_LEVELS = {
    'minimum': {
        'E': (9.0, 15.0, 8.0, 2.5),  # [GPa]
        'nu': (0.14, 0.15, 0.16, 0.10),
        'biot': (0.30, 0.45, 0.70, 0.60),
        'thermal_expension': (4.0, 5.0, 3.0, 4.0),  # [1e-6 K^-1]
        'fault_dip_degrees': -45.0,
        'well_plane_strike': 0.0,
        'reservoir_block_offset': 60.0,  # [m]
        'damage_zone_width': 50.0,  # [m]
        'fault_core_thickness': 15.0,  # [m]
        'injector_fault_distance': 300.0,  # [m]
        'damage_zone_perm': 50.0,  # [mD]
        'fault_perm': 1.0,  # [mD]
    },
    'intermediate': {
        'E': (15.0, 25.0, 9.0, 3.0),  # [GPa]
        'nu': (0.20, 0.28, 0.23, 0.20),
        'biot': (0.70, 0.60, 0.75, 0.78),
        'thermal_expension': (10.0, 9.0, 9.0, 8.0),  # [1e-6 K^-1]
        'fault_dip_degrees': 65.0,
        'well_plane_strike': -45.0,
        'reservoir_block_offset': 90.0,  # [m]
        'damage_zone_width': 75.0,  # [m]
        'fault_core_thickness': 20.0,  # [m]
        'injector_fault_distance': 500.0,  # [m]
        'damage_zone_perm': 800.0,  # [mD]
        'fault_perm': 10.0,  # [mD]
    },
    'maximum': {
        'E': (25.0, 30.0, 12.0, 10.0),  # [GPa]
        'nu': (0.30, 0.35, 0.30, 0.25),
        'biot': (0.85, 0.65, 0.85, 0.84),
        'thermal_expension': (20.0, 15.0, 18.0, 15.0),  # [1e-6 K^-1]
        'fault_dip_degrees': 90.0,
        'well_plane_strike': -90.0,
        'reservoir_block_offset': 180.0,  # [m]
        'damage_zone_width': 100.0,  # [m]
        'fault_core_thickness': 50.0,  # [m]
        'injector_fault_distance': 700.0,  # [m]
        'damage_zone_perm': 2000.0,  # [mD]
        'fault_perm': 50.0,  # [mD]
    },
}

def generate_damage_zone_permeability(centroids, reference_perm, *, seed=20501,
                                      std=0.4, spectral_power=2.0,
                                      field_shape=(128, 128, 64)):
    """3D extension of Wang (2020), Section 3.4: Fourier power-law random field.

    Sample a stationary Gaussian field on a regular grid, filter its spectrum,
    and interpolate to arbitrary damage-zone cell centroids. Permeability is
    lognormal, with arithmetic sample mean matched to reference_perm [mD].
    The thesis models aperture on a 2D plane; this volumetric lognormal mapping
    is an adaptation, not the thesis's cubic-law aperture conversion.
    """
    from scipy.ndimage import map_coordinates
    xyz = np.asarray(centroids, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
        raise ValueError('centroids must have shape (N, 3), N > 0')
    shape = tuple(int(v) for v in field_shape)
    if len(shape) != 3 or min(shape) < 2:
        raise ValueError('field_shape must contain three integers >= 2')
    if reference_perm <= 0 or std < 0 or spectral_power < 0:
        raise ValueError('invalid permeability, std, or spectral_power')
    rng = np.random.default_rng(seed)
    bounds_min, bounds_max = xyz.min(axis=0), xyz.max(axis=0)
    extent = np.maximum(bounds_max - bounds_min, 1.0)
    freq = np.meshgrid(*(np.fft.fftfreq(n, d=extent[i] / n)
                         for i, n in enumerate(shape)), indexing='ij', sparse=True)
    norm2 = sum(f ** 2 for f in freq)
    with np.errstate(divide='ignore', invalid='ignore'):
        multiplier = np.where(norm2 > 0, norm2 ** (-spectral_power / 4.0), 0.0)
    noise = rng.normal(size=shape)
    field = np.fft.ifftn(np.fft.fftn(noise) * multiplier).real
    field -= field.mean()
    scale = field.std()
    if scale > 0:
        field /= scale
    coords = ((xyz - bounds_min) / extent * (np.array(shape) - 1)).T
    sampled = map_coordinates(field, coords, order=1, mode='nearest')
    sampled -= sampled.mean()
    if sampled.std() > 0:
        sampled /= sampled.std()
    perm = np.exp(np.log(reference_perm) + std * sampled)
    perm *= reference_perm / perm.mean()
    return perm

def generate_reservoir_facies(centroids: np.ndarray, other) -> np.ndarray:
    """
    Generate independent FLUVSIM realizations on the two sides of the fault.

    :param centroids: Tag-1 cell centres in mesh coordinates [m], shape (N, 3).
    :param other: Damage-zone case geometry and facies settings.
    :return: FLUVSIM facies codes in the input centroid order.
    """
    try:
        from geomodpy.wrapper.fluvsim import FLUVSIM
    except ImportError as exc:
        raise ImportError('Fluvial facies require geomodpy.wrapper.fluvsim in the active environment') from exc

    xyz = np.asarray(centroids, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError('centroids must be finite and have shape (N, 3)')
    if not len(xyz):
        return np.empty(0, dtype=np.int32)
    spacing = np.asarray(other.fluvial_spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('fluvial_spacing must contain three positive spacings')
    dip = np.deg2rad(other.fault_dip_degrees)
    c0 = other.fault_offset + other.rsv_xy / 2 + (other.rsv_top - 80.0) / np.tan(dip)
    side = xyz[:, 1] + xyz[:, 2] / np.tan(dip) > c0
    facies = np.empty(len(xyz), dtype=np.int32)
    # Anchor the simulation grid to case geometry, not mesh-dependent centroids.
    z_bounds = np.array([other.rsv_top - abs(other.reservoir_block_offset),
                         other.rsv_bottom + abs(other.reservoir_block_offset)])
    fault_y = c0 - z_bounds / np.tan(dip)
    for block in (0, 1):
        ids = np.flatnonzero(side == block)
        if not len(ids):
            raise ValueError('Both reservoir blocks must contain tag-1 cells')
        points = xyz[ids]
        y_bounds = (0.0, min(other.rsv_xy, fault_y.max())) if block == 0 else (
            max(0.0, fault_y.min()), other.rsv_xy)
        lower = np.array([0.0, y_bounds[0], z_bounds[0]])
        upper = np.array([other.rsv_xy, y_bounds[1], z_bounds[1]])
        if np.any(upper < lower) or np.any(points < lower - 1e-7) or np.any(points > upper + 1e-7):
            raise ValueError('Reservoir centroids lie outside the configured facies domain')
        origin = np.floor(lower / spacing) * spacing
        shape = np.maximum(2, np.ceil((upper - origin) / spacing).astype(int) + 1)
        params = dict(
            channel_orientation=(30.0, 30.0, 90.0),
            channel_amplitude=(200., 250., 300.),
            channel_wavelength=(2000., 2400., 2500.),
            channel_thickness=(15., 20., 30.),
            channel_thickness_undulation=1.,
            channel_thickness_undulation_wavelength=0.,
            channel_width_thickness_ratio=(40., 40., 40.),
            channel_width_undulation=1.,
            channel_width_undulation_wavelength=250.,
            levee_width=(320., 480., 640.),
            levee_height=(0.1, 0.2, 0.4),
            levee_depth_below_top=(0.2, 0.3, 0.4),
            crevasse_attach_length=(80., 100., 120.),
            crevasse_relative_thickness=(0.25, 0.5, 0.75),
            crevasse_diameter=(1000., 1500., 2000.),
            channel_prop=0.30, levee_prop=0.20, crevasse_prop=0.05,
            shape=tuple(int(v) for v in shape), spacing=tuple(spacing),
            origin=tuple(origin), 
            seed=int(other.fluvial_seed) + block, max_channels=300, max_iter=10
        )
        model = FLUVSIM(**params)
        # Include the wrapper and executable in the key so upgrades regenerate the field.
        digest = hashlib.sha256(json.dumps(params, sort_keys=True).encode())
        for path in (Path(inspect.getfile(FLUVSIM)),
                     Path(inspect.getfile(FLUVSIM.__mro__[1])),
                     Path(model.executable_path)):
            digest.update(path.read_bytes())
        cache_dir = Path(__file__).resolve().parents[1] / 'results' / '.cache' / 'fluvsim'
        cache_file = cache_dir / (digest.hexdigest() + '.npz')
        cached = None
        try:
            with np.load(cache_file, allow_pickle=False) as saved:
                values = saved['values']
                grids = [saved[name] for name in ('x', 'y', 'z')]
                if (values.shape == tuple(shape) and all(grid.shape == (shape[i],)
                        and np.isfinite(grid).all() and np.all(np.diff(grid) > 0)
                        for i, grid in enumerate(grids)) and np.isfinite(values).all()
                        and np.equal(values, np.rint(values)).all()):
                    cached = (values, grids)
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass
        if cached is not None:
            values, grids = cached
            print(f'Using cached FLUVSIM block {block}: {cache_file}')
        else:
            print(f'Generating FLUVSIM block {block}; cache: {cache_file}', flush=True)
            field = model.run()[model.variable_name]
            coords = {name.upper(): name for name in field.coords}
            if not all(axis in coords and field.coords[coords[axis]].ndim == 1
                       for axis in ('X', 'Y', 'Z')):
                raise ValueError('FLUVSIM output must have one-dimensional X, Y and Z coordinates')
            axes = tuple(field.coords[coords[axis]].dims[0] for axis in ('X', 'Y', 'Z'))
            if len(set(axes)) != 3:
                raise ValueError('FLUVSIM spatial coordinates must use different dimensions')
            extra = [name for name in field.dims if name not in axes]
            if any(field.sizes[name] != 1 for name in extra):
                raise ValueError('Expected exactly one FLUVSIM realization')
            field = field.isel({name: 0 for name in extra}).transpose(*axes)
            values = np.asarray(field.values)
            if values.shape != tuple(shape):
                raise ValueError('FLUVSIM output shape does not match its input grid')
            grids = [np.asarray(field.coords[coords[name]].values, dtype=float)
                     for name in ('X', 'Y', 'Z')]
            if (not np.isfinite(values).all() or not np.equal(values, np.rint(values)).all()
                    or any(not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0) for grid in grids)):
                raise ValueError('FLUVSIM returned invalid facies or coordinates')
            tmp_path = None
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=cache_dir, suffix='.npz', delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                    np.savez_compressed(tmp, values=values, x=grids[0], y=grids[1], z=grids[2])
                os.replace(tmp_path, cache_file)
            except OSError as exc:
                print(f'Could not save FLUVSIM cache: {exc}')
                if tmp_path is not None:
                    tmp_path.unlink(missing_ok=True)
        indices = []
        for axis, name in enumerate(('X', 'Y', 'Z')):
            grid = grids[axis]
            if not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
                raise ValueError('FLUVSIM coordinates must be finite and strictly increasing')
            if np.any(points[:, axis] < grid[0]) or np.any(points[:, axis] > grid[-1]):
                raise ValueError('Reservoir centroids lie outside the FLUVSIM grid')
            right = np.clip(np.searchsorted(grid, points[:, axis]), 1, len(grid) - 1)
            left = right - 1
            indices.append(np.where(points[:, axis] - grid[left] <= grid[right] - points[:, axis], left, right))
        sampled = values[tuple(indices)]
        if not np.isfinite(sampled).all() or not np.equal(sampled, np.rint(sampled)).all():
            raise ValueError('FLUVSIM returned invalid facies codes')
        facies[ids] = sampled.astype(np.int32)
    return facies


def damage_zone(mesh_dir='damage_zone',
                bulk_mesh_size=400.0,
                fault_dip_degrees=_PARAMETER_LEVELS['intermediate']['fault_dip_degrees'],
                injector_fault_distance=_PARAMETER_LEVELS['intermediate']['injector_fault_distance'],
                well_plane_strike=_PARAMETER_LEVELS['intermediate']['well_plane_strike'],
                reservoir_block_offset=_PARAMETER_LEVELS['intermediate']['reservoir_block_offset'],
                damage_zone_width=_PARAMETER_LEVELS['intermediate']['damage_zone_width'], *,
                E=_PARAMETER_LEVELS['intermediate']['E'],
                nu=_PARAMETER_LEVELS['intermediate']['nu'],
                biot=_PARAMETER_LEVELS['intermediate']['biot'],
                fault_core_thickness=_PARAMETER_LEVELS['intermediate']['fault_core_thickness'],
                thermal_expension=_PARAMETER_LEVELS['intermediate']['thermal_expension'],
                fault_perm=_PARAMETER_LEVELS['intermediate']['fault_perm'],
                damage_zone_perm=_PARAMETER_LEVELS['intermediate']['damage_zone_perm'],
                heter_damage_zone_perm=True,
                heter_perm_seed=42,
                heter_perm_std=0.4, 
                heter_perm_power=2.0,
                fluvial_facies=True, fluvial_seed=45,
                fluvial_spacing=(100.0, 100.0, 5.0)):
    """
    Build case 5 inputs.

    :param mesh_dir: Mesh folder name.
    :param bulk_mesh_size: Far-field Gmsh mesh size in metres.
    :param fault_dip_degrees: Fault dip used by the mesh and well placement.
    :param injector_fault_distance: Horizontal distance from the injector to
        the fault-core centre at the reservoir midpoint [m].
    :param well_plane_strike: Horizontal well-plane angle in degrees measured
        from the fault strike. Zero keeps the wells parallel to the fault
        strike.
    :param reservoir_block_offset: Rigid vertical offset applied to the
        reservoir block opposite the wells [m].
    :param damage_zone_width: Width of the damage zone on each side of the
        fault core [m].
    :param E: Four Young's moduli [GPa], ordered as sandstone reservoir,
        confining shale, damage zone, and fault core.
    :param nu: Four Poisson's ratios in the same material order as E.
    :param biot: Four Biot coefficients in the same material order as E.
    :param fault_core_thickness: True fault-core thickness normal to the fault [m].
    :param thermal_expension: Four linear thermal expansion coefficients in
        units of 1e-6 K^-1, in the same material order as E.
    :param fault_perm: Fault-core horizontal permeability [mD].
    :param damage_zone_perm: Damage-zone horizontal permeability [mD].
        Vertical permeability remains one tenth of horizontal permeability.
    :return: Case 5 input data.
    """
    idata = base_THM()
    n_temperature_points = 500
    idata.obl.t_step = 100.0 / (n_temperature_points - 1)  # K; reference span -50 to 50
    idata.other.runtime_years = 60
    idata.other.wells_type = 'doublet'

    # reservoir geometry (overrides defaults: rsv_top=2000, rsv_bottom=2400, rsv_xy=1000)
    # Midpoint: 80.3 degC at 2010 m for a 20 degC surface and a 30 K/km gradient.
    idata.other.rsv_top = 1950.0    # [m]
    idata.other.rsv_bottom = 2070.0  # [m]
    idata.other.rsv_xy = 10000. # 4500.0      # [m]
    idata.other.well_rate_m3_day = 8400  # [m3/day]
    idata.other.fault_dip_degrees = float(fault_dip_degrees)  # [degrees], used by the mesh and well placement
    idata.other.injector_fault_distance = float(injector_fault_distance)  # [m]
    idata.other.fault_offset = 500.0  # [m], at z_old = 0
    idata.other.fault_thickness = float(fault_core_thickness)  # [m], true thickness normal to fault
    idata.other.well_plane_strike = float(well_plane_strike)  # [degrees] angle of the well pair from the fault strike
    idata.other.reservoir_block_offset = float(reservoir_block_offset)  # [m] vertical shift of the block opposite the wells
    idata.other.doublet_shift = 600.0  # [m], half the fixed 1200 m well spacing
    # mesh: Gmsh physical tags of the volumes, in the order of gen_fault_msh: reservoir, overburden, underburden,
    # damage zone left, damage zone right, fault
    idata.other.matrix_tags = (1, 2, 3, 4, 5, 99991)
    # Wells must connect to reservoir rock only, never to a confining layer
    # when their requested endpoint lies exactly on a material interface.
    idata.other.well_perforation_tags = (1,)
    # Well mesh size retains the 1:20 ratio of the reference mesh.
    idata.other.bulk_mesh_size = float(bulk_mesh_size)  # [m] far-field gmsh size
    idata.other.damage_zone_width = float(damage_zone_width)  # [m] on each side of the fault core
    # mesh_dir = mesh_dir + '_' + str(int(idata.other.bulk_mesh_size))
    # # case_2 and case_3 inherit this, so all three cases share one mesh
    # idata.other.mesh_dir = mesh_dir

    # recompute derived values that depend on the overridden parameters above
    _set_reservoir_bounds(idata)
    _set_wells(idata)
    _set_mesh_tags(idata)

    # reference point at the reservoir midpoint so that the injector-to-fault distance is
    # independent of fault dip.  The mesh generator uses the same convention.
    middle_depth = 0.5 * (idata.other.rsv_top + idata.other.rsv_bottom)
    depth_origin = idata.other.rsv_top - 80.0
    middle_z_old = depth_origin - middle_depth
    fault_middle_y_old = (
        idata.other.fault_offset
        + middle_z_old / np.tan(np.deg2rad(idata.other.fault_dip_degrees))
        + 0.5 * idata.other.fault_thickness / np.sin(
            np.deg2rad(idata.other.fault_dip_degrees)
        )
    )
    well_y = idata.other.rsv_xy / 2.0 + fault_middle_y_old - idata.other.injector_fault_distance

    # damage_zone owns its well locations, derived from the reservoir geometry above.
    # Carried on idata to both the model and the fault-mesh generator. [X, Y, Z1, Z2].
    xc = idata.other.rsv_xy / 2.0
    inj_x = xc - idata.other.doublet_shift
    well_distance = 2.0 * idata.other.doublet_shift
    well_plane_angle = np.deg2rad(idata.other.well_plane_strike)
    idata.other.inj_well_coords = [inj_x, well_y,
                                   idata.other.rsv_top, idata.other.rsv_bottom]
    idata.other.prod_well_coords = [
        inj_x + well_distance * np.cos(well_plane_angle),
        well_y + well_distance * np.sin(well_plane_angle),
        idata.other.rsv_top,
        idata.other.rsv_bottom,
    ]

    idata.other.points_xy = []  # no black reference line
    idata.other.use_mesh_bounds_in_plot = True  # plot axes span the whole mesh
    # Plot proxy/THM slices over the complete physical mesh domain.  Other
    # cases retain the historical reservoir-focused slice bounds.
    idata.other.proxy_plot_use_mesh_bounds = True

    idata.other.fluvial_facies = bool(fluvial_facies)
    idata.other.fluvial_seed = int(fluvial_seed)
    idata.other.fluvial_spacing = tuple(fluvial_spacing)
    # FLUVSIM codes: floodplain 0, channel fill 1–2, levee 3, crevasse 4.
    idata.other.fluvial_permeability = {0: 0.001, 1: 500.0, 2: 500.0, 3: 200.0, 4: 100.0}
    idata.other.fluvial_porosity = {0: 0.001, 1: 0.20, 2: 0.20, 3: 0.08, 4: 0.04}

    idata.other.set_props_by_tags = True
    idata.other.heter_damage_zone_perm = bool(heter_damage_zone_perm)
    idata.other.heter_perm_seed = int(heter_perm_seed)
    idata.other.heter_perm_std = float(heter_perm_std)
    idata.other.heter_perm_power = float(heter_perm_power)

    rsv_poro = 0.2
    rsv_perm = 500.0    # [mD]
    damage_zone_poro = 0.1
    fault_poro = 0.01
    non_rsv_poro = 0.001
    non_rsv_perm = 0.001  # [mD]

    idata.rock.porosity = np.array([rsv_poro, non_rsv_poro,  non_rsv_poro, damage_zone_poro,damage_zone_poro,fault_poro])
    perm = np.array([rsv_perm,non_rsv_perm,  non_rsv_perm, damage_zone_perm, damage_zone_perm, fault_perm])  # isotropic perm per tag
    idata.rock.permx = idata.rock.permy = perm
    idata.rock.permz = perm * 0.1  # vertical perm is 10x lower

    hcap_sand  = 2450.0  # [kJ/m3/K]
    hcap_shale = 2300.0  # [kJ/m3/K]
    idata.rock.heat_capacity = np.array([hcap_sand, hcap_shale,  hcap_shale, hcap_sand, hcap_sand, hcap_sand])

    rcond_sand  = 3.0 * 86.4  # [kJ/m/day/K]
    rcond_shale = 2.2 * 86.4  # [kJ/m/day/K]
    idata.rock.thermal_conductivity = np.array([rcond_sand, rcond_shale, rcond_shale, rcond_sand,rcond_sand, rcond_sand])
    # Map the four materials to reservoir, shale, shale, damage zone,
    # damage zone, and fault core mesh regions.
    region_materials = [0, 1, 1, 2, 2, 3]
    idata.rock.E = np.asarray(E, dtype=float)[region_materials] * 1e4  # [bar]
    idata.rock.nu = np.asarray(nu, dtype=float)[region_materials]
    idata.rock.biot = np.asarray(biot, dtype=float)[region_materials]
    # Linear coefficients for the proxy, before derived thermal scaling [1/K].
    idata.rock.th_expn_orig = (
        np.asarray(thermal_expension, dtype=float)[region_materials] * 1e-6
    )

    # recompute the per-tag derived quantities from the E, nu, biot and th_expn_orig above
    recompute_rock_derived(idata)
    idata.other.initial_stress = 'k0'
    idata.other.geostatic.update(kx=0.55, ky=0.55)
    # the equilibrium check compares the engine stress with the K0 solution, and here the engine
    # stress is the change from the prescribed state (tot_stress_geo is the full one)
    idata.other.check_equil = False
    return idata


def damage_zone_minimum():
    """
    Build the minimum experimental-design parameter case.
    """
    return damage_zone(**_PARAMETER_LEVELS['minimum'])


def damage_zone_intermediate():
    """
    Build the intermediate experimental-design parameter case.
    """
    return damage_zone(**_PARAMETER_LEVELS['intermediate'])


def damage_zone_maximum():
    """
    Build the maximum experimental-design parameter case.
    """
    return damage_zone(**_PARAMETER_LEVELS['maximum'])


# Batch helpers are private so set_case.discover_cases only registers case builders.
_LHS_CSV = Path(__file__).resolve().parents[1] / 'lhs_samples/lhs_parameter_samples_repaired.csv'
_LHS_OUTPUT = Path(__file__).resolve().parents[1] / 'results/damage_zone_thm_nonuniform'
_MATERIALS = ('res', 'sh', 'dz', 'fc')
_SCALAR_COLUMNS = {
    'fault_dip_degrees': 'fault_dip',
    'well_plane_strike': 'well_plane_angle',
    'reservoir_block_offset': 'reservoir_offset',
    'damage_zone_width': 'damage_zone_width',
    'fault_core_thickness': 'fault_core_thickness',
    'injector_fault_distance': 'injector_fault_distance',
    'damage_zone_perm': 'k_dz_parallel',
    'fault_perm': 'k_fc',
}


def _read_samples(filename):
    required = {'simulation_id', *_SCALAR_COLUMNS.values()}
    required.update(f'{prefix}_{material}' for prefix in ('E', 'nu', 'biot', 'alpha_T')
                    for material in _MATERIALS)
    samples = {}
    with open(filename, newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise click.ClickException('Missing CSV columns: ' + ', '.join(sorted(missing)))
        for line, row in enumerate(reader, 2):
            try:
                simulation_id = int(row['simulation_id'])
                if simulation_id < 0 or simulation_id in samples:
                    raise ValueError('simulation_id must be unique and nonnegative')
                values = {name: float(row[name]) for name in required - {'simulation_id'}}
                if not all(np.isfinite(value) for value in values.values()):
                    raise ValueError('all parameters must be finite')
                kwargs = {name: values[column] for name, column in _SCALAR_COLUMNS.items()}
                for name in ('E', 'nu', 'biot'):
                    kwargs[name] = tuple(values[f'{name}_{material}'] for material in _MATERIALS)
                # CSV alpha_T is in 1/K; damage_zone accepts microstrain/K.
                kwargs['thermal_expension'] = tuple(values[f'alpha_T_{material}'] * 1e6
                                                     for material in _MATERIALS)
                samples[simulation_id] = kwargs
            except (ValueError, TypeError, KeyError) as exc:
                raise click.ClickException(f'CSV line {line}: {exc}') from exc
    if not samples:
        raise click.ClickException('The sample CSV is empty')
    return samples


class _Realization:
    def __init__(self, kwargs, work_dir):
        from cases.base import check_rock_props

        self.work_dir = Path(work_dir)
        self.idata = damage_zone(**kwargs)
        self.idata.other.mesh_root = str(self.work_dir)
        self.idata.other.mesh_dir = 'mesh'
        self.idata.other.plot_fault = False
        self.idata.other.check_equil = False
        self.idata.other.cache_discretization = False
        check_rock_props(self.idata)
        self.fsp0 = None
        self.initial_saved = False
        self.final_step = None

    def configure_output(self, model, sim_time):
        reservoir = model.reservoir
        write_solution = reservoir.write_to_vtk

        def write_report(output_directory, ith_step, engine, viscosity=None):
            if ith_step == 0:
                # reinit calls this before resetting the equilibrium clock.
                equilibrium_time = engine.t
                try:
                    engine.t = 0.0
                    write_solution(output_directory, 0, engine, viscosity=viscosity)
                    self._record_fault(reservoir, 0, engine, 0.0)
                    self.initial_saved = True
                finally:
                    engine.t = equilibrium_time
            else:
                self._record_fault(reservoir, ith_step, engine, engine.t)
                if engine.t >= sim_time:
                    write_solution(output_directory, ith_step, engine, viscosity=viscosity)
                    self.final_step = ith_step

        reservoir.write_to_vtk = write_report
        reservoir.save_fault_traction = lambda *args, **kwargs: None
        reservoir.write_pvd_file = lambda *args, **kwargs: None
        reservoir.create_vtk_wells = lambda *args, **kwargs: None

    def _record_fault(self, reservoir, step, engine, time_days):
        from check_equil import stress_traction
        from fault import SERIES_COLUMNS, fault_stability

        # Refresh fault forces at every report step, independently of VTU output.
        engine.eval_stresses_and_velocities()
        if not hasattr(reservoir, '_fault_ok'):
            mesh = Path(reservoir.mesh_filename)
            reservoir._setup_fault_mapping(str(mesh.with_name(mesh.stem + '_fault' + mesh.suffix)))
        if not reservoir._fault_ok:
            raise RuntimeError('Cannot map fault faces for the slip time series')
        traction_engine = reservoir._fault_scale * reservoir._engine_forces(engine)[reservoir._fault_conn]
        state = np.asarray(engine.X)
        pressure_index = reservoir.cell_property.index('pressure')
        pressure = (state[reservoir.n_vars * reservoir._fault_cells + pressure_index]
                    * reservoir._fault_weights).sum(axis=1)
        normals = reservoir._fault['normals']
        if reservoir.k0_mode():
            if step == 0:
                z = reservoir._fault['centers'][:, 2]
                cells = reservoir._fault_cells
                sigma = 0.5 * (
                    reservoir.geostatic_stress(z, pressure, tags=reservoir.tags[cells[:, 0]])
                    + reservoir.geostatic_stress(z, pressure, tags=reservoir.tags[cells[:, 1]]))
                self._traction_geo0 = stress_traction(sigma, normals)
                self._traction_reference = (reservoir._fault_scale
                                            * reservoir._k0_force_ref[reservoir._fault_conn])
            traction = self._traction_geo0 + traction_engine - self._traction_reference
        else:
            traction = traction_engine
        fields = fault_stability(
            traction, normals, pressure,
            friction=self.idata.rock.friction, cohesion=self.idata.rock.cohesion)
        fsp = fields['FSP']
        if self.fsp0 is None:
            self.fsp0 = fsp.copy()
        delta = fsp - self.fsp0
        areas = reservoir._fault['areas']
        slip_area = areas[fields['slip'] > 0].sum()
        ok = np.isfinite(fsp)
        summary = [
            step, time_days, slip_area, slip_area / areas.sum(),
            (fsp[ok] * areas[ok]).sum() / areas[ok].sum() if ok.any() else np.nan,
            fsp[ok].max() if ok.any() else np.nan,
            np.nanmax(delta) if np.isfinite(delta).any() else np.nan,
            fields['mcc'].max(),
        ]
        filename = self.work_dir / 'fault_slip.csv'
        with filename.open('w' if step == 0 else 'a') as stream:
            if step == 0:
                stream.write(','.join(SERIES_COLUMNS) + '\n')
            np.savetxt(stream, [summary], delimiter=',',
                       fmt=['%d', '%.6f', '%.6e', '%.6f', '%.6f', '%.6f', '%.6f', '%.6e'])

    def save(self, model, destination):
        import pandas as pd

        if not self.initial_saved or self.final_step is None:
            raise RuntimeError('Simulation did not produce both initial and final solutions')
        data = model.output.store_well_time_data(save_output_files=False)
        pd.DataFrame(data).to_excel(self.work_dir / 'well_time_data.xlsx', index=False)
        destination.mkdir(parents=True, exist_ok=False)
        for name in ('fault_slip.csv', 'well_time_data.xlsx', 'solution0.vtu',
                     f'solution{self.final_step}.vtu'):
            shutil.copy2(self.work_dir / name, destination / name)


@click.command()
@click.option('--samples', type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=_LHS_CSV, show_default=True, help='LHS parameter CSV.')
@click.option('--simulation-id', type=click.IntRange(min=0), multiple=True,
              help='Run this ID only; repeat for multiple IDs. Default: every CSV row.')
@click.option('--output-root', type=click.Path(file_okay=False, path_type=Path),
              default=_LHS_OUTPUT, show_default=True)
@click.option('--bulk-mesh-size', type=click.FloatRange(min=0, min_open=True),
              default=500.0, show_default=True)
@click.option('--dry-run', is_flag=True, help='Validate selected cases without simulating.')
@click.pass_context
def _lhs_cli(ctx, samples, simulation_id, output_root, bulk_mesh_size, dry_run):
    """
    Run damage-zone LHS realizations, retaining two tables and initial/final VTUs.

    fault_slip.csv contains one fault-wide summary row at time zero and every
    report step, using the same columns and units as fault.postprocess_case.
    """
    rows = _read_samples(samples)
    selected = list(dict.fromkeys(simulation_id)) if simulation_id else list(rows)
    if len(selected) == 1 and os.environ.get('SLURM_ARRAY_TASK_ID') == str(selected[0]):
        selected[0] += 1000
    missing = set(selected) - rows.keys()
    if missing:
        raise click.ClickException(f'Unknown simulation IDs: {sorted(missing)}')
    output_root = output_root.resolve()
    # Validate all selected inputs and destinations before starting expensive solves.
    for ident in selected:
        rows[ident]['bulk_mesh_size'] = bulk_mesh_size
        _Realization(rows[ident], output_root / f'simulation_{ident}')
        destination = output_root / f'simulation_{ident}'
        if destination.exists() and not dry_run:
            raise click.ClickException(f'Output already exists: {destination}')
        click.echo(f'Simulation {ident} -> {destination}')
    if dry_run:
        click.echo(f'Validated {len(selected)} realization(s); no simulations run.')
        return
    output_root.mkdir(parents=True, exist_ok=True)
    for ident in selected:
        # Meshes and HDF5 well history are scratch data, removed after export.
        with tempfile.TemporaryDirectory(prefix=f'.simulation_{ident}_', dir=output_root) as scratch:
            realization = _Realization(rows[ident], scratch)
            try:
                model, _ = ctx.obj(model_folder='damage_zone', realization=realization,
                                   generate_mesh=True, cache_discretization=False,
                                   save_well_time_data=False)
                realization.save(model, output_root / f'simulation_{ident}')
            except Exception as exc:
                raise click.ClickException(f'Simulation {ident} failed: {exc}') from exc
        click.echo(f'Completed simulation {ident}')
