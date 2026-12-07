"""
Represent well paths, with their laterals, as polylines in the grid frame.

Create a :class:`Trajectory` with :meth:`Trajectory.from_survey`,
:meth:`Trajectory.from_xyz` or :meth:`Trajectory.from_file`, add laterals with
:meth:`Trajectory.add_branch` or :meth:`Trajectory.add_fishbones`, and map a path in map
coordinates into the grid frame with :meth:`Trajectory.transformed`. Points are in
metres, with z the true vertical depth (TVD), positive downward, in the depth frame of
the engine (that of ``mesh.depth``). Angles are in degrees.
"""

import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

KICKOFF_TOL = 1e-6  # [m] largest distance of a branch's first point from its parent


def _chord_md(xyz, md0=0.0):
    """Return the cumulative chord length at each point of a polyline, from ``md0``."""
    steps = np.diff(np.asarray(xyz, dtype=float), axis=0)
    return md0 + np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]


def _rf(x):
    """Return the minimum-curvature ratio factor (2/x)·tan(x/2), exactly 1 at x = 0."""
    return np.sinc(x / (2 * np.pi)) / np.cos(x / 2)


@dataclass(frozen=True, eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class Branch:
    """
    One branch of a well path: a polyline through stations, the points whose measured
    depth (MD) is known. A station that repeats the previous one (same MD and point) is
    dropped, and the arrays are stored as read-only copies.

    :param md: MDs of the stations [m], strictly increasing.
    :param xyz: Points of the stations [m], shape (n, 3).
    :param parent: Index of the parent branch; -1 only for the main bore (branch 0).
    :param name: Branch name.
    """

    md: np.ndarray
    xyz: np.ndarray
    parent: int = -1
    name: str = ""

    def __post_init__(self):
        md, xyz = np.asarray(self.md, dtype=float), np.asarray(self.xyz, dtype=float)
        where = f"branch {self.name!r}"
        if md.ndim != 1 or xyz.shape != (md.size, 3):
            raise ValueError(f"{where}: md must have shape (n,) and xyz (n, 3)")
        if not (np.isfinite(md).all() and np.isfinite(xyz).all()):
            raise ValueError(f"{where}: md and xyz must be finite")
        keep = np.r_[True, (np.diff(md) != 0) | np.diff(xyz, axis=0).any(axis=1)]
        md, xyz = md[keep], xyz[keep]  # boolean indexing makes copies
        if md.size < 2:
            raise ValueError(f"{where}: at least two stations are needed")
        for bad, what in (
            (np.diff(md) <= 0, "MD must increase strictly"),
            (~np.diff(xyz, axis=0).any(axis=1), "zero-length chord"),
        ):
            if bad.any():
                raise ValueError(f"{where}: {what} at MD {md[np.argmax(bad)]} m")
        for field, a in (("md", md), ("xyz", xyz)):
            a.setflags(write=False)
            object.__setattr__(self, field, a)

    def short_chords(self) -> np.ndarray:
        """
        Return the indices of the chords that are longer than their MD increment.

        A chord counts if its length exceeds its MD increment by more than 1e-6 of its
        length plus 1 µm, which allows for rounding in map-scale (e.g. UTM) coordinates.
        Such chords occur where points and MDs are given separately, as in OPM WELTRAJ
        data, and can give ``|ΔTVD| > ΔMD``, which a DFM pipe does not allow.

        :return: Indices i of the chords; chord i joins stations i and i + 1.
        """
        chord = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        return np.flatnonzero(np.diff(self.md) < chord - 1e-6 * (chord + 1.0))


class Trajectory:
    """
    Well path as a tree of branches, each a polyline of straight chords.

    Branch 0 is the main bore; every other branch is a lateral that starts on its
    parent. MD varies linearly along each chord, as in OPM and ResInsight.

    :param branches: Branches, each parent before its laterals. A lateral's first point,
        the kick-off, must lie within KICKOFF_TOL (1e-6 m) of the parent's point at the
        lateral's first MD and is moved onto it. A chord longer than its MD increment
        gives a warning.
    :ivar branches: The branches; the list index is the branch index.
    :raises ValueError: If ``branches`` is empty, a parent is not an earlier branch (or
        branch 0 has a parent), or a lateral does not start on its parent.
    """

    def __init__(self, branches: list[Branch]):
        self.branches: list[Branch] = []
        for branch in branches:
            self._append(branch)
        if not self.branches:
            raise ValueError("a trajectory needs a main bore")

    @classmethod
    def from_xyz(cls, xyz, md=None, name: str = "main") -> "Trajectory":
        """
        Create a trajectory with only a main bore through the given points.

        :param xyz: Points of the stations [m], shape (n, 3), joined by straight chords.
        :param md: MDs of the stations [m], kept as given, e.g. from OPM WELTRAJ data or
            a Petrel export. ``None`` uses the cumulative chord length from 0.
        :param name: Name of the main bore.
        :return: The new trajectory.
        """
        return cls([Branch(_chord_md(xyz) if md is None else md, xyz, name=name)])

    @classmethod
    def from_survey(
        cls,
        md,
        inc,
        azi,
        start,
        name: str = "main",
        sagitta: float = 0.01,
        azimuth_offset: float = 0.0,
        extra_md=(),
    ) -> "Trajectory":
        """
        Create a trajectory with only a main bore from a directional survey.

        Between stations, the path follows circular arcs by the minimum-curvature method
        (Sawaryn and Thorogood, 2005), cut into straight chords. Every station of the
        result lies on the arcs, at its exact MD.

        :param md: MDs of the survey stations [m], increasing.
        :param inc: Inclinations from the downward vertical [deg], in [0, 180].
        :param azi: Azimuths [deg], clockwise from the +y axis. For a survey in map
            coordinates, +y is map north; map the result with :meth:`transformed`.
        :param start: Point (x, y, TVD) of the first station [m].
        :param name: Name of the main bore.
        :param sagitta: Largest distance between a chord and its arc [m].
        :param azimuth_offset: Angle [deg] added to every azimuth, e.g. a declination or
            grid convergence. It rotates the path clockwise about ``start``.
        :param extra_md: MDs [m] in the survey's MD range to add as stations, e.g.
            control-volume faces and centres. An MD within 1 nm of a station is merged.
        :return: The new trajectory.
        :raises ValueError: If there are fewer than two distinct stations, a value is
            not finite, MD does not increase, an inclination is outside [0, 180],
            ``sagitta`` <= 0, two consecutive tangents are opposite, or an MD of
            ``extra_md`` lies outside the survey's MD range.
        """
        rows = np.column_stack([np.ravel(a).astype(float) for a in (md, inc, azi)])
        md, inc, azi = rows[np.r_[True, np.diff(rows, axis=0).any(axis=1)]].T
        ok = md.size > 1 and np.isfinite(rows).all() and np.all(np.diff(md) > 0)
        if not (ok and np.all((inc >= 0) & (inc <= 180)) and sagitta > 0):
            raise ValueError(
                "survey: needs two or more finite stations with increasing MD, "
                "inclinations in [0, 180] deg and sagitta > 0"
            )
        inc, azi, dmd = np.radians(inc), np.radians(azi + azimuth_offset), np.diff(md)
        sin_i = np.sin(inc)
        t = np.column_stack((sin_i * np.sin(azi), sin_i * np.cos(azi), np.cos(inc)))
        # Dogleg angle from atan2(|t2 - t1|, |t2 + t1|), accurate near pi, unlike asin.
        beta = 2 * np.arctan2(*np.linalg.norm([t[1:] - t[:-1], t[1:] + t[:-1]], axis=2))
        flat = np.flatnonzero(beta > np.pi - 1e-6)  # opposite tangents: no arc plane
        if flat.size:
            raise ValueError(f"survey: antiparallel tangents at MD {md[flat[0]]} m")
        extra = np.ravel(extra_md).astype(float)
        if not np.all((extra >= md[0]) & (extra <= md[-1])):
            raise ValueError("extra_md must lie within the survey MD range")
        # Cut each piece between stations or extra MDs into the fewest equal chords
        # within the sagitta. A chord over an arc of length s and radius R = ΔMD/β
        # deviates from it by R(1 - cos(s/2R)) <= s²/(8R). MDs closer than 1 nm are
        # merged, so that no chord is near zero length.
        nodes = np.union1d(md, extra)
        nodes = nodes[np.r_[True, np.diff(nodes) > 1e-9]]
        mid = (nodes[:-1] + nodes[1:]) / 2  # merged ends may lie 1 nm off a station
        leg = np.minimum(np.searchsorted(md, mid, "right") - 1, dmd.size - 1)
        per_m = np.sqrt(beta[leg] / (8 * sagitta * dmd[leg]))  # chords per metre
        n = np.maximum(1, np.ceil(np.diff(nodes) * per_m)).astype(int)
        pieces = zip(nodes[:-1], nodes[1:], n, strict=True)
        sub = [np.linspace(*piece, endpoint=False) for piece in pieces]
        mds = np.r_[np.concatenate(sub), md[-1]]
        # At fraction f of leg k, the tangent t(f) = w(1 - f)·t_k + w(f)·t_(k+1), with
        # w(x) = sin(x·β)/sin(β), and P(f) = P_k + (f·ΔMD/2)·RF(f·β)·(t_k + t(f)).
        k = np.minimum(np.searchsorted(md, mds, "right") - 1, dmd.size - 1)
        f, b = (mds - md[k]) / dmd[k], beta[k]
        w = lambda x: (x * np.sinc(x * b / np.pi) / np.sinc(b / np.pi))[:, None]
        steps = (dmd * _rf(beta) / 2)[:, None] * (t[:-1] + t[1:])
        p = np.vstack((np.zeros(3), np.cumsum(steps, axis=0))) + start
        tf = w(1 - f) * t[k] + w(f) * t[k + 1]
        xyz = p[k] + (f * dmd[k] * _rf(f * b) / 2)[:, None] * (t[k] + tf)
        return cls([Branch(mds, xyz, name=name)])

    @classmethod
    def from_file(cls, path, columns=("MD", "X", "Y", "Z"), name=None) -> "Trajectory":
        """
        Create a trajectory with only a main bore from a text table of stations.

        The table has the format that PETREL_PipeGeometry reads: a header line with the
        column names, then one station per line, with values separated by whitespace.
        Text after '#' is ignored. The points and MDs are used as given.

        :param path: Path of the table file.
        :param columns: Header names of the MD, x, y and TVD columns, in this order. TVD
            is positive downward; for a Petrel export whose Z is an elevation, use e.g.
            ``('MD', 'X', 'Y', 'TVD')``.
        :param name: Name of the main bore; ``None`` uses the file name without suffix.
        :return: The new trajectory.
        :raises ValueError: If the header lacks one of ``columns``.
        """
        with open(path) as f:
            rows = [r for r in (line.split("#")[0].split() for line in f) if r]
        missing = sorted(set(columns) - set(rows[0]))
        if missing:
            raise ValueError(f"{path}: no columns {missing} in the header {rows[0]}")
        data = np.array(rows[1:], dtype=float)[:, [rows[0].index(c) for c in columns]]
        name = Path(path).stem if name is None else name
        return cls.from_xyz(data[:, 1:], data[:, 0], name)

    def add_branch(self, xyz, md=None, parent: int = 0, name: str = "") -> int:
        """
        Add a lateral through the given points.

        :param xyz: Points of the lateral [m], shape (n, 3). The first, the kick-off,
            must lie within KICKOFF_TOL (1e-6 m) of the parent and is moved onto it.
        :param md: MDs of the points [m], the first equal to the parent's MD at the
            kick-off. ``None`` takes that MD from the first place where the parent
            passes within KICKOFF_TOL of ``xyz[0]``, then adds the chord lengths.
        :param parent: Index of the parent branch.
        :param name: Name of the lateral.
        :return: Index of the new branch.
        :raises ValueError: If the first point is not on the parent branch.
        """
        if md is None:
            xyz, b = np.array(xyz, dtype=float), self.branches[parent]  # copies xyz
            a, d = b.xyz[:-1], np.diff(b.xyz, axis=0)
            u = np.clip(((xyz[0] - a) * d).sum(axis=1) / (d * d).sum(axis=1), 0, 1)
            on = np.linalg.norm(a + u[:, None] * d - xyz[0], axis=1) <= KICKOFF_TOL
            if not on.any():
                raise ValueError(f"branch {name!r}: xyz[0] is not on branch {parent}")
            k = np.argmax(on)
            md0 = (1 - u[k]) * b.md[k] + u[k] * b.md[k + 1]  # exact at the chord ends
            xyz[0] = self.position(md0, parent)  # moved onto the parent before the MDs
            md = _chord_md(xyz, md0)
        return self._append(Branch(md, xyz, parent, name))

    def add_fishbones(
        self,
        sub_md,
        n_laterals: int = 3,
        length: float = 11.0,
        exit_angle: float = 35.0,
        build_angle: float = 6.0,
        rotation: float = 0.0,
        step: float = 1.0,
        parent: int = 0,
    ) -> list[int]:
        """
        Add fishbone laterals at given MDs (subs) of a parent branch.

        At each sub, ``n_laterals`` laterals leave the parent, evenly spaced around its
        tangent t. Lateral i lies in the plane of t and r_i, the direction r_ref rotated
        about t by ``rotation + 360·i/n_laterals`` degrees by the right-hand rule in
        (x, y, TVD). r_ref is +z (downward) projected normal to t, or +y where the
        parent is within 1e-3 rad of vertical. A lateral's MD is its sub's MD plus the
        length along it, and lateral i is named ``'fishbone@<sub MD>#<i>'``. The
        geometry and the defaults follow the description of ResInsight's fishbone
        generator. ResInsight's z axis points up, so its laterals can point elsewhere
        for the same rotation. Klovning's (2016) needles use n_laterals=4, length=12,
        exit_angle=90 and build_angle=0.

        :param sub_md: MDs of the subs on the parent branch [m].
        :param n_laterals: Number of laterals per sub.
        :param length: Length of each lateral [m].
        :param exit_angle: Angle between t and the lateral at the sub [deg].
        :param build_angle: Rate at which the lateral turns away from t [deg/m].
        :param rotation: Angle of lateral 0 about t, measured from r_ref [deg].
        :param step: Length of the straight steps [m]; the last may be shorter.
        :param parent: Index of the parent branch.
        :return: Indices of the new branches, sub by sub and lateral by lateral.
        :raises ValueError: If ``n_laterals`` < 1, ``length`` <= 0, ``step`` <= 0, or a
            sub MD lies outside the parent's MD range.
        """
        if not (n_laterals >= 1 and length > 0 and step > 0):
            raise ValueError("fishbones need n_laterals >= 1, length > 0 and step > 0")
        # Distance from the sub at the step ends; the last step is the remainder. The
        # 1e-9 margin avoids a tiny last step when the length is a multiple of step.
        s = np.r_[0.0, np.arange(step, length - 1e-9 * step, step), length]
        h = np.diff(s)
        # All steps turn about the same axis t × r_i, so step k makes the angle
        # exit_angle + build_angle·s_k with t, in the plane of t and r_i.
        theta = np.radians(exit_angle + build_angle * s[:-1])
        phase = np.radians(rotation + 360.0 * np.arange(n_laterals) / n_laterals)
        unit = lambda v: v / np.linalg.norm(v)
        ids = []
        for m in np.ravel(sub_md).astype(float):
            b, k, _ = self._chord(m, parent)
            t = unit(b.xyz[k + 1] - b.xyz[k])
            ref = np.eye(3)[1 if np.hypot(t[0], t[1]) < 1e-3 else 2]  # +y or +z
            ref = unit(ref - (ref @ t) * t)
            # Rotate ref about t by each lateral's phase (right-hand rule) to get r_i.
            side = np.cross(t, ref)
            radial = np.outer(np.cos(phase), ref) + np.outer(np.sin(phase), side)
            p0 = self.position(m, parent)
            for i, r in enumerate(radial):
                d = np.outer(np.cos(theta), t) + np.outer(np.sin(theta), r)
                pts = np.vstack((p0, p0 + np.cumsum(h[:, None] * d, axis=0)))
                lateral = Branch(m + s, pts, parent, f"fishbone@{m:g}#{i}")
                ids.append(self._append(lateral))
        return ids

    def transformed(
        self, offset=(0.0, 0.0, 0.0), angle: float = 0.0, mapaxes=None
    ) -> "Trajectory":
        """
        Return a copy of the trajectory mapped from map coordinates into the grid frame.

        Map x and y by the inverse of an ECLIPSE MAPAXES record or by a rotation about
        the map origin, then subtract ``offset`` from every point. Grids stay in their
        own frame; a corner-point grid, for example, keeps the frame of its COORD.

        :param offset: Vector (x, y, z) subtracted after the mapping [m]. For a grid
            with origin (x0, y0) in map coordinates and axes rotated counterclockwise by
            a, use ``transformed(offset=(x0, y0, 0)).transformed(angle=-a)``.
        :param angle: Counterclockwise rotation about the z axis [deg]:
            x' = x·cos a - y·sin a, y' = x·sin a + y·cos a.
        :param mapaxes: ECLIPSE MAPAXES record (X1, Y1, X0, Y0, X2, Y2): a point on the
            grid's +y axis, the grid origin o and a point on its +x axis. The grid
            coordinates (x, y) of a map point p solve x·e_x + y·e_y = p - o, with e_x
            and e_y the unit vectors from o to the axis points. This is the exact
            inverse of the grid-to-map transform of OPM and resdata, also for skewed or
            mirrored axes.
        :return: A new trajectory; this one is unchanged.
        :raises ValueError: If both ``mapaxes`` and a non-zero ``angle`` are given, or
            the axes have zero length or are collinear.
        """
        if mapaxes is None:  # axes whose inverse map is the rotation by angle
            c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
            o, ex, ey = np.zeros(2), np.array([c, -s]), np.array([s, c])
        elif angle:
            raise ValueError("give mapaxes or angle, not both")
        else:
            pts = np.reshape(np.asarray(mapaxes, dtype=float), (3, 2))
            o, axes = pts[1], pts[[2, 0]] - pts[1]
            with np.errstate(invalid="ignore", divide="ignore"):  # NaN if zero length
                ex, ey = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        det = ex[0] * ey[1] - ex[1] * ey[0]
        if not abs(det) > 1e-9:  # also true for a NaN det, from mapaxes or angle
            raise ValueError(
                f"zero-length or collinear axes (MAPAXES {mapaxes}, angle {angle})"
            )

        def to_grid(xyz):
            d = xyz[:, :2] - o
            x = (d[:, 0] * ey[1] - d[:, 1] * ey[0]) / det
            y = (ex[0] * d[:, 1] - ex[1] * d[:, 0]) / det
            return np.column_stack((x, y, xyz[:, 2])) - np.asarray(offset, dtype=float)

        return Trajectory([replace(b, xyz=to_grid(b.xyz)) for b in self.branches])

    def position(self, md, branch: int = 0) -> np.ndarray:
        """
        Return the points of a branch at given MDs, interpolated linearly in MD.

        :param md: MD, or array of MDs, within the branch's MD range [m].
        :param branch: Branch index.
        :return: Points [m], shape (..., 3), one per MD. They are computed with the
            arithmetic of PETREL_PipeGeometry and are exact at the stations.
        :raises ValueError: If an MD lies outside the branch's MD range.
        """
        b, k, f = self._chord(md, branch)
        p = b.xyz[k] + f[..., None] * (b.xyz[k + 1] - b.xyz[k])
        return np.where(f[..., None] == 1, b.xyz[k + 1], p)  # exact at the last MD too

    def _chord(self, md, branch):
        """
        Return the branch, and the chord index and fraction of each MD. A station's MD
        starts a chord; the last MD of the branch ends the last chord (fraction 1).
        Raise ValueError for an MD outside the branch's MD range.
        """
        b, md = self.branches[branch], np.asarray(md, dtype=float)
        if not np.all((md >= b.md[0]) & (md <= b.md[-1])):
            raise ValueError(f"MD not in [{b.md[0]}, {b.md[-1]}] m of branch {branch}")
        k = np.minimum(np.searchsorted(b.md, md, "right") - 1, b.md.size - 2)
        return b, k, (md - b.md[k]) / (b.md[k + 1] - b.md[k])

    def _append(self, branch: Branch) -> int:
        """
        Check the parent and kick-off of ``branch``, move the kick-off exactly onto the
        parent, warn about chords longer than their MD increment, and append the branch.
        """
        i, p, md0 = len(self.branches), branch.parent, branch.md[0]
        where = f"branch {i} ({branch.name!r})"
        if not (p == -1 if i == 0 else 0 <= p < i):
            raise ValueError(f"{where}: parent {p} is not an earlier branch")
        if i:  # position() raises for a kick-off MD outside the parent's MD range
            start = self.position(md0, p)
            if np.linalg.norm(start - branch.xyz[0]) > KICKOFF_TOL:
                raise ValueError(f"{where}: kick-off at MD {md0} m is off branch {p}")
            # exact, so that a skewed MAPAXES in transformed() has no offset to stretch
            branch = replace(branch, xyz=np.vstack((start, branch.xyz[1:])))
        short = branch.short_chords()
        if short.size:
            warnings.warn(
                f"{where}: {short.size} chord(s) longer than their MD increment, the "
                f"first at MD {branch.md[short[0]]} m; MD is kept as given",
                stacklevel=3,  # the caller of add_branch, add_fishbones or Trajectory()
            )
        self.branches.append(branch)
        return i
