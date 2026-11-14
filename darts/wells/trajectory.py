"""
Well paths for wells along arbitrary trajectories, in the grid frame: x and y in metres,
z the true vertical depth (TVD) in metres, positive down, in the engine depth frame.
Angles are in degrees.
"""

import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

KICKOFF_TOL = 1e-6  # [m] largest distance of a branch's first point from its parent


def _chord_md(xyz, md0=0.0):
    """Cumulative chord length of a polyline, starting at md0."""
    steps = np.diff(np.asarray(xyz, dtype=float), axis=0)
    return md0 + np.r_[0.0, np.cumsum(np.linalg.norm(steps, axis=1))]


def _rf(x):
    """Ratio factor (2/x)·tan(x/2) of minimum curvature; np.sinc keeps x = 0 exact."""
    return np.sinc(x / (2 * np.pi)) / np.cos(x / 2)


@dataclass(frozen=True, eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class Branch:
    """
    One polyline of a well path. A station repeating the previous one (same MD and
    point) is dropped; the arrays are stored read-only.

    :param md: Station measured depths, strictly increasing [m].
    :param xyz: Station points (n, 3) in the grid frame [m]; z is TVD, positive down.
    :param parent: Parent branch index; -1 only for the main bore (branch 0).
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
        md, xyz = md[keep], xyz[keep]  # copies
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
        :return: Indices of the chords longer than their MD increment by more than 1e-6
            of their length plus 1 µm; the 1 µm covers the rounding of short chords
            between map-scale (UTM) coordinates. XYZ decks may have such chords (OPM
            SPE1 WELTRAJ); they can give |ΔTVD| > ΔMD, which a DFM pipe does not allow.
        """
        chord = np.linalg.norm(np.diff(self.xyz, axis=0), axis=1)
        return np.flatnonzero(np.diff(self.md) < chord - 1e-6 * (chord + 1.0))


class Trajectory:
    """
    Well path as a tree of straight-chord polylines in the grid frame. Branch 0 is the
    main bore. Every other branch starts on its parent (its first point is the
    parent's position at its first MD, the kick-off) and parents precede children. MD
    inside a chord is the chord fraction of the station MDs (OPM/ResInsight
    convention), so MD may differ from arc length for XYZ input.

    :param branches: Branches, parents before children; a first point within
        KICKOFF_TOL of the parent is moved onto it.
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
        Main bore from stations; chords and MD are kept as given (OPM WELTRAJ, Petrel).

        :param xyz: Stations (n, 3) in the grid frame [m].
        :param md: Station MDs [m]; None: cumulative chord length from 0.
        :param name: Branch name.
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
        Main bore from a directional survey by minimum curvature (Sawaryn & Thorogood
        2005), resampled on its circular arcs so that no chord deviates from its arc by
        more than ``sagitta``. Every station carries its exact arc MD.

        :param md: Station MDs [m].
        :param inc: Inclinations from the downward vertical [deg], in [0, 180].
        :param azi: Azimuths clockwise from +y of the frame of ``start`` [deg] (map
            north for map coordinates, then transformed()).
        :param start: (x, y, TVD) of the first station [m].
        :param name: Branch name.
        :param sagitta: Largest distance between a chord and its arc [m].
        :param azimuth_offset: Added to every azimuth [deg] (declination, grid
            convergence): a clockwise rotation about the first station.
        :param extra_md: MDs in the survey MD range added as stations, which lie
            exactly on the arcs (e.g. control-volume faces and centres); one within
            1 nm of another station is merged with it [m].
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
        # dogleg by atan2(|t2 - t1|, |t2 + t1|): unlike asin, accurate near pi too
        beta = 2 * np.arctan2(*np.linalg.norm([t[1:] - t[:-1], t[1:] + t[:-1]], axis=2))
        flat = np.flatnonzero(beta > np.pi - 1e-6)  # antiparallel: no arc plane
        if flat.size:
            raise ValueError(f"survey: antiparallel tangents at MD {md[flat[0]]} m")
        extra = np.ravel(extra_md).astype(float)
        if not np.all((extra >= md[0]) & (extra <= md[-1])):
            raise ValueError("extra_md must lie within the survey MD range")
        # Pieces between stations and extra stations (MDs within 1 nm merged, so no
        # chord is near zero length), each cut into the fewest equal chords within
        # the sagitta: a chord of arc length s on radius R = ΔMD/β deviates from its
        # arc by R(1 - cos(s/2R)) <= s²/(8R).
        nodes = np.union1d(md, extra)
        nodes = nodes[np.r_[True, np.diff(nodes) > 1e-9]]
        mid = (nodes[:-1] + nodes[1:]) / 2  # a merge may move a leg end by 1 nm
        leg = np.minimum(np.searchsorted(md, mid, "right") - 1, dmd.size - 1)
        per_m = np.sqrt(beta[leg] / (8 * sagitta * dmd[leg]))  # chords per metre
        n = np.maximum(1, np.ceil(np.diff(nodes) * per_m)).astype(int)
        pieces = zip(nodes[:-1], nodes[1:], n, strict=True)
        sub = [np.linspace(*piece, endpoint=False) for piece in pieces]
        mds = np.r_[np.concatenate(sub), md[-1]]
        # Point at leg fraction f: tangent t(f) by slerp with the weights w(x) =
        # sin(x·β)/sin(β), and P(f) - P_k = (f·ΔMD/2)·RF(f·β)·(t_k + t(f)).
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
        Main bore from a whitespace-separated table, as PETREL_PipeGeometry reads it: a
        header line naming the columns, then one station per line; text after '#' is
        ignored. Chords and MD are kept as given.

        :param path: Table file.
        :param columns: Header names of MD, x, y and TVD (positive down), e.g.
            ('MD', 'X', 'Y', 'TVD') for Petrel exports whose Z is an elevation.
        :param name: Branch name; None: the file name without its suffix.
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
        Add a lateral given by its points.

        :param xyz: Points (n, 3) in the grid frame [m]; the first lies on the parent
            within KICKOFF_TOL and is moved onto it.
        :param md: Station MDs [m]; None: the parent MD at xyz[0] (where the parent
            first passes within KICKOFF_TOL), then cumulative chord lengths.
        :param parent: Parent branch index.
        :param name: Branch name.
        :return: Index of the new branch.
        """
        if md is None:
            xyz, b = np.array(xyz, dtype=float), self.branches[parent]  # a copy
            a, d = b.xyz[:-1], np.diff(b.xyz, axis=0)
            u = np.clip(((xyz[0] - a) * d).sum(axis=1) / (d * d).sum(axis=1), 0, 1)
            on = np.linalg.norm(a + u[:, None] * d - xyz[0], axis=1) <= KICKOFF_TOL
            if not on.any():
                raise ValueError(f"branch {name!r}: xyz[0] is not on branch {parent}")
            k = np.argmax(on)
            md0 = (1 - u[k]) * b.md[k] + u[k] * b.md[k + 1]  # exact at the chord ends
            xyz[0] = self.position(md0, parent)  # moved before the chord MDs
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
        Add fishbone laterals as ResInsight's generator is described (clean-room). At a
        sub, lateral i lies in the plane of the bore tangent t and the radial direction
        r_i = Rot(t, rotation + 360·i/n_laterals)·r_ref, a right-handed rotation in
        (x, y, TVD), with r_ref the unit projection normal to t of +z (down), or of +y
        for a bore within 1e-3 rad of vertical. ResInsight's z axis points up, so
        ``rotation`` is not claimed to give ResInsight's lateral directions. A lateral
        leaves at ``exit_angle`` from t and turns away from t by ``build_angle`` per
        metre, in steps of ``step`` (the last one the remainder). Lateral MD = sub MD +
        length along the lateral. The defaults are ResInsight's; Klovning (2016)
        needles are n_laterals=4, length=12, exit_angle=90, build_angle=0.

        :param sub_md: MDs of the subs on the parent [m].
        :param n_laterals: Laterals per sub.
        :param length: Lateral length [m].
        :param exit_angle: Angle between the bore and the lateral at the sub [deg].
        :param build_angle: Turn rate [deg/m].
        :param rotation: Angle of lateral 0 about the bore tangent from r_ref [deg].
        :param step: March step [m].
        :param parent: Parent branch index.
        :return: Indices of the new branches, sub by sub.
        """
        if not (n_laterals >= 1 and length > 0 and step > 0):
            raise ValueError("fishbones need n_laterals >= 1, length > 0 and step > 0")
        # MD along a lateral in steps of `step`, the last one the remainder (1e-9:
        # rounding of a length that is a multiple of the step)
        s = np.r_[0.0, np.arange(step, length - 1e-9 * step, step), length]
        h = np.diff(s)
        # Every step turns about the same axis t × r_i, so step k leaves at the angle
        # exit + build·s_k to t in the plane of t and r_i.
        theta = np.radians(exit_angle + build_angle * s[:-1])
        phase = np.radians(rotation + 360.0 * np.arange(n_laterals) / n_laterals)
        unit = lambda v: v / np.linalg.norm(v)
        ids = []
        for m in np.ravel(sub_md).astype(float):
            b, k, _ = self._chord(m, parent)
            t = unit(b.xyz[k + 1] - b.xyz[k])
            ref = np.eye(3)[1 if np.hypot(t[0], t[1]) < 1e-3 else 2]  # +y or +z
            ref = unit(ref - (ref @ t) * t)
            # r_i: ref rotated about t (right-hand rule) by the lateral's phase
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
        Map frame to grid frame: x and y by the inverse of a MAPAXES record or by a
        rotation about the map origin, then ``offset`` is subtracted; z is only
        shifted. Grids are used as given (opmcpg takes COORD as is), so the trajectory
        moves into their frame.

        :param offset: Subtracted from (x, y, z) last, in the grid frame [m]. A grid
            with map origin o, rotated counterclockwise by a, takes
            ``transformed(offset=o).transformed(angle=-a)``.
        :param angle: Counterclockwise rotation of the path about the z axis [deg]:
            x' = x·cos a - y·sin a, y' = x·sin a + y·cos a (``azimuth_offset`` of
            from_survey turns clockwise).
        :param mapaxes: (X1, Y1, X0, Y0, X2, Y2) as in ECLIPSE: a point on the grid +y
            axis, the grid origin and a point on the +x axis, in map coordinates. Grid
            (x, y) solves x·e_x + y·e_y = p - o, the exact inverse of the affine
            grid-to-map transform of OPM and resdata, also for skew or flipped axes.
        :return: A new Trajectory.
        """
        if mapaxes is None:  # the rotation is the inverse map of these axes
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
        if not abs(det) > 1e-9:  # also true for NaN (from either input)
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
        :param md: MD or array of MDs within the branch's MD range [m].
        :param branch: Branch index.
        :return: Points (..., 3) by chord-fraction interpolation, bitwise as
            PETREL_PipeGeometry interpolates, so exactly the stations at their MDs [m].
        """
        b, k, f = self._chord(md, branch)
        p = b.xyz[k] + f[..., None] * (b.xyz[k + 1] - b.xyz[k])
        return np.where(f[..., None] == 1, b.xyz[k + 1], p)  # exact at TD too

    def _chord(self, md, branch):
        """Branch, chord indices and fractions of MDs (a station starts a chord)."""
        b, md = self.branches[branch], np.asarray(md, dtype=float)
        if not np.all((md >= b.md[0]) & (md <= b.md[-1])):
            raise ValueError(f"MD not in [{b.md[0]}, {b.md[-1]}] m of branch {branch}")
        k = np.minimum(np.searchsorted(b.md, md, "right") - 1, b.md.size - 2)
        return b, k, (md - b.md[k]) / (b.md[k + 1] - b.md[k])

    def _append(self, branch: Branch) -> int:
        """
        Check the parent and the kick-off of a branch, move its first point exactly
        onto the parent, warn about short chords and append it.
        """
        i, p, md0 = len(self.branches), branch.parent, branch.md[0]
        where = f"branch {i} ({branch.name!r})"
        if not (p == -1 if i == 0 else 0 <= p < i):
            raise ValueError(f"{where}: parent {p} is not an earlier branch")
        if i:  # position() raises for a kick-off MD outside the parent's MD range
            start = self.position(md0, p)
            if np.linalg.norm(start - branch.xyz[0]) > KICKOFF_TOL:
                raise ValueError(f"{where}: kick-off at MD {md0} m is off branch {p}")
            # exact, so that transformed() keeps it: a skew MAPAXES stretches offsets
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
