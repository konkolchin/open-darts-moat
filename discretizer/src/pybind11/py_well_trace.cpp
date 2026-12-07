#include <memory>
#include <optional>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "mesh/mesh.h"
#include "mesh/well_trace.h"
#include "py_global.h"

namespace py = pybind11;
using namespace pybind11::literals;
namespace mw = mesh::wells;

namespace
{
template <class T> using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

/// A cell source and the Python objects whose memory it references without a copy.
struct PyCellSource
{
	std::unique_ptr<mw::CellSource> src;
	std::vector<py::object> keep;
};

void need(bool ok, const std::string& msg)
{
	if (!ok)
		throw py::value_error(msg);
}

/// Moves a vector into a numpy array without a copy: a capsule, the array's base object, owns the vector.
template <class T> py::array_t<T> numpy(std::vector<T>&& v, std::vector<py::ssize_t> shape = {})
{
	if (shape.empty())
		shape = {(py::ssize_t)v.size()};
	auto h = std::make_unique<std::vector<T>>(std::move(v));
	py::capsule owner(h.get(), [](void* p) { delete static_cast<std::vector<T>*>(p); });
	return py::array_t<T>(shape, h.release()->data(), owner);  // the capsule owns the vector from here on
}

std::unique_ptr<PyCellSource> wrap(std::unique_ptr<mw::CellSource> src, std::vector<py::object> keep = {})
{
	auto s = std::make_unique<PyCellSource>();
	s->src = std::move(src);
	s->keep = std::move(keep);
	return s;
}

const double* point(const Arr<double>& v, py::ssize_t n)
{
	need(v.size() == n, "orient: points need " + std::to_string(n) + " coordinates");
	return v.data();
}
} // namespace

void pybind_well_trace(py::module& m)
{
	auto cls = py::class_<PyCellSource>(m, "WellCellSource", py::module_local(), R"(
Cells that a well trajectory can cross, for the exact well tracer of darts.wells.

Create a source with box(), corner_point(), cells() or gmsh_mesh(). The source subtracts an integer offset, origin, from
all coordinates; origin is set when the source is created, to the floor of the smallest input coordinate on each axis.
trace() and locate() take unshifted coordinates. The first trace() or locate() builds a search index, which
is freed with the object. Do not change the source (set_active(), set_surfaces() or the arrays that it references) while
another thread uses it.)");
	cls.def_static(
		   "box",
		   [](Arr<double> x_edges, Arr<double> y_edges, Arr<double> z_faces) {
			   need(x_edges.ndim() == 1 && x_edges.size() >= 2, "x_edges: 1-D array of nx + 1 values");
			   need(y_edges.ndim() == 1 && y_edges.size() >= 2, "y_edges: 1-D array of ny + 1 values");
			   const int64_t nx = x_edges.size() - 1, ny = y_edges.size() - 1;
			   need(z_faces.ndim() == 3 && z_faces.shape(0) == nx && z_faces.shape(1) == ny && z_faces.shape(2) >= 2,
			        "z_faces: array of shape (nx, ny, nz + 1)");
			   return wrap(mw::make_box_source(nx, ny, z_faces.shape(2) - 1, x_edges.data(), y_edges.data(),
			                                   z_faces.data()));
		   },
		   "x_edges"_a, "y_edges"_a, "z_faces"_a, R"(
Create the source of a grid of axis-aligned boxes; the source copies the arrays. Cell i + nx (j + ny k) spans x_edges[i]
to x_edges[i + 1] in x, y_edges[j] to y_edges[j + 1] in y, and z_faces[i, j, k] to z_faces[i, j, k + 1] in z.

:param x_edges: Cell edges along x, nx + 1 values that do not decrease [m].
:param y_edges: Cell edges along y, ny + 1 values that do not decrease [m].
:param z_faces: Layer faces of each column (i, j), shape (nx, ny, nz + 1) [m].)")
		.def_static(
			"corner_point",
			[](int64_t nx, int64_t ny, int64_t nz, Arr<double> coord, Arr<double> zcorn) {
				need(coord.size() == 6 * (nx + 1) * (ny + 1), "coord: 6 (nx + 1) (ny + 1) values expected");
				need(zcorn.size() == 8 * nx * ny * nz, "zcorn: 8 nx ny nz values expected");
				return wrap(mw::make_corner_point_source(nx, ny, nz, coord.data(), zcorn.data()), {coord, zcorn});
			},
			"nx"_a, "ny"_a, "nz"_a, "coord"_a, "zcorn"_a, R"(
Create the source of a corner-point grid with every cell, active or not; coord and zcorn are referenced, not copied.

:param nx: Number of cells along i.
:param ny: Number of cells along j.
:param nz: Number of cells along k.
:param coord: COORD, the top and bottom points of each pillar: 6 (nx + 1) (ny + 1) values [m].
:param zcorn: ZCORN, the z of the 8 corners of each cell: 8 nx ny nz values [m].)")
		.def_static(
			"cells",
			[](Arr<double> nodes, Arr<int64_t> offsets, Arr<int64_t> cell_nodes) {
				need(nodes.ndim() == 2 && nodes.shape(1) == 3, "nodes: array of shape (n_nodes, 3)");
				need(offsets.ndim() == 1 && offsets.size() >= 1, "offsets: 1-D array of n_cells + 1 values");
				need(cell_nodes.ndim() == 1 && offsets.at(offsets.size() - 1) == cell_nodes.size(),
				     "cell_nodes: 1-D array of offsets[-1] node ids");
				return wrap(mw::make_cell_source(nodes.data(), nodes.shape(0), offsets.data(), cell_nodes.data(),
				                                 offsets.size() - 1),
				            {offsets, cell_nodes});
			},
			"nodes"_a, "offsets"_a, "cell_nodes"_a, R"(
Create the source of polyhedral cells with 4, 5, 6 or 8 nodes in VTK (= gmsh) order: tetrahedra, pyramids, prisms and
hexahedra. The nodes are copied; offsets and cell_nodes are referenced, not copied.

:param nodes: Node coordinates, shape (n_nodes, 3) [m].
:param offsets: n_cells + 1 row offsets from 0: cell c has the nodes cell_nodes[offsets[c]:offsets[c + 1]].
:param cell_nodes: Node ids of all cells, concatenated.)")
		.def_static(
			"gmsh_mesh",
			[](const mesh::Mesh& mesh, std::optional<Arr<double>> aperture) {
				return wrap(mw::make_gmsh_source(mesh, aperture ? aperture->data() : nullptr, aperture ? aperture->size() : 0));
			},
			"mesh"_a, "aperture"_a = py::none(), py::keep_alive<0, 1>(), R"(
Create the source of a gmsh Mesh, which the source keeps alive. Its cells are the MATRIX elements (cell c is element c),
referenced without a copy; the FRACTURE elements become fracture surfaces with their element ids as ids.

:param mesh: The gmsh Mesh.
:param aperture: Fracture apertures [m], one per FRACTURE element or one for all; None uses Mesh.init_apertures.)")
		.def(
			"set_active",
			[](PyCellSource& self, Arr<uint8_t> mask) {
				need(mask.ndim() == 1 && mask.size() == self.src->n_cells(), "set_active: one value per cell");
				self.src->active.assign(mask.data(), mask.data() + mask.size());
			},
			"mask"_a, R"(
Mark the active cells, which have an engine cell. A piece or point in several cells goes to the active cell with the
lowest id, or to the lowest id if none is active. Without a mask, all cells count as active.

:param mask: One value per cell: 1 for an active cell, 0 for an inactive one.)")
		.def(
			"set_surfaces",
			[](PyCellSource& self, Arr<double> nodes, Arr<int64_t> offsets, Arr<int64_t> surf_nodes, Arr<int64_t> ids,
			   Arr<double> aperture) {
				need(nodes.ndim() == 2 && nodes.shape(1) == 3, "nodes: array of shape (n_nodes, 3)");
				need(offsets.ndim() == 1 && offsets.size() >= 1, "offsets: 1-D array of n_polygons + 1 values");
				const int64_t n = offsets.size() - 1;
				need(surf_nodes.size() == offsets.at(n), "surf_nodes: offsets[-1] node ids expected");
				need(ids.size() == n && aperture.size() == n, "ids, aperture: one value per polygon");
				self.src->set_surfaces(nodes.data(), nodes.shape(0), offsets.data(), surf_nodes.data(), ids.data(),
				                       aperture.data(), n);
			},
			"nodes"_a, "offsets"_a, "surf_nodes"_a, "ids"_a, "aperture"_a, R"(
Set the fracture polygons; call it before the first trace() or locate(). The source copies the arrays. trace() returns
the parts of the chords inside the polygons, thickened to their apertures, as fracture pieces.

:param nodes: Node coordinates, shape (n_nodes, 3) [m].
:param offsets: n_polygons + 1 row offsets from 0: polygon p has the 3 or 4 nodes surf_nodes[offsets[p]:offsets[p + 1]].
:param surf_nodes: Node ids of all polygons, concatenated.
:param ids: Id of each polygon, which trace() returns in s_id.
:param aperture: Aperture of each polygon, finite and not negative [m].)")
		.def(
			"trace",
			[](PyCellSource& self, Arr<int64_t> branch_ptr, Arr<double> xyz, int n_threads) {
				need(branch_ptr.ndim() == 1 && branch_ptr.size() >= 1, "branch_ptr: 1-D array of n_branches + 1 offsets");
				need(xyz.ndim() == 2 && xyz.shape(1) == 3, "xyz: array of shape (n_points, 3)");
				need(branch_ptr.at(branch_ptr.size() - 1) == xyz.shape(0), "branch_ptr: must end at len(xyz)");
				mw::TraceResult r;
				{
					py::gil_scoped_release nogil;
					r = mw::trace(*self.src, branch_ptr.data(), branch_ptr.size() - 1, xyz.data(), n_threads);
				}
				const mw::TraceStats& s = r.stats;
				py::dict stats("n_gathered"_a = s.n_gathered, "n_candidates"_a = s.n_candidates, "n_kernel"_a = s.n_kernel,
				               "n_locate"_a = s.n_locate, "n_fallback"_a = s.n_fallback, "n_boundary"_a = s.n_boundary,
				               "n_overlap"_a = s.n_overlap, "n_degenerate"_a = s.n_degenerate, "n_items"_a = s.n_items,
				               "index_bytes"_a = s.index_bytes);
				return py::dict("branch"_a = numpy(std::move(r.branch)), "chord"_a = numpy(std::move(r.chord)),
				                "cell"_a = numpy(std::move(r.cell)), "t0"_a = numpy(std::move(r.t0)),
				                "t1"_a = numpy(std::move(r.t1)), "flag"_a = numpy(std::move(r.flag)),
				                "deg_row"_a = numpy(std::move(r.deg_row)), "deg_cell"_a = numpy(std::move(r.deg_cell)),
				                "s_branch"_a = numpy(std::move(r.s_branch)), "s_chord"_a = numpy(std::move(r.s_chord)),
				                "s_id"_a = numpy(std::move(r.s_id)), "s_t0"_a = numpy(std::move(r.s_t0)),
				                "s_t1"_a = numpy(std::move(r.s_t1)), "stats"_a = stats);
			},
			"branch_ptr"_a, "xyz"_a, "n_threads"_a = 0, R"(
Trace well branches, polylines whose chords join consecutive points, through the cells.

Each chord is cut into pieces that each lie in one cell or in no cell; adjacent parts with the same cell and flag form
one piece, and a zero-length chord gives none. The result is bitwise identical for any number of threads.

:param branch_ptr: n_branches + 1 offsets from 0 to len(xyz): branch b has the points branch_ptr[b] to
    branch_ptr[b + 1] - 1.
:param xyz: Points of all branches, concatenated, shape (n_points, 3) [m].
:param n_threads: Number of OpenMP threads; 0 or less uses the OpenMP default.
:return: Dict of arrays with one row per piece, ordered by branch, chord and position along the chord:

    - branch, chord, cell: the branch, the chord within it, and the cell that owns the piece (-1 for none).
    - t0, t1: the chord fractions (0 to 1) of the piece ends.
    - flag: bit flags. GAP: no cell, between pieces in cells of the branch. OUTSIDE: no cell, before or after all pieces
      in cells. OVERLAP: several cells contain the piece; the lowest active id owns it, else the lowest id. BOUNDARY:
      the piece lies on cell faces; the owner contains its midpoint after a symbolic perturbation. DEGENERATE: no
      perturbation decides the owner, so cell is -1.
    - deg_row, deg_cell: pairs of a DEGENERATE row and a cell whose boundary contains it.
    - s_branch, s_chord, s_id, s_t0, s_t1: the parts of chords inside the fractures of set_surfaces(), with their
      branch, chord, fracture id and chord fractions.
    - stats: counters for diagnostics. n_gathered, n_candidates: index items and candidate cells met by the chords.
      n_kernel: crossings found by the exact tests, counted per triangle. n_locate: point-in-cell tests. n_boundary,
      n_overlap, n_degenerate: intervals (the parts of a chord between crossings) with that flag, n_fallback of the
      BOUNDARY ones only after the first perturbation. n_items, index_bytes: items (columns or cells) and size in bytes
      of the cell index.)")
		.def(
			"locate",
			[](PyCellSource& self, Arr<double> xyz) {
				need(xyz.ndim() == 2 && xyz.shape(1) == 3, "xyz: array of shape (n_points, 3)");
				mw::PointOwners r;
				{
					py::gil_scoped_release nogil;
					r = mw::locate_points(*self.src, xyz.data(), xyz.shape(0));
				}
				return py::dict("cell"_a = numpy(std::move(r.cell)), "flag"_a = numpy(std::move(r.flag)),
				                "closure_ptr"_a = numpy(std::move(r.closure_ptr)), "closure"_a = numpy(std::move(r.closure)));
			},
			"xyz"_a, R"(
Find the owners of points by the rules of trace(), and the cells that contain them.

:param xyz: Points, shape (n_points, 3) [m].
:return: Dict of arrays:

    - cell: the cell that owns each point, -1 for none.
    - flag: 0 inside one cell; BOUNDARY, OVERLAP or DEGENERATE as in trace(); OUTSIDE if no cell contains the point.
    - closure_ptr, closure: the cells that contain each point, boundary included, in ascending order: point i has the
      cells closure[closure_ptr[i]:closure_ptr[i + 1]].)")
		.def(
			"frames",
			[](PyCellSource& self, Arr<int64_t> cells, const std::string& mode) {
				need(cells.ndim() == 1, "cells: 1-D array of cell ids");
				need(mode == "hex_ecl" || mode == "moments", "frames: mode 'hex_ecl' or 'moments'");
				const bool hex = mode == "hex_ecl";
				const int64_t n = cells.size();
				std::vector<double> R(hex ? 9 * n : 0), D(hex ? 3 * n : 0), V(n), M(hex ? 0 : 6 * n), W(hex ? 9 * n : 0);
				int64_t n_collapsed;
				{
					py::gil_scoped_release nogil;
					n_collapsed = mw::cell_frames(*self.src, cells.data(), n, hex ? mw::FrameMode::HEX_ECL : mw::FrameMode::MOMENTS,
					                             hex ? R.data() : nullptr, hex ? D.data() : nullptr, V.data(),
					                             hex ? nullptr : M.data(), hex ? W.data() : nullptr);
				}
				if (!hex)
					return py::dict("V"_a = numpy(std::move(V)), "M"_a = numpy(std::move(M), {n, 6}), "n_collapsed"_a = n_collapsed);
				return py::dict("R"_a = numpy(std::move(R), {n, 3, 3}), "D"_a = numpy(std::move(D), {n, 3}),
				                "V"_a = numpy(std::move(V)), "W"_a = numpy(std::move(W), {n, 3, 3}), "n_collapsed"_a = n_collapsed);
			},
			"cells"_a, "mode"_a = "hex_ecl", R"(
Compute the volumes of cells, and their frames and sizes or their second moments.

:param cells: Cell ids.
:param mode: 'hex_ecl' (hexahedra only) or 'moments'.
:return: Dict of arrays with one row per cell, and n_collapsed, the number of collapsed cells. Both modes return V (n,),
    the unsigned volume with each quadrilateral face split into 4 triangles around its centre. In 'hex_ecl' mode, where
    the I, J and K vectors join the corner means of the -d and +d faces for d = I, J, K, it also returns:

    - R (n, 3, 3): the rows e1, e2, e3 of the symmetric ECLIPSE frame; the identity for a collapsed cell, where
      |I x J| <= 1e-12 |I| |J|.
    - D (n, 3): OPM's getCellDims: the horizontal lengths of I and J, and the z component of K with its sign.
    - W (n, 3, 3): the two-point flux approximation (TPFA) weights. Row d holds m_a s_a for each axis a, with m the d
      vector and s the vector area of the +d face minus that of the -d face (outward on a right-handed cell).

    In 'moments' mode it also returns M (n, 6): the central second moments per unit volume (xx, xy, xz, yy, yz, zz),
    zero for a collapsed cell, whose signed volume is at most 1e-12 of the sum of its absolute tetrahedron volumes.)")
		.def_property_readonly("n_cells", [](const PyCellSource& self) { return self.src->n_cells(); })
		.def_property_readonly("origin", [](const PyCellSource& self) { return self.src->origin; })
		.def_static(
			"orient2d",
			[](Arr<double> a, Arr<double> b, Arr<double> c) {
				return mw::orient2d_sign(point(a, 2), point(b, 2), point(c, 2));
			},
			"a"_a, "b"_a, "c"_a,
			"Return the exact sign of Shewchuk's orient2d for the 2-D points a, b, c: +1 if they turn "
			"counterclockwise, -1 if clockwise, 0 if they are collinear.")
		.def_static(
			"orient3d",
			[](Arr<double> a, Arr<double> b, Arr<double> c, Arr<double> d) {
				return mw::orient3d_sign(point(a, 3), point(b, 3), point(c, 3), point(d, 3));
			},
			"a"_a, "b"_a, "c"_a, "d"_a,
			"Return the exact sign of Shewchuk's orient3d for the 3-D points a, b, c, d: the sign of "
			"det[a - d; b - d; c - d], 0 if the points are coplanar.");
	for (auto [name, value] : {std::pair{"GAP", mw::GAP}, {"OUTSIDE", mw::OUTSIDE}, {"OVERLAP", mw::OVERLAP},
	                            {"BOUNDARY", mw::BOUNDARY}, {"DEGENERATE", mw::DEGENERATE}})
		cls.attr(name) = (int)value;
}
