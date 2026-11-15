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

/// Moves a vector into a numpy array owned by a capsule (no copy).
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
Cells a well trajectory can cross, for the exact tracer of darts.wells. Coordinates are shifted once by the integer
`origin`; inputs and outputs of trace() and locate() are unshifted. The first trace() or locate() builds the index,
which is freed with the object; do not change the source (set_active, set_surfaces, arrays it references) while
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
		   "x_edges"_a, "y_edges"_a, "z_faces"_a,
		   "Structured box grid in its geometric frame: cell i + nx (j + ny k) spans [x_i, x_i+1] x [y_j, y_j+1] x "
		   "[z_faces[i, j, k], z_faces[i, j, k + 1]] (copied).")
		.def_static(
			"corner_point",
			[](int64_t nx, int64_t ny, int64_t nz, Arr<double> coord, Arr<double> zcorn) {
				need(coord.size() == 6 * (nx + 1) * (ny + 1), "coord: 6 (nx + 1) (ny + 1) values expected");
				need(zcorn.size() == 8 * nx * ny * nz, "zcorn: 8 nx ny nz values expected");
				return wrap(mw::make_corner_point_source(nx, ny, nz, coord.data(), zcorn.data()), {coord, zcorn});
			},
			"nx"_a, "ny"_a, "nz"_a, "coord"_a, "zcorn"_a,
			"Corner-point grid (COORD, ZCORN), referenced without a copy; every cell, active or not.")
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
			"nodes"_a, "offsets"_a, "cell_nodes"_a,
			"Polyhedral cells as CSR rows of 4, 5, 6 or 8 node ids in VTK (= gmsh) order; nodes are copied.")
		.def_static(
			"gmsh_mesh",
			[](const mesh::Mesh& mesh, std::optional<Arr<double>> aperture) {
				return wrap(mw::make_gmsh_source(mesh, aperture ? aperture->data() : nullptr, aperture ? aperture->size() : 0));
			},
			"mesh"_a, "aperture"_a = py::none(), py::keep_alive<0, 1>(),
			"The MATRIX region of a gmsh Mesh (cell c = element c), referenced without a copy, and its FRACTURE region "
			"as surfaces (ids = element ids) with `aperture` [m], one value per FRACTURE element or one for all "
			"(default: the Mesh's init_apertures).")
		.def(
			"set_active",
			[](PyCellSource& self, Arr<uint8_t> mask) {
				need(mask.ndim() == 1 && mask.size() == self.src->n_cells(), "set_active: one value per cell");
				self.src->active.assign(mask.data(), mask.data() + mask.size());
			},
			"mask"_a, "Engine cells (1): an overlap goes to an active cell first, then to the lowest id.")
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
			"nodes"_a, "offsets"_a, "surf_nodes"_a, "ids"_a, "aperture"_a,
			"Fracture polygons (3 or 4 nodes, CSR) with ids and apertures [m]; set before the first trace.")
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
Trace branches (polylines concatenated in xyz, branch b = points branch_ptr[b] .. branch_ptr[b + 1] - 1).
Returns one row per piece of a chord in one cell or in no cell: branch, chord (in the branch), cell (-1: none),
t0, t1 (chord fractions), flag (GAP, OUTSIDE, OVERLAP, BOUNDARY, DEGENERATE); deg_row, deg_cell: the cells whose
closure contains each DEGENERATE row; fracture pieces s_branch, s_chord, s_id, s_t0, s_t1; and 'stats'. Bitwise
identical for any n_threads (0: the OpenMP default).)")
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
Owners of points by the rules of trace(): cell (-1: none) and flag (BOUNDARY, OVERLAP, DEGENERATE; OUTSIDE when no
closure contains the point), and the cells whose closure contains each point (CSR closure_ptr, closure).)")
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
'hex_ecl' (hexahedra): R (n, 3, 3), rows e1, e2, e3 of the symmetric ECLIPSE frame (identity for collapsed cells,
counted in n_collapsed); D (n, 3) = OPM getCellDims DX, DY, DZ; V (n,) the fan volume; W (n, 3, 3) the TPFA
weights, row d (I, J, K) m_a s_a per axis a: m the difference of the +d and -d face-corner means, s the vector area
of the +d face minus that of the -d face (outward on a right-handed cell). 'moments': V and M (n, 6), the central
second moments (xx, xy, xz, yy, yz, zz) per unit volume (zeros for cells of zero signed volume, counted in
n_collapsed).)")
		.def_property_readonly("n_cells", [](const PyCellSource& self) { return self.src->n_cells(); })
		.def_property_readonly("origin", [](const PyCellSource& self) { return self.src->origin; })
		.def_static(
			"orient2d",
			[](Arr<double> a, Arr<double> b, Arr<double> c) {
				return mw::orient2d_sign(point(a, 2), point(b, 2), point(c, 2));
			},
			"a"_a, "b"_a, "c"_a, "Exact sign of orient2d (Shewchuk): +1 if a, b, c turn counterclockwise.")
		.def_static(
			"orient3d",
			[](Arr<double> a, Arr<double> b, Arr<double> c, Arr<double> d) {
				return mw::orient3d_sign(point(a, 3), point(b, 3), point(c, 3), point(d, 3));
			},
			"a"_a, "b"_a, "c"_a, "d"_a, "Exact sign of orient3d (Shewchuk): sign of det[a - d; b - d; c - d].");
	for (auto [name, value] : {std::pair{"GAP", mw::GAP}, {"OUTSIDE", mw::OUTSIDE}, {"OVERLAP", mw::OVERLAP},
	                            {"BOUNDARY", mw::BOUNDARY}, {"DEGENERATE", mw::DEGENERATE}})
		cls.attr(name) = (int)value;
}
