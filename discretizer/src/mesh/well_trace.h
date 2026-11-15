#ifndef MESH_WELL_TRACE_H_
#define MESH_WELL_TRACE_H_

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace mesh
{
	class Mesh;
}

/// Exact intersection of well trajectories (straight chords) with the cells of a mesh.
///
/// Geometry contract: a cell is the closed surface of its faces, every quadrilateral face being the fan of 4
/// triangles around its canonical centre ((v0 + v2) + (v1 + v3)) / 4, which neighbours sharing the 4 corners
/// build bit-identically. Every ownership decision uses Shewchuk's exact orient2d/orient3d on that surface;
/// floating point only gives the chord parameters of breakpoints and pieces.
namespace mesh::wells
{
	using Point = std::array<double, 3>;

	/// Row flags of a trace (INACTIVE, 32, is added in Python).
	enum Flag : uint8_t
	{
		GAP = 1,         // no cell, between cells of the branch
		OUTSIDE = 2,     // no cell, before the first or after the last cell of the branch
		OVERLAP = 4,     // several cells own the piece: the first active cell, then the lowest id, is kept
		BOUNDARY = 8,    // the piece lies on cell surfaces; its owner contains the symbolically perturbed midpoint
		DEGENERATE = 16  // on a cell closure, but no perturbation resolves the owner (cell -1)
	};

	struct Index;

	/// Read-only cells a well can cross. Coordinates are shifted by `origin` (integer per axis, the floor of the
	/// minimum coordinate) once, at construction; trajectories are shifted the same way. The first trace or locate
	/// indexes the source; it must not be changed (set_active, set_surfaces, the arrays it references) while another
	/// thread uses it.
	class CellSource
	{
	public:
		virtual ~CellSource();
		virtual int64_t n_cells() const = 0;
		/// Corners of cell c, shifted, in VTK order (hexahedra: CPG corner order mapped by [0,1,3,2,4,5,7,6]);
		/// returns the corner count 4 (tetrahedron), 5 (pyramid), 6 (prism) or 8 (hexahedron).
		virtual int corners(int64_t c, std::array<Point, 8>& x) const = 0;
		/// Axis-aligned boxes decide containment by coordinate comparisons.
		virtual bool is_box() const { return false; }
		/// Structured sources: minimum and maximum corner z of cell c (shifted).
		virtual void zrange(int64_t c, double& lo, double& hi) const;
		/// Structured sources: x, y extent of column col = i + nx j between the shifted depths z0 <= z1.
		virtual void column_xy(int64_t col, double z0, double z1, Point& lo, Point& hi) const;

		/// Structured sources number cells i + nx (j + ny k) and index columns; nx = 0 for polyhedral sources.
		int64_t nx = 0, ny = 0, nz = 0;
		Point origin{};
		/// Optional, one entry per cell, 1 = engine cell: an overlap goes to an active cell first.
		std::vector<uint8_t> active;

		/// Fracture polygons with 3 or 4 nodes (unshifted xyz, CSR rows), their ids and apertures [m]; before the first
		/// trace or locate, which indexes them.
		void set_surfaces(const double* xyz, int64_t n_points, const int64_t* offsets, const int64_t* nodes,
		                  const int64_t* ids, const double* aperture, int64_t n_polygons);
		std::vector<Point> s_points;
		std::vector<int64_t> s_offsets, s_nodes, s_id;
		std::vector<double> s_aperture;

		/// Bounding-volume hierarchies of the cells and the fracture polygons, built on the first trace or locate
		/// (thread-safe) and released with the source.
		const Index& index() const;

	private:
		mutable std::once_flag index_once_;
		mutable std::unique_ptr<Index> index_;
	};

	/// Structured box grid: x_edges (nx + 1), y_edges (ny + 1), z_faces (nx, ny, nz + 1) in C order (copied).
	std::unique_ptr<CellSource> make_box_source(int64_t nx, int64_t ny, int64_t nz, const double* x_edges,
	                                            const double* y_edges, const double* z_faces);
	/// Corner-point grid: COORD (6 (nx + 1) (ny + 1)) and ZCORN (8 nx ny nz), referenced without a copy; corners
	/// as Mesh::calc_cell_nodes computes them, for every cell, active or not.
	std::unique_ptr<CellSource> make_corner_point_source(int64_t nx, int64_t ny, int64_t nz, const double* coord,
	                                                     const double* zcorn);
	/// Polyhedral cells: nodes (n_nodes x 3, copied and shifted), CSR rows of 4, 5, 6 or 8 node ids (VTK order,
	/// referenced without a copy).
	std::unique_ptr<CellSource> make_cell_source(const double* nodes, int64_t n_nodes, const int64_t* offsets,
	                                             const int64_t* cell_nodes, int64_t n_cells);
	/// The MATRIX region of a gmsh Mesh, referenced without a copy (cell c is element c), and its FRACTURE region as
	/// surfaces (ids = element ids) with apertures [m]: n_aperture values, one per FRACTURE element or one for all;
	/// null: the Mesh's init_apertures.
	std::unique_ptr<CellSource> make_gmsh_source(const Mesh& mesh, const double* aperture, int64_t n_aperture);

	/// Counters of a trace: items of the cell index met per chord (n_gathered) and candidate cells after their box
	/// test, breakpoints from the crossing kernel, locate calls; per elementary interval owners by perturbation
	/// (n_boundary), past the first perturbation (n_fallback), overlaps and unresolved intervals; the cell index
	/// (items: columns or cells; its size in bytes, columns included).
	struct TraceStats
	{
		int64_t n_gathered = 0, n_candidates = 0, n_kernel = 0, n_locate = 0, n_fallback = 0, n_boundary = 0,
		        n_overlap = 0, n_degenerate = 0, n_items = 0, index_bytes = 0;
	};

	/// One row per piece of a chord in one cell (or in no cell), ordered by branch, chord and chord parameter t;
	/// adjacent elementary intervals with the same owner and flag form one piece. deg_row, deg_cell list the cells
	/// whose closure contains a DEGENERATE row (sorted pairs). Fracture pieces (s_*) are the parts of the chords
	/// inside the fracture prisms (polygons thickened to their aperture).
	struct TraceResult
	{
		std::vector<int32_t> branch, chord;
		std::vector<int64_t> cell;
		std::vector<double> t0, t1;
		std::vector<uint8_t> flag;
		std::vector<int64_t> deg_row, deg_cell;
		std::vector<int32_t> s_branch, s_chord;
		std::vector<int64_t> s_id;
		std::vector<double> s_t0, s_t1;
		TraceStats stats;
	};

	/// Traces all branches: polylines concatenated in xyz (unshifted, n_points x 3), branch b spanning points
	/// branch_ptr[b] .. branch_ptr[b + 1] - 1. Zero-length chords give no row. OpenMP over chords
	/// (n_threads <= 0: the OpenMP default); the result is bitwise identical for any thread count.
	TraceResult trace(const CellSource& cells, const int64_t* branch_ptr, int64_t n_branches, const double* xyz,
	                  int n_threads);

	/// Owners of points (unshifted, n x 3) by the rules of trace, with flag (BOUNDARY, OVERLAP, DEGENERATE, or
	/// OUTSIDE for no cell), and the cells whose closure contains each point (CSR, ascending ids).
	struct PointOwners
	{
		std::vector<int64_t> cell, closure_ptr, closure;
		std::vector<uint8_t> flag;
	};
	PointOwners locate_points(const CellSource& cells, const double* xyz, int64_t n);

	enum class FrameMode
	{
		HEX_ECL,
		MOMENTS
	};
	/// Per cell id: HEX_ECL (hexahedra only) gives the frame R (3 x 3 row-major, rows e1, e2, e3; the identity for a
	/// collapsed cell), the sizes D (DX, DY, DZ), the volume V and the TPFA weights W (3 x 3 row-major): row d (I, J,
	/// K) holds m_a s_a per axis a, with m the difference of the +d and -d face-corner means and s the vector area of
	/// the +d face minus that of the -d face (outward on a right-handed cell), so that a TPFA with a diagonal K scales
	/// the half transmissibilities of planar +-d faces by sum_a W_da K_a / sum_a W_da over K = 1;
	/// MOMENTS gives V and the central second moments
	/// M = (1/V) int (x - xc)(x - xc)^T dV as (xx, xy, xz, yy, yz, zz) (zero for a cell of zero signed volume).
	/// Volumes are those of the fan surface, unsigned. Null outputs are skipped. Returns the number of collapsed
	/// cells (identity frames, or zero signed volumes).
	int64_t cell_frames(const CellSource& cells, const int64_t* ids, int64_t n, FrameMode mode, double* R, double* D,
	                    double* V, double* M, double* W);

	/// Exact predicate signs for tests: orient2d of (a, b, c) and orient3d of (a, b, c, d) as in predicates.c.
	int orient2d_sign(const double* a, const double* b, const double* c);
	int orient3d_sign(const double* a, const double* b, const double* c, const double* d);
} // namespace mesh::wells

#endif /* MESH_WELL_TRACE_H_ */
