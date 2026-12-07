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

/// Exact intersection of well trajectories, made of straight chords, with the cells of a mesh.
///
/// Geometry contract: a cell is bounded by the closed surface of its faces. A quadrilateral face is the fan of 4
/// triangles around its centre ((v0 + v2) + (v1 + v3)) / 4, so two cells that share the 4 corners build the same
/// triangles, bit for bit. Ownership is decided exactly, by Shewchuk's orient2d and orient3d on that surface or by
/// comparing box coordinates; floating point only computes the chord parameters of breakpoints and pieces.
namespace mesh::wells
{
	using Point = std::array<double, 3>;

	/// Flags of the trace rows. Python adds one more, INACTIVE = 32.
	enum Flag : uint8_t
	{
		GAP = 1,         // in no cell, between two cells of the branch
		OUTSIDE = 2,     // in no cell, before the first or after the last cell of the branch
		OVERLAP = 4,     // several cells contain the piece; an active cell wins, then the lowest id
		BOUNDARY = 8,    // on cell faces; the owner is the cell that holds the symbolically perturbed midpoint
		DEGENERATE = 16  // on cell faces, but no perturbation finds an owner (cell -1)
	};

	struct Index;

	/// Read-only cells that a well can cross. All coordinates are shifted by `origin`, which is set at construction to
	/// the floor of the smallest coordinate on each axis; trajectories are shifted the same way. The first trace or
	/// locate builds the index of the source. Do not change the source (set_active, set_surfaces, or the arrays it
	/// references) while another thread uses it.
	class CellSource
	{
	public:
		virtual ~CellSource();
		virtual int64_t n_cells() const = 0;
		/// Writes the shifted corners of cell c to x in VTK order; returns their number: 4 (tetrahedron), 5 (pyramid),
		/// 6 (prism) or 8 (hexahedron). VTK corner v of a hexahedron is CPG corner [0, 1, 3, 2, 4, 5, 7, 6][v].
		virtual int corners(int64_t c, std::array<Point, 8>& x) const = 0;
		/// True for axis-aligned boxes, whose containment is decided by comparing coordinates.
		virtual bool is_box() const { return false; }
		/// Structured sources only: the smallest and largest shifted corner z of cell c, in lo and hi.
		virtual void zrange(int64_t c, double& lo, double& hi) const;
		/// Structured sources only: the x and y extent of column col = i + nx j between the shifted depths z0 <= z1.
		virtual void column_xy(int64_t col, double z0, double z1, Point& lo, Point& hi) const;

		/// Structured sources number cells i + nx (j + ny k) and index their columns; nx = 0 for polyhedral sources.
		int64_t nx = 0, ny = 0, nz = 0;
		Point origin{};
		/// Optional, one value per cell: 1 for an active cell (an engine cell). Overlaps go to active cells first.
		std::vector<uint8_t> active;

		/// Sets the fracture polygons: 3 or 4 nodes each (unshifted xyz, CSR rows), their ids and their apertures [m].
		/// Call it before the first trace or locate, which indexes them.
		void set_surfaces(const double* xyz, int64_t n_points, const int64_t* offsets, const int64_t* nodes,
		                  const int64_t* ids, const double* aperture, int64_t n_polygons);
		std::vector<Point> s_points;
		std::vector<int64_t> s_offsets, s_nodes, s_id;
		std::vector<double> s_aperture;

		/// Bounding-volume hierarchies of the cells and the fracture polygons. The first trace or locate builds them,
		/// safely across threads; they are freed with the source.
		const Index& index() const;

	private:
		mutable std::once_flag index_once_;
		mutable std::unique_ptr<Index> index_;
	};

	/// Structured box grid: x_edges (nx + 1 values), y_edges (ny + 1), z_faces (nx, ny, nz + 1, C order); all copied.
	std::unique_ptr<CellSource> make_box_source(int64_t nx, int64_t ny, int64_t nz, const double* x_edges,
	                                            const double* y_edges, const double* z_faces);
	/// Corner-point grid: COORD (6 (nx + 1) (ny + 1) values) and ZCORN (8 nx ny nz), referenced without a copy.
	/// Corners are computed as in Mesh::calc_cell_nodes, for active and inactive cells.
	std::unique_ptr<CellSource> make_corner_point_source(int64_t nx, int64_t ny, int64_t nz, const double* coord,
	                                                     const double* zcorn);
	/// Polyhedral cells: nodes (n_nodes x 3, copied and shifted) and, per cell, 4, 5, 6 or 8 node ids in VTK order
	/// (offsets and cell_nodes, referenced without a copy).
	std::unique_ptr<CellSource> make_cell_source(const double* nodes, int64_t n_nodes, const int64_t* offsets,
	                                             const int64_t* cell_nodes, int64_t n_cells);
	/// The MATRIX region of a gmsh Mesh, referenced without a copy (cell c is element c). Its FRACTURE elements become
	/// surfaces with their element ids and apertures [m]: n_aperture values, one per FRACTURE element or one for all.
	/// A null aperture takes the Mesh's init_apertures.
	std::unique_ptr<CellSource> make_gmsh_source(const Mesh& mesh, const double* aperture, int64_t n_aperture);

	/// Counters of a trace, summed over its chords: items gathered from the cell index (n_gathered), candidate cells
	/// after their box test, exact crossings counted per triangle (n_kernel), locate calls, elementary intervals owned
	/// by a perturbation (n_boundary), those needing more than the first (n_fallback), overlaps, and unresolved
	/// intervals. Last, the cell index's item count (columns or cells) and the whole index's size in bytes.
	struct TraceStats
	{
		int64_t n_gathered = 0, n_candidates = 0, n_kernel = 0, n_locate = 0, n_fallback = 0, n_boundary = 0,
		        n_overlap = 0, n_degenerate = 0, n_items = 0, index_bytes = 0;
	};

	/// One row per piece of a chord in one cell, or in no cell, sorted by branch, chord and chord parameter t.
	/// A piece joins adjacent elementary intervals with the same owner and flag. For each DEGENERATE row, the sorted
	/// pairs (deg_row, deg_cell) name the cells on whose surface it lies. The fracture rows (s_*) are the parts of the
	/// chords inside the fracture prisms, which are the polygons thickened to their aperture.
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

	/// Traces all branches. xyz holds their polylines one after another (unshifted, n_points x 3); branch b has the
	/// points branch_ptr[b] to branch_ptr[b + 1] - 1. A zero-length chord gives no row. Chords run in parallel on
	/// n_threads OpenMP threads (the OpenMP default if n_threads <= 0); the result is bitwise identical for any count.
	TraceResult trace(const CellSource& cells, const int64_t* branch_ptr, int64_t n_branches, const double* xyz,
	                  int n_threads);

	/// Owner of each point (unshifted, n x 3) by the rules of trace, with the flag BOUNDARY, OVERLAP, DEGENERATE, or
	/// OUTSIDE for no cell, and the cells whose closure contains the point (ascending ids, offsets in closure_ptr).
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
	/// Computes per cell id, in mode HEX_ECL (hexahedra only), the frame R (3 x 3 row-major, rows e1, e2, e3; the
	/// identity for a collapsed cell), the sizes D (DX, DY, DZ), the volume V and the TPFA weights W (3 x 3 row-major).
	/// Row d of W (I, J, K) holds m_a s_a per axis a. Here m is the mean of the +d face corners minus that of the -d
	/// face corners, and s is the vector area of the +d face minus that of the -d face (outward on a right-handed
	/// cell). A TPFA with a diagonal K then scales the half transmissibilities of planar +d and -d faces by
	/// sum_a W_da K_a / sum_a W_da, relative to K = 1. Mode MOMENTS gives V and the central second moments
	/// M = (1/V) int (x - xc)(x - xc)^T dV as (xx, xy, xz, yy, yz, zz), zero for a cell of zero signed volume.
	/// V is the unsigned volume inside the fan surface. Null outputs are skipped. Returns the number of collapsed
	/// cells: identity frames, or zero signed volumes.
	int64_t cell_frames(const CellSource& cells, const int64_t* ids, int64_t n, FrameMode mode, double* R, double* D,
	                    double* V, double* M, double* W);

	/// Exact signs of orient2d(a, b, c) and orient3d(a, b, c, d) as defined in predicates.c, for tests.
	int orient2d_sign(const double* a, const double* b, const double* c);
	int orient3d_sign(const double* a, const double* b, const double* c, const double* d);
} // namespace mesh::wells

#endif /* MESH_WELL_TRACE_H_ */
