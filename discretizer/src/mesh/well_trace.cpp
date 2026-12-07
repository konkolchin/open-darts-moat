// Exact well-trajectory tracer: cuts well branches (polylines of chords) into pieces that each lie in one cell.
// - Sources: box grids, corner-point grids (COORD and ZCORN, active and inactive cells), polyhedral cells (tetrahedra,
//   pyramids, prisms, hexahedra) and the gmsh Mesh. Optional fracture polygons are thickened by their aperture.
// - Index: a bounding-volume tree over the cells, or over the columns of a structured source. A chord gathers its
//   candidate cells by slab tests on their boxes, which are widened by 64 ulp so that rounding never drops an owner.
// - Faces: a quadrilateral face is split into a fan of 4 triangles around the mean of its corners. Neighbouring
//   cells build the same triangles, so the cell surfaces are watertight.
// - Breakpoints: a chord crosses a fan triangle if Shewchuk's exact orient3d puts its end points on opposite sides
//   of the triangle's plane, or one end point on it, and the three edge tests agree. A chord in a triangle's plane
//   breaks where it crosses the edge lines (exact orient2d). The chord parameter is computed only after these tests.
// - Owners: each interval between breakpoints goes to the cell that contains its midpoint, by exact ray parity. A
//   midpoint on a face goes to the cell that holds it after a symbolic perturbation, tried first towards +x, +y, +z.
//   Triangles whose plane contains the chord are evaluated on the chord itself, not at its rounded midpoint. A
//   point that no perturbation resolves, e.g. on an acute outer edge or a self-intersecting face, is DEGENERATE.
// - Rows: adjacent intervals with the same cell and flag merge. Flags: OVERLAP (several cells; an active cell wins,
//   then the lowest id), BOUNDARY, DEGENERATE, and GAP or OUTSIDE once the whole branch is known.
// - Fractures: the parts of a chord inside fracture prisms; a part shared by elements of one plane counts once.
// - Parallel: OpenMP threads trace chords into their own buffers, which are copied into the result in chord order,
//   so the result does not depend on the thread count. locate_points finds the owners of points by the same rules.
// - Build: -ffp-contract=off (/fp:strict). Corners, fan centres and chord parameters must not depend on fused
//   multiply-add contraction, so that every supported build takes the same decisions.
#include "well_trace.h"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <exception>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "mesh.h"
#include "predicates.h"

namespace mesh::wells
{
using P = Point;
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr uint8_t PENDING = 128;  // in no cell; becomes GAP or OUTSIDE once the whole branch is traced
// Largest shifted coordinate [m]. The exact predicates multiply three coordinate differences, and the product
// must not overflow. The bound lies far beyond any reservoir and far below the overflow limit.
constexpr double MAX_COORD = 1e15;

namespace
{
// Exact predicates (Shewchuk) and plain vector arithmetic on shifted coordinates -----------------------------------

void init_exact()
{
	static const bool done = (exactinit(), true);
	(void)done;
}
inline int sgn(double v) { return (v > 0) - (v < 0); }
inline int cmp(double x, double y) { return (x > y) - (x < y); }
inline double o3(const P& a, const P& b, const P& c, const P& d)
{
	return orient3d(const_cast<double*>(a.data()), const_cast<double*>(b.data()), const_cast<double*>(c.data()),
	                const_cast<double*>(d.data()));
}
// orient2d of a, b and c projected on the plane of the axes j and k; its sign is exact.
inline double o2(const P& a, const P& b, const P& c, int j, int k)
{
	double pa[2] = {a[j], a[k]}, pb[2] = {b[j], b[k]}, pc[2] = {c[j], c[k]};
	return orient2d(pa, pb, pc);
}
inline P sub(const P& a, const P& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
inline P add(const P& a, const P& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
inline P scale(const P& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
inline P cross(const P& a, const P& b)
{
	return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
inline double dot(const P& a, const P& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
inline double norm(const P& a) { return std::sqrt(dot(a, a)); }
// Division keeps axis-aligned vectors exact: (x, 0, 0) gives exactly (1, 0, 0).
inline P unit(const P& a)
{
	const double n = norm(a);
	return {a[0] / n, a[1] / n, a[2] / n};
}
inline P point(const P& p, const P& d, double t) { return {p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]}; }
inline double maxabs(const P& a) { return std::max({std::fabs(a[0]), std::fabs(a[1]), std::fabs(a[2])}); }
// True if every coordinate is finite and at most MAX_COORD in absolute value.
inline bool sane(const P& a)
{
	return std::fabs(a[0]) <= MAX_COORD && std::fabs(a[1]) <= MAX_COORD && std::fabs(a[2]) <= MAX_COORD;
}
inline double ulp(double x) { return std::nextafter(x, INF) - x; }
// Mean of four values, bit-identical for every rotation and reversal of the cycle (a, b, c, d).
inline double mean4(double a, double b, double c, double d) { return ((a + c) + (b + d)) * 0.25; }

// Finds the range [ta, tb] of t in [0, 1] where p + t d lies in the closed box [lo, hi] widened by m; false if none.
bool slab(const P& p, const P& d, const P& lo, const P& hi, double m, double& ta, double& tb)
{
	ta = 0.0;
	tb = 1.0;
	for (int a = 0; a < 3; ++a) {
		const double l = lo[a] - m, h = hi[a] + m;
		if (d[a] == 0.0) {
			if (p[a] < l || p[a] > h) return false;
			continue;
		}
		const double u = (l - p[a]) / d[a], v = (h - p[a]) / d[a];
		ta = std::max(ta, std::min(u, v));
		tb = std::min(tb, std::max(u, v));
		if (ta > tb) return false;
	}
	return true;
}

// Cell faces: VTK corner ids ordered for an outward normal; -1 ends a triangle. Quadrilaterals are split into fans --

using Face = std::array<int8_t, 4>;
constexpr Face TET[] = {{0, 2, 1, -1}, {0, 1, 3, -1}, {1, 2, 3, -1}, {0, 3, 2, -1}};
constexpr Face PYRAMID[] = {{0, 3, 2, 1}, {0, 1, 4, -1}, {1, 2, 4, -1}, {2, 3, 4, -1}, {3, 0, 4, -1}};
constexpr Face PRISM[] = {{0, 2, 1, -1}, {3, 4, 5, -1}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};
constexpr Face HEX[] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};

// Calls f(a, b, c) for every fan triangle of a polygon of 3 or 4 vertices, oriented as the polygon.
template <class F> void fan(const P& v0, const P& v1, const P& v2, const P* v3, F&& f)
{
	if (!v3) return f(v0, v1, v2);
	const P& w = *v3;
	const P m{mean4(v0[0], v1[0], v2[0], w[0]), mean4(v0[1], v1[1], v2[1], w[1]), mean4(v0[2], v1[2], v2[2], w[2])};
	f(v0, v1, m);
	f(v1, v2, m);
	f(v2, w, m);
	f(w, v0, m);
}
// Calls f(a, b, c) for every fan triangle of a cell, oriented as its face.
template <class F> void for_each_triangle(const std::array<P, 8>& x, int n, F&& f)
{
	const Face* faces = n == 8 ? HEX : n == 6 ? PRISM : n == 5 ? PYRAMID : TET;
	for (int i = 0, n_faces = n == 8 ? 6 : n == 4 ? 4 : 5; i < n_faces; ++i) {
		const Face& fc = faces[i];
		fan(x[fc[0]], x[fc[1]], x[fc[2]], fc[3] < 0 ? nullptr : &x[fc[3]], f);
	}
}

// Fan triangle with its vertices sorted lexicographically, so that neighbouring cells evaluate identical predicates.
// n holds the signs of the x, y and z components of its normal (orient2d on (y, z), (z, x), (x, y)). copl is set
// when the plane of the triangle contains the current chord.
struct Tri
{
	P v[3];
	int8_t n[3];
	uint8_t copl;
};

// Appends the fan triangles of a cell. Triangles of zero area, whose three projections all degenerate (e.g. at a
// pinched pillar), bound no volume and are dropped; the remaining triangles still cover the whole cell boundary.
void add_triangles(const std::array<P, 8>& x, int n, std::vector<Tri>& out)
{
	for_each_triangle(x, n, [&](const P& a, const P& b, const P& c) {
		Tri t{{a, b, c}, {0, 0, 0}, 0};
		std::sort(t.v, t.v + 3);
		for (int i = 0; i < 3; ++i)
			t.n[i] = (int8_t)sgn(o2(t.v[0], t.v[1], t.v[2], (i + 1) % 3, (i + 2) % 3));
		if (t.n[0] || t.n[1] || t.n[2]) out.push_back(t);
	});
}

// Candidate cell: the chord's parameter range in its widened box, the box, and the index range of its triangles.
struct Cand
{
	int64_t cell;
	double ta, tb;
	P lo, hi;
	uint32_t t0, t1;
};

// Point M = P + t (Q - P), rounded, of the chord P -> Q whose owner is tested; P = Q = M for a single point.
struct ChordPoint
{
	P p, q, m;
};

enum class Loc : int8_t { OUTSIDE, INSIDE, ON_SURFACE };

// Sign of a predicate f, affine in its moving point, on the chord itself: the sign at P and Q if they agree, the
// nonzero one if the other is zero, and the sign at the rounded M only if the two are strictly opposite.
template <class F> int on_chord(const ChordPoint& m, F&& f)
{
	const int x = sgn(f(m.p)), y = sgn(f(m.q));
	return x == y || y == 0 ? x : x == 0 ? y : sgn(f(m.m));
}
// Sign of orient2d(M, u, v) on the axes (j, k): along the chord if `chord` is set, else at the rounded M.
inline int e2(const ChordPoint& m, bool chord, const P& u, const P& v, int j, int k)
{
	return chord ? on_chord(m, [&](const P& y) { return o2(y, u, v, j, k); }) : sgn(o2(m.m, u, v, j, k));
}

// Simulation of Simplicity: is M_eps = M + s_i eps e_i + s_j eps^2 e_j + s_k eps^3 e_k, with (i, j, k) cyclic and
// eps -> 0+, inside the cell? The parity of the crossings of the +e_i ray from M_eps with the fan triangles decides.
// M_eps never lies in a triangle plane and its ray never meets a triangle edge, so the parity is that of a generic
// point and does not depend on the face orientation. The eps term resolves a zero orient3d; the eps^2 term, then
// the eps^3 term, resolve a zero orient2d. With `chord`, every predicate is evaluated on the chord, so an interval
// in a face plane gets the decision of the chord, not that of the rounded M, which can lie on either side of that
// plane. Triangles whose plane contains the chord are always evaluated on it. Boxes compare coordinates: M is inside
// when lo < hi and, on every axis, lo < M < hi, M = lo with s > 0, or M = hi with s < 0. For s = (+, +, +) this is
// the half-open box [lo, hi), the same as the fan triangles of the box give.
bool contains(const Cand& c, const Tri* tris, bool box, const ChordPoint& m, const int8_t* s, int i, bool chord)
{
	const P& x = m.m;
	if (box) {
		for (int a = 0; a < 3; ++a)
			if (!(c.lo[a] < c.hi[a]) || !((c.lo[a] < x[a] && x[a] < c.hi[a]) || (x[a] == c.lo[a] && s[a] > 0) ||
			                              (x[a] == c.hi[a] && s[a] < 0)))
				return false;
		return true;
	}
	const int j = (i + 1) % 3, k = (i + 2) % 3;
	bool parity = false;
	for (const Tri* t = tris + c.t0; t != tris + c.t1; ++t) {
		const int n = t->n[i];
		if (!n) continue;  // parallel to the ray
		const P &a = t->v[0], &b = t->v[1], &cc = t->v[2];
		const bool rule = chord || t->copl;
		if (!rule && (std::max({a[i], b[i], cc[i]}) < x[i] || x[j] < std::min({a[j], b[j], cc[j]}) ||
		              x[j] > std::max({a[j], b[j], cc[j]}) || x[k] < std::min({a[k], b[k], cc[k]}) ||
		              x[k] > std::max({a[k], b[k], cc[k]})))
			continue;  // the triangle lies wholly behind M or beside the ray
		bool hit = true;
		for (const auto& [u, v] : {std::pair{&a, &b}, {&b, &cc}, {&cc, &a}}) {
			int e = e2(m, rule, *u, *v, j, k);
			if (!e) e = s[j] * cmp((*u)[k], (*v)[k]);
			if (!e) e = s[k] * cmp((*v)[j], (*u)[j]);
			if (e != n) {
				hit = false;
				break;
			}
		}
		if (!hit) continue;
		int o = rule ? on_chord(m, [&](const P& y) { return o3(a, b, cc, y); }) : sgn(o3(a, b, cc, x));
		if (!o) o = -s[i] * n;
		if (o == n) parity = !parity;  // the ray crosses the triangle ahead of M_eps
	}
	return parity;
}

// Exact location of the unperturbed M: ON_SURFACE if it lies in a closed fan triangle (zero orient3d, then inclusive
// orient2d tests on the first coordinate plane where the triangle has nonzero area), else INSIDE or OUTSIDE.
Loc locate(const Cand& c, const Tri* tris, bool box, const ChordPoint& m)
{
	const P& x = m.m;
	if (box) {
		bool on = false;
		for (int a = 0; a < 3; ++a) {
			if (x[a] < c.lo[a] || x[a] > c.hi[a]) return Loc::OUTSIDE;
			on = on || x[a] == c.lo[a] || x[a] == c.hi[a];
		}
		return on ? Loc::ON_SURFACE : Loc::INSIDE;
	}
	for (const Tri* t = tris + c.t0; t != tris + c.t1; ++t) {
		const P &a = t->v[0], &b = t->v[1], &cc = t->v[2];
		if (!t->copl) {
			bool off = x[0] < a[0] || x[0] > cc[0];  // the vertices are sorted by x
			for (int d = 1; d < 3 && !off; ++d)
				off = x[d] < std::min({a[d], b[d], cc[d]}) || x[d] > std::max({a[d], b[d], cc[d]});
			if (off || o3(a, b, cc, x) != 0) continue;
		}
		const int d = t->n[0] ? 0 : t->n[1] ? 1 : 2, j = (d + 1) % 3, k = (d + 2) % 3;
		const int e0 = e2(m, t->copl, a, b, j, k), e1 = e2(m, t->copl, b, cc, j, k), e3 = e2(m, t->copl, cc, a, j, k);
		if ((e0 >= 0 && e1 >= 0 && e3 >= 0) || (e0 <= 0 && e1 <= 0 && e3 <= 0)) return Loc::ON_SURFACE;
	}
	static const int8_t up[3] = {1, 1, 1};
	return contains(c, tris, false, m, up, 0, false) ? Loc::INSIDE : Loc::OUTSIDE;
}

// Range [t0, t1] of the line p + t d, and how far pushing out the prism's edge planes moved each end outward (s0, s1).
struct Span
{
	double t0 = -INF, t1 = INF, s0 = 0.0, s1 = 0.0;
};

// Clips the line p + t d to a fracture prism, the triangle (a, b, c) thickened by `half` on both sides along its
// unit normal, by Cyrus-Beck clipping against its 5 half-spaces into r; returns false if nothing remains. The 3 edge
// planes are pushed out by `push`, so that a chord on an edge shared by two triangles is kept by at least one of them.
bool clip_prism(const P& p, const P& d, const P& a, const P& b, const P& c, double half, double push, Span& r)
{
	P nrm = cross(sub(b, a), sub(c, a));
	if (!(norm(nrm) > 0.0)) return false;
	nrm = unit(nrm);
	r = Span{};
	const auto clip = [&](const P& g, double h, double e) {  // keeps g . x <= h + e, where e is the push-out
		const double num = h + e - dot(g, p), den = dot(g, d);
		if (den == 0.0) return num >= 0.0;
		const double t = num / den;
		if (den > 0.0 && t < r.t1) r = {r.t0, t, r.s0, e / den};
		if (den < 0.0 && t > r.t0) r = {t, r.t1, -e / den, r.s1};
		return r.t0 <= r.t1;
	};
	if (!clip(nrm, dot(nrm, a) + half, 0.0) || !clip(scale(nrm, -1.0), half - dot(nrm, a), 0.0)) return false;
	const P* v[3] = {&a, &b, &c};
	for (int e = 0; e < 3; ++e) {
		const P &u = *v[e], &w = *v[(e + 1) % 3], &opp = *v[(e + 2) % 3];
		P g = cross(sub(w, u), nrm);
		g = scale(g, (dot(g, sub(opp, u)) > 0.0 ? -1.0 : 1.0) / norm(g));  // outward
		if (!clip(g, dot(g, u), push)) return false;
	}
	return true;
}

void add(TraceStats& a, const TraceStats& b)
{
	a.n_gathered += b.n_gathered;
	a.n_candidates += b.n_candidates;
	a.n_kernel += b.n_kernel;
	a.n_locate += b.n_locate;
	a.n_fallback += b.n_fallback;
	a.n_boundary += b.n_boundary;
	a.n_overlap += b.n_overlap;
	a.n_degenerate += b.n_degenerate;
}

struct Row
{
	int64_t cell;
	double t0, t1;
	uint8_t flag;
};
struct FracRow
{
	int64_t id;
	double t0, t1;
};
struct FracSpan  // a fracture element's span on a chord's line, with the element's unit normal and first vertex
{
	int64_t id;
	Span w;
	P n, v;
};

// Buffer: the output of one thread, with the rows and fracture rows of its chords, the (row, cell) pairs of their
// DEGENERATE rows, counters and the error of its lowest-numbered failing chord. Scratch: the work arrays of a thread.
struct Buffer
{
	std::vector<Row> rows;
	std::vector<FracRow> fr;
	std::vector<std::pair<int64_t, int64_t>> deg;
	TraceStats st;
	int64_t err_chord = std::numeric_limits<int64_t>::max();
	std::exception_ptr err;
};
struct Scratch
{
	std::array<P, 8> x;
	std::vector<int32_t> items;
	std::vector<Cand> cands;
	std::vector<Tri> tris;
	std::vector<double> ts, bp;
	std::vector<uint32_t> order, act, surf;
	std::vector<Span> iv;
	std::vector<FracSpan> fp, kept;
};
} // namespace

// Bounding-volume hierarchy over item boxes (columns, cells or fracture polygons). A node with m > 8 items splits
// them along the axis where their box centres spread the widest: the 8 * 2^a items with the smallest centres, for
// the largest 8 * 2^a < m, go left (ties by item id, so that the tree does not depend on the sort), the rest right.
// Every leaf but one holds 8 items, each item is stored once (18 B per item), and the tree adapts to graded meshes. ---
struct Tree
{
	struct Node
	{
		P lo, hi;
		int32_t first, count;  // leaf: items order[first, first + count); if count is 0, children first and first + 1
	};
	std::vector<Node> nodes;
	std::vector<int32_t> order;

	template <class Box> void build(int64_t n, const char* what, const Box& box)
	{
		if (n > (int64_t)std::numeric_limits<int32_t>::max())
			throw std::length_error("well trace: more than 2^31 - 1 cells or columns");
		std::vector<std::array<P, 2>> b(n);
		for (int64_t i = 0; i < n; ++i) {
			box(i, b[i][0], b[i][1]);
			if (!sane(b[i][0]) || !sane(b[i][1]))
				throw std::invalid_argument(std::string("well trace: ") + what + " " + std::to_string(i) +
				                            " has non-finite coordinates or coordinates beyond 1e15");
		}
		order.resize(n);
		std::iota(order.begin(), order.end(), 0);
		nodes.assign(n ? 1 : 0, Node{});
		std::vector<std::array<int32_t, 3>> todo;  // node, first item, item count
		if (n) todo.push_back({0, 0, (int32_t)n});
		while (!todo.empty()) {
			const auto [k, a, m] = todo.back();
			todo.pop_back();
			P lo{INF, INF, INF}, hi{-INF, -INF, -INF}, clo = lo, chi = hi;  // box bounds; bounds of twice the centres
			for (int32_t r = a; r < a + m; ++r)
				for (int x = 0; x < 3; ++x) {
					const P &l = b[order[r]][0], &h = b[order[r]][1];
					lo[x] = std::min(lo[x], l[x]);
					hi[x] = std::max(hi[x], h[x]);
					clo[x] = std::min(clo[x], l[x] + h[x]);
					chi[x] = std::max(chi[x], l[x] + h[x]);
				}
			nodes[k] = {lo, hi, a, m};
			if (m <= 8) continue;
			const P ext = sub(chi, clo);
			const int ax = ext[0] >= ext[1] ? (ext[0] >= ext[2] ? 0 : 2) : (ext[1] >= ext[2] ? 1 : 2);
			const int32_t left = 8 * (int32_t)std::bit_floor((uint32_t)(m - 1) / 8);  // at least m / 2
			std::nth_element(order.begin() + a, order.begin() + a + left, order.begin() + a + m, [&](int32_t u, int32_t v) {
				const double cu = b[u][0][ax] + b[u][1][ax], cv = b[v][0][ax] + b[v][1][ax];
				return cu != cv ? cu < cv : u < v;
			});
			nodes[k].first = (int32_t)nodes.size();
			nodes[k].count = 0;
			todo.push_back({nodes[k].first, a, left});
			todo.push_back({nodes[k].first + 1, a + left, m - left});
			nodes.resize(nodes.size() + 2);
		}
	}
	// Calls f(item) for the items of every leaf whose box, widened by `margin`, meets the chord p + t d, t in [0, 1]
	// (a point if d = 0). Each item comes at most once.
	template <class F> void query(const P& p, const P& d, double margin, F&& f) const
	{
		int32_t stack[64];  // holds at most the tree depth + 1 entries, below 32 for 2^31 items
		int top = 0;
		if (!nodes.empty()) stack[top++] = 0;
		while (top) {
			const Node& nd = nodes[stack[--top]];
			double ta, tb;
			if (!slab(p, d, nd.lo, nd.hi, margin, ta, tb)) continue;
			if (nd.count)
				for (int32_t r = nd.first; r < nd.first + nd.count; ++r) f(order[r]);
			else {
				stack[top++] = nd.first;
				stack[top++] = nd.first + 1;
			}
		}
	}
	int64_t bytes() const { return (int64_t)(nodes.size() * sizeof(Node) + order.size() * sizeof(int32_t)); }
};

struct Index
{
	Tree cells, surfaces;           // cells, or columns of a structured source; fracture polygons
	std::vector<P> col_lo, col_hi;  // column boxes
	std::vector<uint8_t> col_mono;  // 1 if lo_k and hi_k never decrease with k (bisection), else 0 (layer scan)
	double extent = 0.0;            // largest absolute shifted coordinate of the cells and surfaces
};

namespace
{
std::unique_ptr<Index> build_index(const CellSource& src)
{
	auto idx = std::make_unique<Index>();
	if (src.nx > 0) {
		// Per column: depth range, and whether lo_k and hi_k (min and max corner z of layer k) never decrease.
		// The layer loop is the outer loop, so that the corners are read in sequence.
		const int64_t ncol = src.nx * src.ny;
		std::vector<double> zlo(ncol, INF), zhi(ncol, -INF), plo(ncol, -INF), phi(ncol, -INF);
		idx->col_mono.assign(ncol, 1);
		for (int64_t k = 0; k < src.nz; ++k)
			for (int64_t col = 0; col < ncol; ++col) {
				double l, h;
				src.zrange(col + ncol * k, l, h);
				if (l < plo[col] || h < phi[col]) idx->col_mono[col] = 0;
				plo[col] = l;
				phi[col] = h;
				zlo[col] = std::min(zlo[col], l);
				zhi[col] = std::max(zhi[col], h);
			}
		idx->col_lo.resize(ncol);
		idx->col_hi.resize(ncol);
		for (int64_t col = 0; col < ncol; ++col) {
			// Evaluate the pillars slightly beyond the column's depth range to cover the rounding of the shift.
			const double dz = 64.0 * ulp(std::max({std::fabs(zlo[col]), std::fabs(zhi[col]), 1.0}));
			src.column_xy(col, zlo[col] - dz, zhi[col] + dz, idx->col_lo[col], idx->col_hi[col]);
			idx->col_lo[col][2] = zlo[col];
			idx->col_hi[col][2] = zhi[col];
		}
		idx->cells.build(ncol, "column i + nx j =", [&](int64_t col, P& a, P& b) {
			a = idx->col_lo[col];
			b = idx->col_hi[col];
		});
	}
	else {
		std::array<P, 8> x;
		idx->cells.build(src.n_cells(), "cell", [&](int64_t c, P& a, P& b) {
			const int nc = src.corners(c, x);
			a = b = x[0];
			for (int i = 1; i < nc; ++i)
				for (int d = 0; d < 3; ++d) {
					a[d] = std::min(a[d], x[i][d]);
					b[d] = std::max(b[d], x[i][d]);
				}
		});
	}
	idx->surfaces.build((int64_t)src.s_id.size(), "fracture polygon", [&](int64_t j, P& a, P& b) {
		const double half = 0.5 * src.s_aperture[j];
		a = {INF, INF, INF};
		b = {-INF, -INF, -INF};
		for (int64_t r = src.s_offsets[j]; r < src.s_offsets[j + 1]; ++r)
			for (int d = 0; d < 3; ++d) {
				a[d] = std::min(a[d], src.s_points[src.s_nodes[r]][d] - half);
				b[d] = std::max(b[d], src.s_points[src.s_nodes[r]][d] + half);
			}
	});
	for (const Tree* t : {&idx->cells, &idx->surfaces})
		if (!t->nodes.empty()) idx->extent = std::max({idx->extent, maxabs(t->nodes[0].lo), maxabs(t->nodes[0].hi)});
	return idx;
}

// Adds cell c and its triangles to the candidates if its box, widened by `margin`, meets the chord.
void add_candidate(const CellSource& src, int64_t c, const P& p, const P& d, double margin, Scratch& s)
{
	const int nc = src.corners(c, s.x);
	P lo = s.x[0], hi = s.x[0];
	for (int i = 1; i < nc; ++i)
		for (int a = 0; a < 3; ++a) {
			lo[a] = std::min(lo[a], s.x[i][a]);
			hi[a] = std::max(hi[a], s.x[i][a]);
		}
	double ta, tb;
	if (!slab(p, d, lo, hi, margin, ta, tb)) return;
	const uint32_t t0 = (uint32_t)s.tris.size();
	add_triangles(s.x, nc, s.tris);
	s.cands.push_back({c, ta, tb, lo, hi, t0, (uint32_t)s.tris.size()});
}

// Collects the candidate cells of the chord p + t d (a point if d = 0), each with its own parameter range. In a
// structured source, bisections on lo_k and hi_k select the layers of a column that meet the chord's depth range there.
void gather(const CellSource& src, const Index& idx, const P& p, const P& d, double margin, Scratch& s)
{
	s.cands.clear();
	s.tris.clear();
	s.items.clear();
	idx.cells.query(p, d, margin, [&](int32_t it) { s.items.push_back(it); });
	std::sort(s.items.begin(), s.items.end());  // ascending ids, so that corner reads are nearly sequential
	if (src.nx == 0) {
		for (int32_t c : s.items) add_candidate(src, c, p, d, margin, s);
		return;
	}
	const int64_t layer = src.nx * src.ny;
	const auto ks = std::views::iota(int64_t{0}, src.nz);
	for (int32_t col : s.items) {
		double ta, tb, l, h;
		if (!slab(p, d, idx.col_lo[col], idx.col_hi[col], margin, ta, tb)) continue;
		const double za = std::min(p[2] + ta * d[2], p[2] + tb * d[2]) - margin;
		const double zb = std::max(p[2] + ta * d[2], p[2] + tb * d[2]) + margin;
		const auto first = [&](auto&& pred) {  // first layer where pred(lo_k, hi_k) holds; pred is false, then true
			return (int64_t)(std::ranges::partition_point(ks, [&](int64_t k) {
				                 src.zrange(col + layer * k, l, h);
				                 return !pred(l, h);
			                 }) - ks.begin());
		};
		const bool mono = idx.col_mono[col];
		const int64_t k1 = mono ? first([&](double lk, double) { return lk > zb; }) : src.nz;
		for (int64_t k = mono ? first([&](double, double hk) { return hk >= za; }) : 0; k < k1; ++k) {
			src.zrange(col + layer * k, l, h);
			if (h >= za && l <= zb) add_candidate(src, col + layer * k, p, d, margin, s);
		}
	}
}

// Decides the owner of one elementary interval among the candidates `act`, whose ranges hold its midpoint M. A cell
// that contains M wins, an active cell first, then the lowest id, with OVERLAP if several do. Otherwise the cells
// with M on their surface (s.surf) are tried with the 24 perturbations, evaluated on the chord, in a fixed order:
// axis orders x, y, z cyclic; signs + before -, the eps^3 axis fastest. The flag is then BOUNDARY, or DEGENERATE if
// no perturbation finds an owner; PENDING if no cell holds M. `closure` collects the cells whose closure holds M.
std::pair<int64_t, uint8_t> decide(const CellSource& src, Scratch& s, const ChordPoint& m, TraceStats& st,
                                   std::vector<int64_t>* closure)
{
	const bool box = src.is_box();
	int64_t best = -1;
	int n_own = 0;
	const auto own = [&](int64_t cell) {
		const auto active = [&](int64_t c) { return src.active.empty() || src.active[c]; };
		if (n_own++ == 0 || (active(cell) != active(best) ? active(cell) : cell < best)) best = cell;
	};
	s.surf.clear();
	for (uint32_t ci : s.act) {
		++st.n_locate;
		const Loc l = locate(s.cands[ci], s.tris.data(), box, m);
		if (l == Loc::INSIDE) own(s.cands[ci].cell);
		if (l == Loc::ON_SURFACE) s.surf.push_back(ci);
		if (closure && l != Loc::OUTSIDE) closure->push_back(s.cands[ci].cell);
	}
	uint8_t flag = 0;
	for (int pert = 0; pert < 24 && !n_own && !s.surf.empty(); ++pert) {
		const int i = pert / 8;
		int8_t sg[3];
		sg[i] = pert & 4 ? -1 : 1;
		sg[(i + 1) % 3] = pert & 2 ? -1 : 1;
		sg[(i + 2) % 3] = pert & 1 ? -1 : 1;
		for (uint32_t ci : s.surf)
			if (contains(s.cands[ci], s.tris.data(), box, m, sg, i, true)) own(s.cands[ci].cell);
		if (n_own) {
			flag = BOUNDARY;
			++st.n_boundary;
			st.n_fallback += pert > 0;
		}
	}
	if (n_own > 1) {
		flag |= OVERLAP;
		++st.n_overlap;
	}
	if (!n_own) st.n_degenerate += !s.surf.empty();
	return {best, n_own ? flag : s.surf.empty() ? PENDING : (uint8_t)DEGENERATE};
}

// Largest sine of the angles between two fracture elements of one plane: between their normals, and between the
// plane of one and the line through the first vertices of both (the rounding margin is added to the allowed offset).
constexpr double COPLANAR = 1e-6;

// Finds the pieces of the chord inside fracture prisms. The span of an element on the chord's line is the union of
// the spans of its fan prisms. Coplanar elements with the same span, within tol plus the push-out of their ends,
// count once, for the lowest id: this happens for a chord in the plane of a shared, extruded edge or through a shared
// vertex. Elements of different planes keep their spans: fractures that meet along the path, or parallel ones whose
// prisms overlap. The pieces are the parts of the spans inside the chord longer than tol. Comparing spans on the
// whole line, not their parts in the chord, gives a straight path the same pieces for any stations.
void fracture_pieces(const CellSource& src, const Index& idx, const P& p, const P& d, double margin, double tol,
                     Scratch& s, Buffer& out)
{
	s.items.clear();
	idx.surfaces.query(p, d, margin, [&](int32_t j) { s.items.push_back(j); });
	std::sort(s.items.begin(), s.items.end());
	s.fp.clear();
	for (int32_t j : s.items) {
		const int64_t r = src.s_offsets[j];
		const auto v = [&](int64_t i) -> const P& { return src.s_points[src.s_nodes[r + i]]; };
		const bool quad = src.s_offsets[j + 1] - r == 4;
		s.iv.clear();
		fan(v(0), v(1), v(2), quad ? &v(3) : nullptr, [&](const P& a, const P& b, const P& c) {
			Span w;
			if (clip_prism(p, d, a, b, c, 0.5 * src.s_aperture[j], margin, w)) s.iv.push_back(w);
		});
		std::sort(s.iv.begin(), s.iv.end(), [](const Span& a, const Span& b) {
			return std::tie(a.t0, a.t1, a.s0, a.s1) < std::tie(b.t0, b.t1, b.s0, b.s1);
		});
		const P n = unit(quad ? cross(sub(v(2), v(0)), sub(v(3), v(1))) : cross(sub(v(1), v(0)), sub(v(2), v(0))));
		for (size_t a = 0; a < s.iv.size();) {
			Span u = s.iv[a];
			for (++a; a < s.iv.size() && s.iv[a].t0 <= u.t1 + tol; ++a)
				if (s.iv[a].t1 > u.t1) u = {u.t0, s.iv[a].t1, u.s0, s.iv[a].s1};
			s.fp.push_back({src.s_id[j], u, n, v(0)});
		}
	}
	std::sort(s.fp.begin(), s.fp.end(), [](const FracSpan& a, const FracSpan& b) {
		return a.id != b.id ? a.id < b.id : a.w.t0 < b.w.t0;
	});
	s.kept.clear();
	for (const FracSpan& f : s.fp)
		if (std::none_of(s.kept.begin(), s.kept.end(), [&](const FracSpan& k) {
			    return k.id != f.id && norm(cross(k.n, f.n)) <= COPLANAR &&
			           std::fabs(dot(k.n, sub(f.v, k.v))) <= COPLANAR * norm(sub(f.v, k.v)) + margin &&
			           std::fabs(k.w.t0 - f.w.t0) <= tol + k.w.s0 + f.w.s0 &&
			           std::fabs(k.w.t1 - f.w.t1) <= tol + k.w.s1 + f.w.s1;
		    }))
			s.kept.push_back(f);
	const size_t n0 = out.fr.size();
	for (const FracSpan& f : s.kept)
		if (std::min(1.0, f.w.t1) - std::max(0.0, f.w.t0) > tol)
			out.fr.push_back({f.id, std::max(0.0, f.w.t0), std::min(1.0, f.w.t1)});
	std::sort(out.fr.begin() + n0, out.fr.end(), [](const FracRow& a, const FracRow& b) {
		return a.t0 != b.t0 ? a.t0 < b.t0 : a.id < b.id;
	});
}

double margin_for(const Index& idx, double coord) { return 64.0 * ulp(std::max({idx.extent, coord, 1.0})); }

// Traces one shifted chord p -> q: breakpoints from exact, inclusive segment-triangle tests on p and q themselves,
// then the owner of each elementary interval from its midpoint.
void trace_chord(const CellSource& src, const Index& idx, const P& p, const P& q, Scratch& s, Buffer& out)
{
	const P d = sub(q, p);
	if (d[0] == 0.0 && d[1] == 0.0 && d[2] == 0.0) return;
	const double pq = std::max(maxabs(p), maxabs(q)), margin = margin_for(idx, pq);
	const double tol = std::max(1e-14, 64.0 * DBL_EPSILON * pq / norm(d));
	gather(src, idx, p, d, margin, s);
	out.st.n_gathered += (int64_t)s.items.size();
	out.st.n_candidates += (int64_t)s.cands.size();

	// Breakpoints; duplicates do no harm.
	s.ts.clear();
	const auto breakpoint = [&](double t) {  // called only after an exact test has found the crossing
		s.ts.push_back(std::clamp(t, 0.0, 1.0));
		++out.st.n_kernel;
	};
	for (Tri& t : s.tris) {
		const P &a = t.v[0], &b = t.v[1], &c = t.v[2];
		bool off = false;  // the triangle's box misses the chord's box, widened by margin
		for (int k = 0; k < 3 && !off; ++k)
			off = std::max({a[k], b[k], c[k]}) < std::min(p[k], q[k]) - margin ||
			      std::min({a[k], b[k], c[k]}) > std::max(p[k], q[k]) + margin;
		if (off) continue;
		const double dp = o3(a, b, c, p), dq = o3(a, b, c, q);
		if ((dp > 0.0 && dq > 0.0) || (dp < 0.0 && dq < 0.0)) continue;
		if ((t.copl = dp == 0.0 && dq == 0.0)) {
			// The chord lies in the triangle's plane. It may leave the triangle across an edge shared only by
			// triangles in the same plane or dropped ones, so the chord's crossings of the edge lines are breakpoints.
			const int e = t.n[0] ? 0 : t.n[1] ? 1 : 2, j = (e + 1) % 3, k = (e + 2) % 3;
			for (const auto& [u, v] : {std::pair{&a, &b}, {&b, &c}, {&c, &a}}) {
				const double op = o2(p, *u, *v, j, k), oq = o2(q, *u, *v, j, k);
				if ((op > 0.0 && oq < 0.0) || (op < 0.0 && oq > 0.0)) breakpoint(op / (op - oq));
			}
			continue;
		}
		const int s1 = sgn(o3(p, q, a, b)), s2 = sgn(o3(p, q, b, c)), s3 = sgn(o3(p, q, c, a));
		if ((s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0)) breakpoint(dp / (dp - dq));
	}
	std::sort(s.ts.begin(), s.ts.end());
	s.bp.assign(1, 0.0);
	for (double t : s.ts)
		if (t - s.bp.back() >= tol && 1.0 - t >= tol) s.bp.push_back(t);
	s.bp.push_back(1.0);

	// Elementary intervals: sweep the candidates by parameter range; `act` keeps those whose range holds the midpoint.
	s.order.resize(s.cands.size());
	std::iota(s.order.begin(), s.order.end(), 0u);
	std::stable_sort(s.order.begin(), s.order.end(),
	                 [&](uint32_t a, uint32_t b) { return s.cands[a].ta < s.cands[b].ta; });
	s.act.clear();
	const size_t r0 = out.rows.size(), d0 = out.deg.size();
	for (size_t iv = 0, next = 0; iv + 1 < s.bp.size(); ++iv) {
		const double ta = s.bp[iv], tb = s.bp[iv + 1], tm = 0.5 * (ta + tb);
		while (next < s.order.size() && s.cands[s.order[next]].ta <= tm) s.act.push_back(s.order[next++]);
		s.act.erase(std::remove_if(s.act.begin(), s.act.end(), [&](uint32_t c) { return s.cands[c].tb < tm; }),
		            s.act.end());
		const auto [cell, flag] = decide(src, s, ChordPoint{p, q, point(p, d, tm)}, out.st, nullptr);
		if (out.rows.size() > r0 && out.rows.back().cell == cell && out.rows.back().flag == flag)
			out.rows.back().t1 = tb;
		else
			out.rows.push_back({cell, ta, tb, flag});
		if (flag == DEGENERATE)  // with no owner, the cells whose closure holds M are those with M on their surface
			for (uint32_t ci : s.surf) out.deg.emplace_back((int64_t)out.rows.size() - 1, s.cands[ci].cell);
	}
	std::sort(out.deg.begin() + (int64_t)d0, out.deg.end());
	out.deg.erase(std::unique(out.deg.begin() + (int64_t)d0, out.deg.end()), out.deg.end());
	if (idx.surfaces.order.size()) fracture_pieces(src, idx, p, d, margin, tol, s, out);
}

P shifted(const double* xyz, const P& origin)
{
	const P p{xyz[0] - origin[0], xyz[1] - origin[1], xyz[2] - origin[2]};
	if (!sane(p)) throw std::invalid_argument("well trace: non-finite point coordinates, or beyond 1e15 of the grid");
	return p;
}

// Integer origin: the floor of the minimum of every axis over n points with the given stride (0 if n = 0).
P floor_min(const double* v, int64_t n, int64_t stride)
{
	P o{};
	for (int a = 0; a < 3 && n; ++a) {
		double m = INF;
		for (int64_t i = 0; i < n; ++i) m = std::min(m, v[i * stride + a]);
		o[a] = std::floor(m);
	}
	return o;
}

void check_finite(const double* v, int64_t n, const char* what)
{
	for (int64_t i = 0; i < n; ++i)
		if (!std::isfinite(v[i])) throw std::invalid_argument(std::string("well trace: non-finite value in ") + what);
}

// Cell sources ------------------------------------------------------------------------------------------------------

class BoxSource final : public CellSource
{
public:
	std::vector<double> xe, ye, zf;  // shifted
	int64_t n_cells() const override { return nx * ny * nz; }
	bool is_box() const override { return true; }
	const double* z(int64_t c) const { return &zf[((c % nx) * ny + (c / nx) % ny) * (nz + 1) + c / (nx * ny)]; }
	int corners(int64_t c, std::array<P, 8>& x) const override
	{
		const int64_t i = c % nx, j = (c / nx) % ny;
		const double x0 = xe[i], x1 = xe[i + 1], y0 = ye[j], y1 = ye[j + 1], z0 = z(c)[0], z1 = z(c)[1];
		x = {P{x0, y0, z0}, P{x1, y0, z0}, P{x1, y1, z0}, P{x0, y1, z0},
		     P{x0, y0, z1}, P{x1, y0, z1}, P{x1, y1, z1}, P{x0, y1, z1}};
		return 8;
	}
	void zrange(int64_t c, double& lo, double& hi) const override
	{
		lo = std::min(z(c)[0], z(c)[1]);
		hi = std::max(z(c)[0], z(c)[1]);
	}
	void column_xy(int64_t col, double, double, P& lo, P& hi) const override
	{
		lo = {xe[col % nx], ye[col / nx], 0.0};
		hi = {xe[col % nx + 1], ye[col / nx + 1], 0.0};
	}
};

// Corners interpolated on the pillars as in Mesh::calc_cell_nodes, recomputed here under this file's floating-point
// flags. CPG corner n lies on pillar (i + n % 2, j + n / 2 % 2), on the top face for n < 4.
class CornerPointSource final : public CellSource
{
public:
	const double *coord = nullptr, *zcorn = nullptr;
	int64_t n_cells() const override { return nx * ny * nz; }
	const double* pillar(int64_t c, int n) const
	{
		return coord + ((size_t)((c / nx) % ny + n / 2 % 2) * (nx + 1) + c % nx + n % 2) * 6;
	}
	double zc(int64_t c, int n) const
	{
		const size_t i = c % nx, j = (c / nx) % ny, k = c / (nx * ny);
		return zcorn[k * nx * ny * 8 + (n / 4) * nx * ny * 4 + (2 * j + n / 2 % 2) * nx * 2 + 2 * i + n % 2];
	}
	static void on_pillar(const double* c, double z, double& x, double& y)
	{
		const double xt = c[0], yt = c[1], zt = c[2], xb = c[3], yb = c[4], zb = c[5];
		x = xt;
		y = yt;
		if (zt == zb) return;  // a pillar with equal end depths is taken as vertical
		double t = (xb - xt) / (zt - zb);
		x = xt + t * (zt - z);
		t = (yb - yt) / (zt - zb);
		y = yt + t * (zt - z);
	}
	int corners(int64_t c, std::array<P, 8>& x) const override
	{
		static const int vtk_to_cpg[8] = {0, 1, 3, 2, 4, 5, 7, 6};
		for (int v = 0; v < 8; ++v) {
			const int n = vtk_to_cpg[v];
			const double z = zc(c, n);
			double px, py;
			on_pillar(pillar(c, n), z, px, py);
			x[v] = {px - origin[0], py - origin[1], z - origin[2]};
		}
		return 8;
	}
	void zrange(int64_t c, double& lo, double& hi) const override
	{
		lo = INF;
		hi = -INF;
		for (int n = 0; n < 8; ++n) {
			lo = std::min(lo, zc(c, n) - origin[2]);
			hi = std::max(hi, zc(c, n) - origin[2]);
		}
	}
	void column_xy(int64_t col, double z0, double z1, P& lo, P& hi) const override
	{
		lo = {INF, INF, 0.0};
		hi = {-INF, -INF, 0.0};
		for (int n = 0; n < 4; ++n)
			for (double z : {z0 + origin[2], z1 + origin[2]}) {
				double px, py;
				on_pillar(pillar(col, n), z, px, py);
				lo = {std::min(lo[0], px - origin[0]), std::min(lo[1], py - origin[1]), 0.0};
				hi = {std::max(hi[0], px - origin[0]), std::max(hi[1], py - origin[1]), 0.0};
			}
	}
};

class PolySource final : public CellSource
{
public:
	std::vector<P> nodes;  // shifted
	const int64_t *offsets = nullptr, *cell_nodes = nullptr;
	int64_t count = 0;
	int64_t n_cells() const override { return count; }
	int corners(int64_t c, std::array<P, 8>& x) const override
	{
		for (int64_t r = offsets[c]; r < offsets[c + 1]; ++r) x[r - offsets[c]] = nodes[cell_nodes[r]];
		return (int)(offsets[c + 1] - offsets[c]);
	}
};

class GmshSource final : public CellSource
{
public:
	const Mesh* mesh = nullptr;
	int64_t first = 0, count = 0;
	int64_t n_cells() const override { return count; }
	int corners(int64_t c, std::array<P, 8>& x) const override
	{
		const Elem& e = mesh->elems[first + c];
		for (index_t i = 0; i < e.n_pts; ++i) {
			const Vector3& v = mesh->nodes[mesh->elem_nodes[e.pts_offset + i]];
			x[i] = {v.x - origin[0], v.y - origin[1], v.z - origin[2]};
		}
		return (int)e.n_pts;
	}
};
} // namespace

// -------------------------------------------------------------------------------------------------------------------

CellSource::~CellSource() = default;

void CellSource::zrange(int64_t, double&, double&) const { throw std::logic_error("zrange: not a structured source"); }

void CellSource::column_xy(int64_t, double, double, P&, P&) const
{
	throw std::logic_error("column_xy: not a structured source");
}

const Index& CellSource::index() const
{
	std::call_once(index_once_, [this] { index_ = build_index(*this); });
	return *index_;
}

void CellSource::set_surfaces(const double* xyz, int64_t n_points, const int64_t* offsets, const int64_t* nodes,
                              const int64_t* ids, const double* aperture, int64_t n_polygons)
{
	if (index_) throw std::logic_error("set_surfaces: call it before the first trace or locate");
	check_finite(xyz, 3 * n_points, "surface nodes");
	if (offsets[0] != 0) throw std::invalid_argument("set_surfaces: offsets must start at 0");
	for (int64_t j = 0; j < n_polygons; ++j) {
		const std::string poly = "set_surfaces: polygon " + std::to_string(j);
		if (offsets[j + 1] - offsets[j] != 3 && offsets[j + 1] - offsets[j] != 4)
			throw std::invalid_argument(poly + " needs 3 or 4 nodes");
		if (!(aperture[j] >= 0.0) || !std::isfinite(aperture[j]))
			throw std::invalid_argument(poly + ": aperture must be finite and non-negative");
		for (int64_t r = offsets[j]; r < offsets[j + 1]; ++r)
			if (nodes[r] < 0 || nodes[r] >= n_points) throw std::invalid_argument(poly + ": node id out of range");
	}
	s_points.resize(n_points);
	for (int64_t i = 0; i < n_points; ++i) s_points[i] = sub({xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]}, origin);
	s_offsets.assign(offsets, offsets + n_polygons + 1);
	s_nodes.assign(nodes, nodes + offsets[n_polygons]);
	s_id.assign(ids, ids + n_polygons);
	s_aperture.assign(aperture, aperture + n_polygons);
}

std::unique_ptr<CellSource> make_box_source(int64_t nx, int64_t ny, int64_t nz, const double* x_edges,
                                            const double* y_edges, const double* z_faces)
{
	if (nx < 1 || ny < 1 || nz < 1) throw std::invalid_argument("box source: nx, ny, nz must be positive");
	const int64_t n_z = nx * ny * (nz + 1);
	check_finite(x_edges, nx + 1, "x_edges");
	check_finite(y_edges, ny + 1, "y_edges");
	check_finite(z_faces, n_z, "z_faces");
	if (!std::is_sorted(x_edges, x_edges + nx + 1) || !std::is_sorted(y_edges, y_edges + ny + 1))
		throw std::invalid_argument("box source: x_edges and y_edges must not decrease");
	auto s = std::make_unique<BoxSource>();
	s->nx = nx;
	s->ny = ny;
	s->nz = nz;
	s->origin = {std::floor(x_edges[0]), std::floor(y_edges[0]), std::floor(*std::min_element(z_faces, z_faces + n_z))};
	for (int64_t i = 0; i <= nx; ++i) s->xe.push_back(x_edges[i] - s->origin[0]);
	for (int64_t j = 0; j <= ny; ++j) s->ye.push_back(y_edges[j] - s->origin[1]);
	for (int64_t r = 0; r < n_z; ++r) s->zf.push_back(z_faces[r] - s->origin[2]);
	return s;
}

std::unique_ptr<CellSource> make_corner_point_source(int64_t nx, int64_t ny, int64_t nz, const double* coord,
                                                     const double* zcorn)
{
	if (nx < 1 || ny < 1 || nz < 1) throw std::invalid_argument("corner-point source: nx, ny, nz must be positive");
	const int64_t n_coord = 6 * (nx + 1) * (ny + 1), n_z = 8 * nx * ny * nz;
	check_finite(coord, n_coord, "COORD");
	check_finite(zcorn, n_z, "ZCORN");
	auto s = std::make_unique<CornerPointSource>();
	s->nx = nx;
	s->ny = ny;
	s->nz = nz;
	s->coord = coord;
	s->zcorn = zcorn;
	s->origin = floor_min(coord, n_coord / 3, 3);  // pillar end points (x, y, z)
	s->origin[2] = std::floor(*std::min_element(zcorn, zcorn + n_z));
	return s;
}

std::unique_ptr<CellSource> make_cell_source(const double* nodes, int64_t n_nodes, const int64_t* offsets,
                                             const int64_t* cell_nodes, int64_t n_cells)
{
	check_finite(nodes, 3 * n_nodes, "nodes");
	if (n_cells < 0 || offsets[0] != 0) throw std::invalid_argument("cell source: offsets must start at 0");
	for (int64_t c = 0; c < n_cells; ++c) {
		const int64_t n = offsets[c + 1] - offsets[c];
		if (n != 4 && n != 5 && n != 6 && n != 8)
			throw std::invalid_argument("cell source: cell " + std::to_string(c) + " has " + std::to_string(n) +
			                            " nodes (4, 5, 6 or 8 expected)");
		for (int64_t r = offsets[c]; r < offsets[c + 1]; ++r)
			if (cell_nodes[r] < 0 || cell_nodes[r] >= n_nodes)
				throw std::invalid_argument("cell source: node id out of range in cell " + std::to_string(c));
	}
	auto s = std::make_unique<PolySource>();
	s->offsets = offsets;
	s->cell_nodes = cell_nodes;
	s->count = n_cells;
	s->origin = floor_min(nodes, n_nodes, 3);
	for (int64_t i = 0; i < n_nodes; ++i)
		s->nodes.push_back(sub({nodes[3 * i], nodes[3 * i + 1], nodes[3 * i + 2]}, s->origin));
	return s;
}

std::unique_ptr<CellSource> make_gmsh_source(const Mesh& mesh, const double* aperture, int64_t n_aperture)
{
	auto s = std::make_unique<GmshSource>();
	s->mesh = &mesh;
	const auto range = [&](ElemLoc loc) {
		const auto it = mesh.region_ranges.find(loc);
		return it == mesh.region_ranges.end() ? std::pair<index_t, index_t>{0, 0} : it->second;
	};
	const auto [first, last] = range(MATRIX);
	s->first = first;
	s->count = last - first;
	P lo{INF, INF, INF};
	for (int64_t c = 0; c < s->count; ++c) {
		const Elem& e = mesh.elems[s->first + c];
		if (e.type != mesh::TETRA && e.type != mesh::PYRAMID && e.type != mesh::PRISM && e.type != mesh::HEX)
			throw std::invalid_argument("gmsh source: matrix element " + std::to_string(c) + " is not a 3-D cell");
		for (index_t i = 0; i < e.n_pts; ++i) {
			const Vector3& v = mesh.nodes[mesh.elem_nodes[e.pts_offset + i]];
			check_finite(v.values.data(), 3, "gmsh nodes");
			lo = {std::min(lo[0], v.x), std::min(lo[1], v.y), std::min(lo[2], v.z)};
		}
	}
	if (s->count) s->origin = {std::floor(lo[0]), std::floor(lo[1]), std::floor(lo[2])};
	// FRACTURE elements (triangles and quadrilaterals) become surfaces, one vertex list each. Their apertures
	// default to init_apertures of the Mesh, which its fracture connections also use.
	const auto [f0, f1] = range(FRACTURE);
	if (f1 == f0) return s;
	if (!aperture) {
		aperture = mesh.init_apertures.data();
		n_aperture = (int64_t)mesh.init_apertures.size();
	}
	if (n_aperture != 1 && n_aperture != f1 - f0)
		throw std::invalid_argument("gmsh source: " + std::to_string(f1 - f0) +
		                            " fracture elements need one aperture each, or one for all");
	std::vector<double> xyz, ap;
	std::vector<int64_t> offsets{0}, nodes, ids;
	for (index_t e = f0; e < f1; ++e) {
		const Elem& el = mesh.elems[e];
		for (index_t i = 0; i < el.n_pts; ++i) {
			const Vector3& v = mesh.nodes[mesh.elem_nodes[el.pts_offset + i]];
			xyz.insert(xyz.end(), {v.x, v.y, v.z});
			nodes.push_back((int64_t)nodes.size());
		}
		offsets.push_back((int64_t)nodes.size());
		ids.push_back(e);
		ap.push_back(aperture[n_aperture == 1 ? 0 : e - f0]);
	}
	s->set_surfaces(xyz.data(), (int64_t)nodes.size(), offsets.data(), nodes.data(), ids.data(), ap.data(), f1 - f0);
	return s;
}

TraceResult trace(const CellSource& src, const int64_t* branch_ptr, int64_t n_branches, const double* xyz,
                  int n_threads)
{
	init_exact();
	if (n_branches < 0 || n_branches >= (int64_t)std::numeric_limits<int32_t>::max() || branch_ptr[0] != 0)
		throw std::invalid_argument("well trace: branch_ptr must start at 0");
	std::vector<int64_t> cstart(n_branches + 1, 0);  // first chord of each branch
	for (int64_t b = 0; b < n_branches; ++b) {
		const int64_t np = branch_ptr[b + 1] - branch_ptr[b];
		if (np < 0 || np - 1 > (int64_t)std::numeric_limits<int32_t>::max())
			throw std::invalid_argument("well trace: branch_ptr must not decrease");
		cstart[b + 1] = cstart[b] + std::max<int64_t>(np - 1, 0);
	}
	check_finite(xyz, 3 * branch_ptr[n_branches], "trajectory");
	const Index& idx = src.index();
	const int64_t n_chords = cstart[n_branches];
	const auto branch_of = [&](int64_t g) {
		return (int64_t)(std::upper_bound(cstart.begin(), cstart.end(), g) - cstart.begin()) - 1;
	};
	int nt = 1;
#ifdef _OPENMP
	nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#else
	(void)n_threads;
#endif
	struct Span
	{
		int32_t tid;
		int64_t r0, r1, f0, f1, d0, d1;  // where the chord's rows, fracture rows and (row, cell) pairs lie in buf[tid]
	};
	std::vector<Buffer> buf(nt);
	std::vector<Span> span(n_chords);
	const auto run = [&](int tid, int64_t g, Scratch& s) {
		const int64_t i0 = branch_ptr[branch_of(g)] + g - cstart[branch_of(g)];
		Buffer& o = buf[tid];
		Span& sp = span[g];
		sp = {tid, (int64_t)o.rows.size(), 0, (int64_t)o.fr.size(), 0, (int64_t)o.deg.size(), 0};
		try {
			trace_chord(src, idx, shifted(xyz + 3 * i0, src.origin), shifted(xyz + 3 * (i0 + 1), src.origin), s, o);
		}
		catch (...) {  // this handler neither allocates nor throws
			if (g < o.err_chord) {
				o.err_chord = g;
				o.err = std::current_exception();
			}
		}
		sp.r1 = (int64_t)o.rows.size();
		sp.f1 = (int64_t)o.fr.size();
		sp.d1 = (int64_t)o.deg.size();
	};
	// Trace the chords in parallel. The rows of each chord stay in its thread's buffer until the copy in chord order.
#ifdef _OPENMP
#pragma omp parallel num_threads(nt)
	{
		Scratch s;
		const int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic, 16)
		for (int64_t g = 0; g < n_chords; ++g) run(tid, g, s);
	}
#else
	Scratch s;
	for (int64_t g = 0; g < n_chords; ++g) run(0, g, s);
#endif
	// Exceptions never leave the parallel region; the error of the lowest-numbered failing chord is rethrown here.
	const Buffer& failed = *std::min_element(buf.begin(), buf.end(), [](const Buffer& a, const Buffer& b) {
		return a.err_chord < b.err_chord;
	});
	if (failed.err) {
		const int64_t g = failed.err_chord, b = branch_of(g);
		const std::string at = "well trace: branch " + std::to_string(b) + ", chord " + std::to_string(g - cstart[b]);
		try {
			std::rethrow_exception(failed.err);
		}
		catch (const std::exception& e) {
			throw std::runtime_error(at + ": " + e.what());
		}
		catch (...) {
			throw std::runtime_error(at + ": unknown error");
		}
	}

	// Offsets of each chord's rows in the result, by prefix sums; then the rows are copied in parallel.
	std::vector<int64_t> ro(n_chords + 1, 0), fo(n_chords + 1, 0), dof(n_chords + 1, 0);
	for (int64_t g = 0; g < n_chords; ++g) {
		ro[g + 1] = ro[g] + span[g].r1 - span[g].r0;
		fo[g + 1] = fo[g] + span[g].f1 - span[g].f0;
		dof[g + 1] = dof[g] + span[g].d1 - span[g].d0;
	}
	TraceResult r;
	for (auto* v : {&r.branch, &r.chord}) v->resize(ro.back());
	for (auto* v : {&r.t0, &r.t1}) v->resize(ro.back());
	r.cell.resize(ro.back());
	r.flag.resize(ro.back());
	for (auto* v : {&r.s_branch, &r.s_chord}) v->resize(fo.back());
	for (auto* v : {&r.s_t0, &r.s_t1}) v->resize(fo.back());
	r.s_id.resize(fo.back());
	for (auto* v : {&r.deg_row, &r.deg_cell}) v->resize(dof.back());
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 256)
#endif
	for (int64_t g = 0; g < n_chords; ++g) {
		const Span& sp = span[g];
		const Buffer& o = buf[sp.tid];
		const int32_t b = (int32_t)branch_of(g), k = (int32_t)(g - cstart[b]);
		for (int64_t i = 0, at = ro[g]; i < sp.r1 - sp.r0; ++i, ++at) {
			const Row& w = o.rows[sp.r0 + i];
			r.branch[at] = b;
			r.chord[at] = k;
			r.cell[at] = w.cell;
			r.t0[at] = w.t0;
			r.t1[at] = w.t1;
			r.flag[at] = w.flag;
		}
		for (int64_t i = 0, at = fo[g]; i < sp.f1 - sp.f0; ++i, ++at) {
			const FracRow& w = o.fr[sp.f0 + i];
			r.s_branch[at] = b;
			r.s_chord[at] = k;
			r.s_id[at] = w.id;
			r.s_t0[at] = w.t0;
			r.s_t1[at] = w.t1;
		}
		for (int64_t i = 0, at = dof[g]; i < sp.d1 - sp.d0; ++i, ++at) {
			r.deg_row[at] = ro[g] + o.deg[sp.d0 + i].first - sp.r0;
			r.deg_cell[at] = o.deg[sp.d0 + i].second;
		}
	}
	// PENDING rows become OUTSIDE before the first and after the last row in the mesh of their branch, else GAP.
#ifdef _OPENMP
#pragma omp parallel for num_threads(nt) schedule(dynamic, 16)
#endif
	for (int64_t b = 0; b < n_branches; ++b) {
		const int64_t a = ro[cstart[b]], e = ro[cstart[b + 1]];
		int64_t first = e, last = a - 1;
		for (int64_t i = a; i < e; ++i)
			if (r.cell[i] >= 0 || r.flag[i] == DEGENERATE) {
				first = std::min(first, i);
				last = i;
			}
		for (int64_t i = a; i < e; ++i)
			if (r.flag[i] == PENDING) r.flag[i] = i < first || i > last ? OUTSIDE : GAP;
	}
	for (const Buffer& o : buf) add(r.stats, o.st);
	r.stats.n_items = (int64_t)idx.cells.order.size();
	r.stats.index_bytes = idx.cells.bytes() + idx.surfaces.bytes() +
	                      (int64_t)(idx.col_lo.size() * 2 * sizeof(P) + idx.col_mono.size());
	return r;
}

PointOwners locate_points(const CellSource& src, const double* xyz, int64_t n)
{
	init_exact();
	const Index& idx = src.index();
	PointOwners r;
	r.closure_ptr.assign(1, 0);
	Scratch s;
	TraceStats st;
	std::vector<int64_t> closure;
	for (int64_t i = 0; i < n; ++i) {
		const P p = shifted(xyz + 3 * i, src.origin);
		gather(src, idx, p, P{0.0, 0.0, 0.0}, margin_for(idx, maxabs(p)), s);
		s.act.resize(s.cands.size());
		std::iota(s.act.begin(), s.act.end(), 0u);
		closure.clear();
		const auto [cell, flag] = decide(src, s, ChordPoint{p, p, p}, st, &closure);
		r.cell.push_back(cell);
		r.flag.push_back(flag == PENDING ? (uint8_t)OUTSIDE : flag);
		std::sort(closure.begin(), closure.end());
		r.closure.insert(r.closure.end(), closure.begin(), closure.end());
		r.closure_ptr.push_back((int64_t)r.closure.size());
	}
	return r;
}

int64_t cell_frames(const CellSource& src, const int64_t* ids, int64_t n, FrameMode mode, double* R, double* D,
                    double* V, double* M, double* W)
{
	static const int pairs[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};  // xx, xy, xz, yy, yz, zz
	int64_t n_collapsed = 0;
	std::array<P, 8> x;
	for (int64_t r = 0; r < n; ++r) {
		const int64_t c = ids[r];
		if (c < 0 || c >= src.n_cells())
			throw std::out_of_range("cell_frames: cell id " + std::to_string(c) + " out of range");
		const int nc = src.corners(c, x);
		if (!std::all_of(x.begin(), x.begin() + nc, sane))
			throw std::invalid_argument("cell_frames: cell " + std::to_string(c) +
			                            " has non-finite corner coordinates or coordinates beyond 1e15");
		// Volume and moments, relative to the vertex mean, from the tetrahedra between that mean and each fan triangle.
		// A tetrahedron (0, u, v, w) with 6 V_t = u . (v x w) and s = u + v + w has int x dV = 6 V_t s / 24 and
		// int x x^T dV = 6 V_t (u u^T + v v^T + w w^T + s s^T) / 120.
		P c0{0.0, 0.0, 0.0};
		for (int i = 0; i < nc; ++i) c0 = add(c0, x[i]);
		c0 = scale(c0, 1.0 / nc);
		double v6 = 0.0, a6 = 0.0, m2[6] = {0, 0, 0, 0, 0, 0};
		P m1{0.0, 0.0, 0.0};
		for_each_triangle(x, nc, [&](const P& a, const P& b, const P& f) {
			const P u = sub(a, c0), v = sub(b, c0), w = sub(f, c0), sm = add(add(u, v), w);
			const double t6 = dot(u, cross(v, w));
			v6 += t6;
			a6 += std::fabs(t6);
			m1 = add(m1, scale(sm, t6));
			for (int q = 0; q < 6; ++q) {
				const int i = pairs[q][0], j = pairs[q][1];
				m2[q] += t6 * (u[i] * u[j] + v[i] * v[j] + w[i] * w[j] + sm[i] * sm[j]);
			}
		});
		if (V) V[r] = std::fabs(v6 / 6.0);
		if (mode == FrameMode::MOMENTS) {
			// A flat cell, or a self-intersecting one whose parts cancel, gets zero moments and counts as collapsed.
			// Threshold: 1e-12 of the summed absolute tetrahedron volumes, far above the rounding of their signed sum.
			if (!(std::fabs(v6) > 1e-12 * a6)) {
				++n_collapsed;
				if (M) std::fill(M + 6 * r, M + 6 * r + 6, 0.0);
				continue;
			}
			const P xc = scale(m1, 1.0 / (4.0 * v6));  // (sum 6 V_t s / 24) / V
			for (int q = 0; M && q < 6; ++q) M[6 * r + q] = m2[q] / (20.0 * v6) - xc[pairs[q][0]] * xc[pairs[q][1]];
			continue;
		}
		if (nc != 8)
			throw std::invalid_argument("cell_frames: hex_ecl needs hexahedra; cell " + std::to_string(c) + " has " +
			                            std::to_string(nc) + " corners");
		// face-corner means in VTK order: -I {0, 3, 4, 7}, +I {1, 2, 5, 6}, -J {0, 1, 4, 5}, +J {2, 3, 6, 7},
		// -K {0, 1, 2, 3}, +K {4, 5, 6, 7}
		const auto fm = [&](int a, int b, int e, int f, int d) { return mean4(x[a][d], x[b][d], x[e][d], x[f][d]); };
		P I, J, K;
		for (int d = 0; d < 3; ++d) {
			I[d] = fm(1, 2, 6, 5, d) - fm(0, 3, 7, 4, d);
			J[d] = fm(2, 3, 7, 6, d) - fm(0, 1, 5, 4, d);
			K[d] = fm(4, 5, 6, 7, d) - fm(0, 1, 2, 3, d);
		}
		const double dx = std::hypot(I[0], I[1]), dy = std::hypot(J[0], J[1]);  // OPM getCellDims
		if (D) {
			D[3 * r] = dx;
			D[3 * r + 1] = dy;
			D[3 * r + 2] = K[2];
		}
		if (W) {
			// outward HEX faces +d, -d of I, J, K; a quad's vector area is half the cross product of its diagonals
			static const int faces[3][2] = {{3, 5}, {4, 2}, {1, 0}};
			const auto area = [&](const Face& f) {
				return scale(cross(sub(x[f[2]], x[f[0]]), sub(x[f[3]], x[f[1]])), 0.5);
			};
			const P* m[3] = {&I, &J, &K};
			for (int d = 0; d < 3; ++d) {
				const P s = sub(area(HEX[faces[d][0]]), area(HEX[faces[d][1]]));
				for (int a = 0; a < 3; ++a) W[9 * r + 3 * d + a] = (*m[d])[a] * s[a];
			}
		}
		if (!R) continue;
		// symmetric orthonormalization as in ResInsight and OPM: e3 = unit(I x J), e1 = unit(I + J x e3),
		// e2 = unit(J - I x e3); the identity for a collapsed cell
		P e[3] = {P{1, 0, 0}, P{0, 1, 0}, P{0, 0, 1}}, e3 = cross(I, J);
		if (norm(e3) > 1e-12 * norm(I) * norm(J)) {
			e[2] = unit(e3);
			e[0] = unit(add(I, cross(J, e[2])));
			e[1] = unit(sub(J, cross(I, e[2])));
		}
		else
			++n_collapsed;
		for (int a = 0; a < 3; ++a) std::copy(e[a].begin(), e[a].end(), R + 9 * r + 3 * a);
	}
	return n_collapsed;
}

int orient2d_sign(const double* a, const double* b, const double* c)
{
	init_exact();
	return sgn(orient2d(const_cast<double*>(a), const_cast<double*>(b), const_cast<double*>(c)));
}

int orient3d_sign(const double* a, const double* b, const double* c, const double* d)
{
	init_exact();
	return sgn(orient3d(const_cast<double*>(a), const_cast<double*>(b), const_cast<double*>(c), const_cast<double*>(d)));
}
} // namespace mesh::wells
