// Displaced-fault-reactivation mesh: a single straight fault (dip angle phi,
// through the origin) split into several Line entities and extruded into a thin
// 3D slab. The fault is subdivided (not geometrically offset) so that: (1) points
// at y = -a, a, b, -b can serve as junctions for the connector lines coming in
// from the domain edges, which is what splits the domain into 4 mesh-graded plane
// surfaces; and (2) the far tip extensions (toward y = +-Lplus) are separate
// embedded lines used only to force mesh points at the tips.
// This "coarse_longer" variant uses a coarse background mesh (lc) and extends the
// fault tip lines further (larger Lplus) than the base "coarse" setup, to push
// the tips further from the region of interest and reduce boundary effects.
//
// Schematic (NOT to scale -- x is hugely exaggerated; in reality points 15-20
// sit within +-165 of x=0, versus domain edges at x=+-2250):
//
//   6 (-W/2,Y2) ------------------------------------------ 5 (W/2,Y2)
//   |                                     19 (tip, +Lplus) /|
//   |                     Surface 4 (OUTER)            .-'  |
//   7 (-W/2,a) ---------------- 17 ==== 18 ------------ 4 (W/2,b)
//   |     conn.12 \\           / 14 \\ 13 \\  conn.10 /     |
//   |               \\        /       \\    \\       /      |
//   |     Surface 3   \\    (origin)    \\    Surface 2      |
//   |                   \\               \\                 |
//   8 (-W/2,-b) --------- 15 ============ 16 --- conn.9 --- 3 (W/2,-a)
//   |                 .-'  conn.11              Surface 1  |
//   |               20 (tip, -Lplus)                        |
//   1 (-W/2,Y1) ------------------------------------------ 2 (W/2,Y1)
//
//   Fault core  = Lines 13,14,15 (18-17-16-15), one straight line, dip phi
//   Tip exts    = Lines 16,17 (15->20, 18->19), embedded, no surface role
//   Connectors  = Lines 9,10,11,12, edge point -> same-y fault point
//   RES1/RES2 volumes come from extruding Surfaces 3/2 (the near-fault wedges);
//   OUTER comes from extruding Surfaces 1/4 (the far-field blocks).

W = 4500.0;            // domain width (x-extent)
H = 4500.0;             // domain height (y-extent)
a = 75.0;               // half-distance from mid-height to the inner connector junction points on the fault
D = H / 2;              // half of domain height
Y1 = D - H;              // bottom of domain (y = -H/2)
Y2 = D;                  // top of domain (y = H/2)
b = 150;                // half-distance from mid-height to the outer connector junction points on the fault
Lplus = b + 300;         // distance the fault tip extension lines reach beyond b/-b (longer than base "coarse" setup's b+20)
phi = 70 * Pi / 180;     // fault dip angle from horizontal, used to project y-offsets into x via Tan(phi) so all fault points stay collinear
lc = 100;                // background mesh element size (coarser than the "fine" setup)
mult = 0.5;              // mesh size multiplier near the fault-adjacent domain edges (points 3,4,7,8)
mult1 = 0.01;            // mesh size multiplier on the fault line points themselves (much finer, resolves fault geometry)

// Outer domain boundary corners/edge points (rectangle -W/2..W/2 x Y1..Y2),
// with points 3,4,7,8 marking where the connector lines to the fault meet the
// left/right domain edges at y = -a, b, a, -b.
Point(1) = {-W/2, Y1, 0, lc};
Point(2) = {W/2, Y1, 0, lc};
Point(3) = {W/2, -a, 0, mult * lc};
Point(4) = {W/2, b, 0, mult * lc};
Point(5) = {W/2, Y2, 0, lc};
Point(6) = {-W/2, Y2, 0, lc};
Point(7) = {-W/2, a, 0, mult * lc};
Point(8) = {-W/2, -b, 0, mult * lc};

// Fault-line points: x-coordinates are back-projected from y via Cot(phi) = 1/Tan(phi),
// so ALL of these points (15-20) are collinear on the single line x = y/Tan(phi) —
// there is no geometric offset between them, only a subdivision into separate Points.
// Points 19/20 are the far tip extensions (at +-Lplus), beyond junction points 15/18.
Point(15) = {-b / Tan(phi), -b, 0, mult1 * lc};
Point(16) = {-a / Tan(phi), -a, 0, mult1 * lc};
Point(17) = {a / Tan(phi), a, 0, mult1 * lc};
Point(18) = {b / Tan(phi), b, 0, mult1 * lc};
Point(19) = {Lplus / Tan(phi), Lplus, 0, mult1 * lc};
Point(20) = {-Lplus / Tan(phi), -Lplus, 0, mult1 * lc};

// Outer domain boundary (rectangle), traversed 1->2->3->4->5->6->7->8->1
Line(1) = {1,2};
Line(2) = {2,3};
Line(3) = {3,4};
Line(4) = {4,5};
Line(5) = {5,6};
Line(6) = {6,7};
Line(7) = {7,8};
Line(8) = {8,1};

// Connector lines linking the domain edge points to the fault points
Line(9) = {3, 16};
Line(10) = {4, 18};
Line(11) = {8, 15};
Line(12) = {7, 17};
// The fault itself, split at the connector junction points (13,14,15 are collinear,
// together forming one straight line from point 18 to point 15)
Line(13) = {18, 17};
Line(14) = {17, 16};
Line(15) = {16, 15};
// Fault tip extension lines (continuing the same straight line further out, length controlled by Lplus)
Line(16) = {15, 20};
Line(17) = {18, 19};

// Surfaces are split into 4 sub-regions around the fault so mesh density can vary
// (finer mult1-sized elements near the fault, coarser lc elements away from it):
//  1: lower-left block (bounded by outer edges 1,2,8 and fault-side lines 9,15,11)
//  2: lower fault-side wedge between edge point 3/4 and fault points 16/17/18
//  3: upper fault-side wedge between edge point 7/8 and fault points 15/16/17
//  4: upper-right block (bounded by outer edges 4,5,6 and fault-side lines 12,13,10)
// Loops 5 and 6 are degenerate (line and its reverse) used only to mark the fault
// tip extension lines as internal embedded curves, not real closed loops.
Line Loop(1) = {1, 2, 9, 15, -11, 8};
Line Loop(2) = {3, 10, 13, 14, -9};
Line Loop(3) = {-12,7,11,-15,-14};
Line Loop(4) = {4, 5, 6, 12, -13, -10};
Line Loop(5) = {16, -16};
Line Loop(6) = {17, -17};

// Plane surfaces; loops 5/6 (the tip extension lines) are subtracted so they are
// embedded in surfaces 1 and 4 as internal constraint edges rather than holes.
Plane Surface(1) = {1, -5};
Plane Surface(2) = {2};
Plane Surface(3) = {3};
Plane Surface(4) = {4, -6};

// Extrude all 2D surfaces by 500 in z, single layer, recombine into hexahedra
// to build the 3D slab. out[] holds the resulting volumes/side-surfaces indexed
// by extrusion order (top surface, volume, then 4 side surfaces per input surface).
out[] = Extrude {0, 0, 500} {
	 Surface{:};
	 Layers{1};
	 Recombine;
	};

// Physical group tags used by the solver to identify boundaries/regions
LEFT = 991;
LEFT_FLOW = 981;
RIGHT = 992;
RIGHT_FLOW = 982;
BOT = 993;
TOP = 994;
ZM = 995;
ZP = 996;
RES1 = 99991;
RES2 = 99993;
OUTER = 99992;
FRAC = 9991;
FRAC_BOUND_STICK = 1;
FRAC_BOUND_FREE = 2;

// Reservoir volumes on either side of the fault (near-fault wedges) vs. the outer
// far-field volume; ZM/ZP are the z-min/z-max (front/back) faces of the slab.
Physical Volume(RES1) = {out[11]};
Physical Volume(RES2) = {out[18]};
Physical Volume(OUTER) = {out[1], out[25]};
Physical Surface(ZM) = {1,2,3,4};
Physical Surface(ZP) = {out[0], out[10], out[17], out[24]};
Physical Surface(BOT) = {out[2]};
Physical Surface(RIGHT) = {out[3], out[26]};
Physical Surface(RIGHT_FLOW) = {out[12]};
Physical Surface(TOP) = {out[27]};
Physical Surface(LEFT) = {out[7], out[28]};
Physical Surface(LEFT_FLOW) = {out[20]};
// The fault surface itself (extruded from fault Lines 13-15), used for contact/friction BCs
Physical Surface(FRAC) = {out[32], out[14], out[15], out[22], out[9]};//, out[4], out[12]};
// Fault boundary curves: STICK = fault tip endpoints held fixed (no-slip),
// FREE = remaining fault boundary edges free to slip
Physical Curve(FRAC_BOUND_STICK) = {53, 149};
Physical Curve(FRAC_BOUND_FREE) = {121, 17, 13, 14, 15, 16, 25, 22, 64, 63}; //,38,66,78,10,13,6,43};

Mesh 3;
Coherence Mesh;
Mesh.MshFileVersion = 2.1;
