// wedge.geo with the band interfaces x + y = a/2, a, 3a/2 of the layered case as mesh lines,
// so that every wedge lies in one band
a = 1000;
DefineConstant[lc = 50.0];
h = 10;
Nz = 1;

Point(1) = {0, 0, 0, lc};
Point(2) = {a / 2, 0, 0, lc};
Point(3) = {a, 0, 0, lc};
Point(4) = {a, a / 2, 0, lc};
Point(5) = {a, a, 0, lc};
Point(6) = {a / 2, a, 0, lc};
Point(7) = {0, a, 0, lc};
Point(8) = {0, a / 2, 0, lc};

For i In {1:8}
  Line(i) = {i, i % 8 + 1};
EndFor
Line(9) = {2, 8};
Line(10) = {3, 7};
Line(11) = {4, 6};

Curve Loop(1) = {1:8};
Plane Surface(1) = {1};
Curve{9, 10, 11} In Surface{1};

out[] = Extrude {0, 0, h} {
		Surface{1};
		Layers{Nz};
		Recombine;
	};

Physical Volume("matrix", 99991) = {out[1]};
Physical Surface("boundary_side", 991) = {out[2], out[3], out[4], out[5], out[6], out[7], out[8], out[9]};
Physical Surface("boundary_zm", 995) = {1};
Physical Surface("boundary_zp", 996) = {out[0]};
Mesh 3;
Coherence Mesh;
Mesh.MshFileVersion = 2.1;
