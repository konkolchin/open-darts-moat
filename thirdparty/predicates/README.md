# Robust geometric predicates (Shewchuk)

`predicates.c` holds Jonathan Richard Shewchuk's "Routines for Arbitrary Precision Floating-point
Arithmetic and Fast Robust Geometric Predicates" (May 18, 1996), placed in the public domain by its
author. The well-trajectory tracer (`discretizer/src/mesh/well_trace.cpp`) uses its adaptive exact
`orient2d` and `orient3d`.

- Source: <https://www.cs.cmu.edu/~quake/robust.html>, file
  <https://www.cs.cmu.edu/afs/cs/project/quake/public/code/predicates.c>
- SHA256 of the original file:
  `f8662c3f407d1c1c5dcd4dd49ea8b8ddd801a71827d65734206ddc3741792029` (171,536 bytes, 4,262 lines)
- Licence of the original: public domain. Local changes: Apache-2.0, as the rest of open-DARTS.

## Local patch

1. Removed `#include <sys/time.h>` (not available with MSVC, and unused).
2. Removed the random-number test helpers `doublerand`, `narrowdoublerand`, `uniformdoublerand`,
   `floatrand`, `narrowfloatrand` and `uniformfloatrand` (they call POSIX `random()`).
3. Removed the trailing space after `det = adz * (bdxcdy - cdxbdy)` in `orient3d`, so that the
   repository's whitespace hook leaves the file unchanged.

No arithmetic is changed. `predicates.h` (new) declares `exactinit`, `orient2d` and `orient3d` with C
linkage for C++ callers.

## Build requirements

The predicates are exact only in IEEE-754 binary64 with round-to-nearest, without extended-precision
intermediates (x87 is not supported), with FTZ/DAZ off, and without contracted multiply-adds.
`discretizer/CMakeLists.txt` therefore builds `predicates.c` as its own C object library without
the project's C++ flags and with `-ffp-contract=off -fno-fast-math` (GCC, Clang) or `/fp:strict`
(MSVC); `discretizer/src/mesh/CMakeLists.txt` gives `well_trace.cpp` the same flags. `exactinit()`
runs once, through a function-local static in `well_trace.cpp`.
