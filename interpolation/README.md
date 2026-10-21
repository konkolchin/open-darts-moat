# openDARTS interpolation library

C++ (and optional CUDA) operator-interpolation library used by open-DARTS:
CPU/GPU linear and multilinear adaptive interpolators, the evaluator interface
(`evaluator_iface.h`) and the `interpolators` pybind11 module.

The folder builds on its own and can be reused from other projects.

## CMake targets

| Target | Purpose |
|---|---|
| `darts::interpolation_headers` | Header-only access (e.g. `evaluator_iface.h`), no link dependency |
| `darts_interpolation` | Core OBJECT library |
| `interpolators` | pybind11 module (`darts.interpolators` in open-DARTS) |

## Build options

| Option | Default | Meaning |
|---|---|---|
| `OPENDARTS_INTERPOLATOR_PROFILE` | `FULL` | `MINIMAL` (multilinear uint64 only) or `FULL` (+ linear) |
| `OPENDARTS_MAX_DIMS` | `8` | Maximum OBL dimensions (`MAX_DIMS`) |
| `CUDA` | unset | Build GPU interpolators |

`opendarts_compiler_flags` and `pybind11::pybind11` are taken from the parent
project when present; otherwise minimal fallbacks are created (pybind11 is found
via `find_package`, or `../thirdparty/pybind11` if present).

## Usage

Standalone build and tests:

```bash
cmake -S interpolation -B build_interp -DCMAKE_BUILD_TYPE=Release
cmake --build build_interp -j
ctest --test-dir build_interp
```

From another project (e.g. as a git submodule):

```cmake
add_subdirectory(external/interpolation)
target_link_libraries(my_target PRIVATE darts::interpolation_headers)
```

## Notes

- Python glue (`PhysicsBase.create_interpolator`, OBL cache) lives in open-DARTS
  and depends on the compiled class names; keep both in sync.
- Python tests that need `darts.engines` stay in `tests/interpolators/`.
