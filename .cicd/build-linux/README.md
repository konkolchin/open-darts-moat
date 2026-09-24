# Container images

Three images live here, with different jobs. Picking the wrong one is the usual
source of confusion, so start with this table.

| File | Role | Used by | Size |
|---|---|---|---|
| `runtime-gpu-image.def` | **Run** open-DARTS models on GPUs | users, HPC, `apptainer pull` | 1.5 GB (SIF) |
| `builder-gpu-image.def` | **Compile** open-DARTS with CUDA | `apptainer-builder-gpu-image`, `build-linux-tahiti-image-gpu` | 6.3 GB unpacked |
| `Dockerfile` | **Compile** manylinux CPU wheels (GCC 13 on glibc 2.27) | `docker-builder-image` | — |

`Toolchain.cmake` belongs to the `Dockerfile` build.

---

## Running models (the runtime image)

```bash
apptainer pull oras://registry.gitlab.com/open-darts/open-darts/darts-gpu:latest
apptainer run --nv darts-gpu_latest.sif model.py
```

**Which tags exist.** `deploy-apptainer-runtime-gpu-image` publishes:

| Pipeline | Tags pushed |
|---|---|
| every `development` pipeline (push, web, schedule) | `latest`, `<sha12>` |
| release tag `vX.Y.Z` | `X.Y.Z`, `<sha12>` |
| other protected branch with `RUN_RUNTIME_IMAGE_DEPLOY=1` | `<sha12>` only |

So `latest` is the newest `development` build, `X.Y.Z` pins a release, and
`<sha12>` names an exact commit. `latest` only ever moves forward: a pipeline
claims it only while its commit is still the tip of `development`, so a slow
pipeline finishing late, or an old one being re-run, cannot roll it back.
Merge-request pipelines never publish.

Only this runtime image is published. The builder image is a CI tool and stays
on the tahiti runner's disk.

**Registry access.** The project is public, but its container registry is
currently set to *Only project members*, so an anonymous pull is refused with
`403 access forbidden`. Until a maintainer switches **Settings → General →
Visibility → Container registry** to *Everyone With Access*, log in first with a
personal access token that has the `read_registry` scope:

```bash
apptainer registry login -u <gitlab-username> -p <token> oras://registry.gitlab.com
```

That setting covers every image in this project's registry, not just this one.

`--nv` is not optional: it is how Apptainer injects the host's NVIDIA driver.
Without it the image refuses to start and tells you so.

```bash
# any command inside the environment
apptainer exec --nv darts-gpu.sif python -c "from importlib.metadata import version; print(version('open-darts'))"
apptainer exec --nv darts-gpu.sif darts --help

# check that the image and this host agree, before queueing a long job
apptainer test --nv darts-gpu.sif        # imports darts and runs a real CUDA kernel
apptainer inspect darts-gpu.sif          # CUDA version, GPU targets, CPU baseline, git ref

# data outside $HOME and $PWD has to be bind-mounted
apptainer run --nv -B /scratch/cases:/cases darts-gpu.sif /cases/run.py

# pick a GPU (the APPTAINERENV_ prefix passes a variable through)
APPTAINERENV_CUDA_VISIBLE_DEVICES=1 apptainer run --nv darts-gpu.sif model.py

# threads: open-DARTS honours OMP_NUM_THREADS, and the image does not set it
APPTAINERENV_OMP_NUM_THREADS=16 apptainer run --nv darts-gpu.sif model.py
```

### Support matrix

The default image is built against **CUDA 12.8**, the only toolkit that covers
every GPU the project runs on: CUDA 13 dropped Volta, and CUDA 12.7 and earlier
predate Blackwell.

**Nothing about the host has to match the image except the driver and the CPU.**
The image carries its own CUDA runtime and its own Python, and `--nv` injects
only the host *driver*, so the host's CUDA toolkit, distro and glibc are all
irrelevant. There is no per-machine rebuild.

The image ships SASS for one compute-capability major each, which by NVIDIA's
binary-compatibility rule (*a cubin for X.y runs on X.z when z ≥ y*) covers the
minor revisions above it:

| Shipped | Covers | Examples |
|---|---|---|
| `sm_70` cubin | 7.0, 7.2, 7.5 | V100, Xavier, T4, RTX 20xx |
| `sm_80` cubin | 8.0, 8.6, 8.7, 8.9 | A100, A10, A40, RTX 30xx, Orin, L4, L40S, RTX 40xx |
| `sm_90` cubin | 9.0 | H100, H200, GH200 |
| `sm_100` cubin | 10.x | B200, GB200 |
| `sm_120` cubin | 12.0 | RTX 50xx, RTX PRO Blackwell |
| `compute_120` PTX | newer than 12.0 | JIT on first run, cached in `~/.nv/ComputeCache` |

Not covered: compute capability **below 7.0** (P100, Maxwell). Note the PTX
fallback only works *upward* — it cannot be JIT'd down to an older
architecture, which is why 10.x needs its own cubin rather than relying on it.

| | |
|---|---|
| Minimum driver | **r525** (CUDA 12 minor-version compatibility). Older still works on datacenter GPUs via the bundled forward-compat `libcuda`, which the runscript engages by itself. |
| Host CUDA toolkit | irrelevant — the image brings its own |
| Host distro / glibc | irrelevant — the image brings its own userspace |
| CPU baseline | `x86-64-v3` — AVX2/FMA, i.e. Intel Haswell (2013) / AMD Zen and later |
| Python | 3.12, inside the image |

A `CUDA_VERSION=13.0.2` image is about 500 MB smaller (its CUDA libraries are
1000 MB against 1518 MB), but needs an **r580** driver and drops `sm_70`.

Concretely: this one CUDA 12.8 image runs unchanged on the tahiti runner
(CUDA 12.6) and on the oahu/samoa machines (CUDA 13.3). Preferring CUDA 12 here
despite the newer runners is what buys the wider driver floor and Volta.

If the host driver is older than the container's CUDA needs, the runscript falls
back to NVIDIA's bundled forward-compatibility `libcuda` (datacenter GPUs only)
and says so. Force it with `DARTS_CUDA_COMPAT=1`, disable with
`DARTS_CUDA_COMPAT=0`.

### Known limitation: Reaktoro

Models using the **Reaktoro** chemistry backend do not work in this image.
Reaktoro ships only through conda-forge, has no PyPI wheel, and the runtime
image deliberately has no conda. **IPhreeqc** chemistry does work —
`libIPhreeqc.so` is bundled into the wheel and `phreeqpy` comes from PyPI. For
Reaktoro, use a conda environment or the builder image.

---

## Building the runtime image

```bash
.cicd/build-linux/build_runtime_image.sh
```

Two phases:

1. compile a **portable** wheel inside the builder image — multi-architecture
   cubins plus a PTX fallback instead of CMake's `native`, and an explicit
   `-march` baseline instead of `-march=native`;
2. assemble the runtime image around that wheel.

Skip phase 1 with `--wheel` when a suitable wheel already exists (this is what
CI does with the `build-linux-tahiti-image-gpu` artifact):

```bash
.cicd/build-linux/build_runtime_image.sh --wheel dist/open_darts-*.whl
```

Useful options — `--help` lists them all:

| Option | Effect |
|---|---|
| `--cuda-version 13.0.2` | smaller image, needs r580+, no `sm_70` |
| `--cuda-arch 80` | single-architecture image, ~600 MB smaller, A100 only |
| `--cpu-arch native` | fastest host code, but the image stops being portable |
| `--no-cuda-compat` | drops NVIDIA's forward-compat `libcuda` (−307 MB) |
| `--extras test,viz` | adds vtk/pyvista (+~150 MB) |
| `--with-cudss` | adds the cuDSS direct solver |

> **Build on local disk.** `apptainer build` unpacks the base image with
> extended attributes, which NFS rejects (`lclearxattrs: permission denied`).
> The script defaults `APPTAINER_TMPDIR` to `${TMPDIR:-/var/tmp}`; override it
> with another local path if `/var/tmp` is small.

### Portability, concretely

The stock GPU build is not relocatable, for two independent reasons. Both are
now parameters rather than hardcoded:

* `CMAKE_CUDA_ARCHITECTURES` defaults to `native`, which emits SASS for the
  build host's GPU **and no PTX** — `cuobjdump --list-ptx` on a stock GPU build
  reports "No PTX file found". An image built on an A100 will therefore not
  start on an H100. `CUDA_ARCH` overrides it; the default list yields
  `sm_70 sm_80 sm_90 sm_120` cubins plus `compute_120` PTX, at a measured cost
  of 124 MB → 282 MB for `engines.so` (AMGX is statically linked into it, and
  grows the same way), or 407 MB for everything open-DARTS installs.
* GPU builds appended `-march=native`, baking the build host's CPU ISA into
  every object, so a container built on a newer CPU dies with `SIGILL` on an
  older one. The `CPU_ARCH` CMake variable overrides it — it still defaults to
  `native`, so nothing changes for local builds; `CPU_ARCH=off` omits `-march`.

Both are plumbed through `helper_scripts/build_darts_cmake.sh` as environment
variables, so they work for ordinary builds too:

```bash
CUDA_ARCH="80-real;90-real" CPU_ARCH=x86-64-v3 ./helper_scripts/build_install_darts_gpu.sh -c -p
```

### Where the size goes

Measured inside a default image (CUDA 12.8, four GPU architectures + PTX,
`--extras test`), which compresses to a **1.5 GB** SIF:

| Component | Uncompressed |
|---|---|
| `libcublasLt.so.12` | 717 MB |
| `libcusparse.so.12` | 369 MB |
| `libcusolver.so.11` | 230 MB |
| `libcublas.so.12` | 111 MB |
| `libnvJitLink.so.12` | 90 MB |
| `libcudart.so.12`, `libnvblas.so.12` | 2 MB |
| **CUDA total** | **1518 MB** |
| NVIDIA forward-compat `libcuda` | 193 MB (drop with `--no-cuda-compat`) |
| venv, of which open-DARTS binaries are 407 MB | 1436 MB |
| Rocky 8 + Python 3.12 | ~250 MB |

The same set on CUDA 13.0 is 1000 MB, the difference being almost entirely
cuBLASLt, cuSPARSE and cuSOLVER.

`libcublasLt` is the single biggest item and cannot be removed: nothing in
open-DARTS calls it directly, but `libcublas` has it as a hard `DT_NEEDED`.
NVIDIA's `nvprune` accepts only relocatable objects and archives, so the
per-architecture cubins inside the stock shared libraries cannot be trimmed.

NVIDIA splits headers and static archives into the `-devel` subpackages, so the
runtime RPMs bring almost no dead weight of their own; the `*.a` sweep in
`%post` is a guard in case that changes. Measured on CUDA 13.0, the trim takes
the toolkit from 1103 MB to 1000 MB, essentially all of it `libcusolverMg`.

The set of CUDA libraries is not guesswork — it is the `DT_NEEDED` closure of
the built `engines`, `linear_solvers` and AMGX objects, and `runtime-gpu-image.def`
re-verifies that closure with `ldd` during `%post`. A future commit that starts
using, say, cuFFT fails the image build instead of failing at a user's first run.

---

## Building the builder image

```bash
APPTAINER_TMPDIR=/var/tmp/ap apptainer build --fakeroot \
    open-darts-builder.sif .cicd/build-linux/builder-gpu-image.def
```

`--build-arg CUDA_VERSION=13.0.2` matches it to a runner with a different
toolkit; `--build-arg ENABLE_AGENT_TOOLS=1` adds the agent tooling.

Its `%test` section compiles and links a small CUDA program, which guards the
static-archive trim in `%post`: the CUDA devel image ships ~2.3 GB of static
archives and open-DARTS links exactly two of them (`libcudart_static.a` and
`libculibos.a`), so the rest is deleted.

---

## CI

| Job | Stage | What it does |
|---|---|---|
| `apptainer-builder-gpu-image` | `build_images` | builder SIF, content-hash cached under `/data/open-darts-apptainer-images` |
| `build-linux-tahiti-image-gpu` | `build` | compiles open-DARTS **inside the builder SIF** → wheel |
| `apptainer-runtime-gpu-image` | `build` | assembles the runtime SIF (`darts-gpu-*.sif`) around that wheel |
| `test-apptainer-runtime-gpu` | `test` | `apptainer test --nv`, then the whole suite **inside the runtime SIF** |
| `deploy-apptainer-runtime-gpu-image` | `deploy` | publishes `oras://$CI_REGISTRY_IMAGE/darts-gpu` from every `development` pipeline and every release tag |

The builder image compiles; the runtime image runs. The test job deliberately
uses the runtime image, so what CI exercises on every merge request is the
artifact users are handed — its venv, its trimmed CUDA set, its runscript and
its GPU self-test — rather than the build environment. There is no conda and no
`pip install` anywhere in the test path.

`apptainer-runtime-gpu-image` has two modes:

| Mode | When | What it does |
|---|---|---|
| `validation` (default) | merge requests, protected branches other than `development` | reuses the wheel from `build-linux-tahiti-image-gpu`. That wheel is a `native` build for the runner's own GPU, so the image is labelled `CUDA_ARCH: ci-validation-native` and takes ~8 minutes instead of a multi-architecture compile. |
| `portable` | `development` pipelines, release tags, `RUN_RUNTIME_IMAGE=1` | compiles the multi-architecture wheel first. This is the artifact that gets published. |

`deploy-apptainer-runtime-gpu-image` reads the `CUDA_ARCH` label off the image and refuses to
publish anything that was not built in portable mode, so a single-GPU
validation image cannot reach the registry by accident.

The builder image is keyed on a content hash of `builder-gpu-image.def`, the job
definitions and the build args, so an unchanged recipe is never rebuilt; force
it with `UPDATE_APPTAINER_IMAGE=1`. The runtime image also depends on the source
it wraps, so its key is the mode plus `CI_COMMIT_SHA` plus the recipe hash —
re-running a pipeline on the same commit reuses the image, a new commit
rebuilds. Force it with `UPDATE_RUNTIME_IMAGE=1`.

Both lanes write into the same directory on the runner
(`/data/open-darts-apptainer-images`) but use different prefixes,
`open-darts-*.sif` and `darts-gpu-*.sif`. Retention is one shared rule in
`.apptainer-image-store`, which both extend: keep the newest `MAX_IMAGE_NUM`
(5) images of the lane's own `IMAGE_PREFIX`, never touch the
`<prefix>-latest.sif` symlink or whatever it points at. Because the rule keys
off the prefix, neither lane can delete the other's images.


---

## Troubleshooting

**`no NVIDIA driver visible inside the container`** — `--nv` is missing, or the
host has no driver. `DARTS_ALLOW_NO_GPU=1` continues anyway on CPU engines.

**`ImportError`, or a version mismatch on packages you never installed** —
Apptainer bind-mounts `$HOME`, so `~/.local/lib/python3.12/site-packages` would
normally shadow the image. The image sets `PYTHONNOUSERSITE=1` to stop that; if
you override it, this comes back. `--no-home` is the blunt instrument.

**`fatal error: stddef.h: No such file or directory` from a compile inside the
builder image** — the host environment leaked in. Apptainer passes the caller's
variables into the container, and with a spack/lmod gcc module loaded outside,
`GCC_ROOT` points at a host prefix that the container's own gcc then uses to
locate its internal headers. The headers are present; gcc is looking in the
wrong place. `builder-gpu-image.def`'s `%environment` overrides `GCC_ROOT`, `CC`,
`CXX` and `CMAKE_PREFIX_PATH` to the image's own toolchain, and its `%test`
asserts the override held. `apptainer exec --cleanenv` is the general remedy,
and `DARTS_KEEP_HOST_TOOLCHAIN_ENV=1` opts out of the override.

**`lclearxattrs: permission denied` while building** — `APPTAINER_TMPDIR` is on
NFS. Point it at local disk.

**Editing an `%environment` section** — Apptainer collects the variables the
section *exports* and lays them over the inherited environment. An `unset`
there is silently ignored, so a host variable you want gone has to be
**overridden** with a sane value instead. Only `%runscript` can really unset
one, and only for `apptainer run`.

**Editing a `%post` section** — Apptainer's default `mount tmp = yes` bind-mounts
the host's `/tmp` *and* `/var/tmp` into `%post`, so `rm -rf /tmp/*` there deletes
the build machine's temp files rather than the image's; on a shared runner that
is everyone's, and it also wipes `APPTAINER_TMPDIR` out from under the build in
progress. `/root` and `$HOME` are container-local, so those are safe. Verify
with `cat /proc/mounts` inside a throwaway `%post` if in doubt.

**First GPU run is slow, later ones are not** — PTX JIT for an architecture the
image carries no cubin for. The result is cached in `~/.nv/ComputeCache`.
Rebuild with your own `--cuda-arch` to avoid it entirely.

**`cannot write to ...` from numba or matplotlib** — the SIF is read-only. The
image points `NUMBA_CACHE_DIR` and `MPLCONFIGDIR` at `$TMPDIR`; set `TMPDIR` to
something writable on your node if `/tmp` is not.
