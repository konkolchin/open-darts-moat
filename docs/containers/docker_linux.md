# Linux build container

The Linux CI/CD jobs run in a Docker image based on Ubuntu 18.04 (for compatibility of the produced binaries with
older glibc versions). It is defined in `.cicd/build-linux/Dockerfile` and contains:

- GCC 13.3.0, compiled from source and installed into `/opt/gcc-13.3.0` (configured through `Toolchain.cmake`)
- CMake 3.29.3 in `/opt/cmake`
- Miniforge (conda-forge) in `/opt/conda`
- the `mold` linker, `ccache`, `valgrind`, `git` and `smbclient`

The same image can be used locally to reproduce a CI failure. For GPU builds a CUDA base image is used
instead (see the comment at the top of the Dockerfile).

## Run open-DARTS in the container locally

1. On a Windows host, start Docker Desktop with administrator privileges and switch to **Linux containers**
   (right-click the tray icon). On Linux, make sure the Docker daemon is running.
2. Build the image from the folder that contains the Dockerfile. Compiling GCC takes a long time.
   Add `--progress=plain --no-cache` to see the output of every command.

   ```bash
   cd .cicd/build-linux
   docker build -t ubuntu18gcc13 -f Dockerfile .
   ```

3. Start a container:

   ```bash
   docker run -it ubuntu18gcc13 bash
   ```

   Mount a folder (for example `-v "$PWD/results:/results"`) if you want to keep results after the container exits.

4. Inside the container, create and activate a conda environment, then download and build open-DARTS:

   ```bash
   source /opt/conda/bin/activate

   export CONDA_ENV=darts
   export PY_VER=3.11   # supported Python versions are listed in pyproject.toml

   conda create -n ${CONDA_ENV} python=${PY_VER} --yes
   conda activate ${CONDA_ENV}

   git clone --branch development --recursive https://gitlab.com/open-darts/open-darts.git
   cd open-darts
   helper_scripts/build_darts_cmake.sh -w -p -j 10
   ```

   `-w` builds the Python wheel, `-p` enables Phreeqc support, `-j` sets the number of build threads.

5. Install the wheel and run a model:

   ```bash
   pip install dist/open_darts-*.whl
   cd models/cpg_sloping_fault
   python main.py
   ```

## How the image is used by CI/CD

- `docker-image-builder` (`.cicd/jobs/build-images.yml`) builds the image with Kaniko and pushes it to
  `$CI_REGISTRY_IMAGE/linux-builder`. It hashes the Dockerfile, `Toolchain.cmake` and `build-images.yml`
  and skips the build if the tag `sha-<hash>` already exists. Set `UPDATE_DOCKER_IMAGE=1` to force a rebuild.
- The `latest` tag is moved only from protected branches and tags (push, web and scheduled pipelines). Merge
  request pipelines push the content-hash tag only. Other pipelines build without pushing.
- The job writes the tag it built (or found) to a dotenv artifact, which overrides `LINUX_BUILDER_IMAGE` in the
  `build-linux*` jobs, so a merge request that changes the Dockerfile is built on its own image. When
  `docker-image-builder` does not run or nothing could be pushed, the jobs use `${CI_REGISTRY_IMAGE}/linux-builder`
  (`latest`). A `LINUX_BUILDER_IMAGE` pipeline variable takes precedence over both.
- The GPU and Valgrind jobs run on Apptainer images defined in `.cicd/build-linux/singularity.def`.

## Troubleshooting

- **The build is killed or is very slow.** Increase the memory available to Docker (Docker Desktop settings on Windows).
- **A Dockerfile change is not picked up in CI.** Check the `docker-image-builder` log for the line
  `LINUX_BUILDER_IMAGE for downstream jobs => ...` and compare it with the image a build job pulled; if the pipeline
  source does not push images, the jobs fall back to `latest`.
