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

For how the image is built and selected in the CI/CD pipelines, see [CI/CD pipelines](../for_developers/ci_cd_pipelines.md).
