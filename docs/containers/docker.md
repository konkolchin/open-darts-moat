# Build containers

The CI/CD jobs build and test open-DARTS inside Docker images, one for Windows and one for Linux. The same images can
be used locally to reproduce a CI failure or to compile open-DARTS without installing a toolchain.

## Windows

The Windows CI/CD jobs run inside a Docker image instead of directly on the runner host. Each job gets a clean
file system and conda installation, so there are no stale environments or leftover outputs between jobs, and the
same image can be used locally to reproduce a CI failure.

The image is defined in `.cicd/build-windows/Dockerfile` and contains:

- Visual Studio 2022 Build Tools (MSVC, Windows SDK), with the MSVC environment set up by the image `ENTRYPOINT`
- CMake 3.29.3
- Miniforge (conda-forge) in `C:\conda`
- Git
- a headless Gmsh compiled from source (no GUI dependencies) in `C:\gmsh`, exposed to Python through `PYTHONPATH`

### Run open-DARTS in the container locally

1. Start Docker Desktop with administrator privileges (the icon appears in the system tray) and make sure it is
   switched to **Windows containers** (right-click the tray icon).
2. Open a command prompt (`cmd`) with administrator privileges.
3. Build the image from the repository root. The build compiles Gmsh and takes a long time.

   ```bat
   docker build -m 16g -t windows-builder -f .cicd\build-windows\Dockerfile .cicd\build-windows
   ```

   This is the same command the pipeline uses. To check the base image alone, run
   `docker run -it mcr.microsoft.com/windows/servercore:ltsc2022 cmd`.

4. Start a container with enough memory for the MSVC build. To leave it running but detach, press `Ctrl+P`, then `Ctrl+Q`.

   ```bat
   docker run -it -m 16g windows-builder cmd
   ```

   The MSVC environment is already loaded in this shell.

5. Inside the container, create and activate a conda environment, then build and install open-DARTS:

   ```bat
   call C:\conda\Scripts\activate.bat
   conda create -n darts python=3.11 --yes
   conda activate darts

   git clone --branch development --recursive https://gitlab.com/open-darts/open-darts.git
   cd open-darts
   helper_scripts\build_darts_cmake.bat -w -p -j 10
   pip install . --ignore-installed gmsh
   ```

   `pip install . --ignore-installed gmsh` installs open-DARTS while the headless Gmsh from the image stays ahead of
   the PyPI one on `PYTHONPATH`. Use `helper_scripts\install_darts.bat` instead if you want the default Gmsh from PyPI
   (it needs a desktop GUI stack and will not import in the container).

6. Run a model, or the whole test suite:

   ```bat
   cd models\cpg_sloping_fault
   python main.py
   cd ..\..

   cd models
   python run_test_suite2.py
   ```

### How the image is used by CI/CD

| Job | Defined in | Runner tag | Purpose |
|---|---|---|---|
| `windows-image-builder` | `.cicd/jobs/build-images.yml` | `windows-shell` | Builds and pushes `$CI_REGISTRY_IMAGE/windows-builder` |
| `build-windows`, `build-windows-BOS` | `.cicd/jobs/build-windows.yml` | `windows_docker` | Build the wheel inside the container |
| `test-windows`, `test-windows-BOS` | `.cicd/jobs/test-windows.yml` | `windows_docker` | Install the wheel and run the model tests inside the container |

The `-BOS` jobs build and test the proprietary BOS solvers and run only when `RUN_BOS_JOBS=1`.

- **Image build.** Kaniko cannot produce Windows images, so `windows-image-builder` runs on a host with a Docker
  daemon and uses `docker build` (script: `helper_scripts/build_windows_image.ps1`). It hashes the files listed in `DOCKER_HASH_FILES` (the Dockerfile and
  `build-images.yml`) together with the Python build argument, and skips the build if the tag `sha-<hash>` is
  already in the registry. Set `UPDATE_DOCKER_IMAGE=1` to force a rebuild. The `latest` tag is only moved on
  protected branches. Images are pushed only from `push`, `web`, `schedule` and merge request pipelines, since
  trigger and API pipelines may not have registry write access.
- **Image selection.** The job writes the `sha-<hash>` image it built (or found in the registry) to a dotenv
  artifact, which overrides `WINDOWS_BUILDER_IMAGE` in the build and test jobs. A merge request that changes the
  Dockerfile is therefore tested on its own image. When `windows-image-builder` does not run, the jobs use the default
  `.../windows-builder:latest` from `.gitlab-ci.yml`. A `WINDOWS_BUILDER_IMAGE` pipeline variable takes precedence
  over both, which allows pinning a specific tag.
- **MSVC environment.** The job shell is started by the docker-windows executor and does not reliably inherit
  the MSVC environment set up by the image `ENTRYPOINT`, so the jobs call `helper_scripts\build_vars.ps1` to import it. It lives in the repository rather than in the
  image, so editing it does not change the image hash and force a full rebuild.
- **Python version.** Each job creates its own conda environment from `PY_VER`; the Python used inside the image
  (`GMSH_PY_VER`) only serves to build Gmsh. Right after activating the environment, the jobs check that the
  interpreter version equals `PY_VER`.

### Runner requirements (tag `windows_docker`)

- GitLab Runner with `executor = "docker-windows"`.
- **`shell = "powershell"`** in the runner's `config.toml`. The job scripts are PowerShell. If the shell is not set and
  `pwsh` (PowerShell 7) is not in the image, the runner falls back to `cmd`; the script then fails line by line and
  jobs continue with the wrong Python, which shows up as `CONDA_PREFIX is empty` or pip errors for
  `open-darts-flash`.
- The Docker daemon is in Windows-container mode, and the host OS build matches the image base
  (`mcr.microsoft.com/windows/servercore:ltsc2022`), otherwise the container does not start.
- Enough memory per container for the MSVC build, for example:

  ```toml
  [runners.docker]
    image = "mcr.microsoft.com/windows/servercore:ltsc2022"
    memory = "16g"
    cpus = "8"
  ```

- Registry credentials, so that the image can be pulled: either `docker login` on the host, or `DOCKER_AUTH_CONFIG`
  as a CI variable.
- The `windows-image-builder` job needs a runner with the `windows-shell` tag (a shell executor on a host with Docker).
  `docker login` there prints a warning that the password is stored unencrypted; it is harmless because the
  job token is short-lived and the job runs `docker logout` afterwards.

### Troubleshooting

- **Job uses Python 3.14 or a different version than `PY_VER`.** The conda environment was not activated. Check the
  runner shell (see above) and the `python ... sys.executable` line printed in the job log.
- **`docker build` runs out of memory.** Increase `-m` (the pipeline uses `DOCKER_BUILD_MEMORY`) or the Docker Desktop memory limit.
- **Jobs do not use the image built in the merge request.** Check the `windows-image-builder` log for the line
  `WINDOWS_BUILDER_IMAGE for downstream jobs => ...`; if the pipeline source does not push images, the jobs fall back
  to `latest`. A `WINDOWS_BUILDER_IMAGE` pipeline variable overrides the dotenv value.

## Linux

The Linux CI/CD jobs run in a Docker image based on Ubuntu 18.04 (for compatibility of the produced binaries with
older glibc versions). It is defined in `.cicd/build-linux/Dockerfile` and contains:

- GCC 13.3.0, compiled from source and installed into `/opt/gcc-13.3.0` (configured through `Toolchain.cmake`)
- CMake 3.29.3 in `/opt/cmake`
- Miniforge (conda-forge) in `/opt/conda`
- the `mold` linker, `ccache`, `valgrind`, `git` and `smbclient`

The same image can be used locally to reproduce a CI failure. For GPU builds a CUDA base image is used
instead (see the comment at the top of the Dockerfile).

### Run open-DARTS in the container locally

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
