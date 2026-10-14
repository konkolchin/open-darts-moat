# Build containers

The CI/CD jobs build and test open-DARTS inside Docker images, one for Windows and one for Linux. The same images can
be used locally to reproduce a CI failure or to compile open-DARTS without installing a toolchain.

## Docker on a Windows host

Prerequisites: Docker Desktop installed; for Windows containers the Windows features "Containers" and "Hyper-V" enabled;
for Linux containers the WSL 2 backend of Docker Desktop.

To run either image on a Windows machine:

1. Start the **Docker Desktop** application first, with administrator privileges. Wait until its icon in the system
   tray shows that the engine is running.
2. Open the shell you will use (`cmd` or PowerShell) with **administrator privileges**. Without them `docker` commands
   may fail with "Access is denied" on the Docker named pipe. Membership of the `docker-users` Windows group
   (followed by signing out and in) may be enough instead.
3. Select the container type: right-click the Docker Desktop icon in the system tray and choose
   **Switch to Windows containers...** or **Switch to Linux containers...**. Only one type is active at a time: the
   Windows image needs Windows containers, the Linux image needs Linux containers, so switch whenever you change
   from one to the other.

Windows containers and the host OS version: the Windows image is based on `windows/servercore:ltsc2022` (build 20348).
On Windows 10/11, Docker runs Windows containers with Hyper-V isolation by default, so the host build does not have to
match (the Hyper-V Windows feature must be enabled). On Windows Server the default is process isolation, which needs
the same build as the image; on another build add `--isolation=hyperv` to `docker build` and `docker run`. The same
applies to the CI runner host.

On a Linux host only the Docker daemon needs to be running.

## Windows

The Windows CI/CD jobs run inside a Docker image instead of directly on the runner host. Each job gets a clean
file system and conda installation, so there are no stale environments or leftover outputs between jobs, and the
same image can be used locally to reproduce a CI failure.

The image is defined in `.cicd/build-windows/Dockerfile` and contains:

- Visual Studio 2022 Build Tools (MSVC, Windows SDK), with the MSVC environment set up by the image `ENTRYPOINT`
- CMake 3.29.3
- Miniforge (conda-forge) in `C:\conda`
- Git
- a headless Gmsh compiled from source (no GUI dependencies) in `C:\gmsh`, exposed to Python through `PYTHONPATH`.
  It is the same release that Linux gets from PyPI according to the requirement in `pyproject.toml`; a manual
  `docker build` uses the tag in the `GMSH_REF` argument of the Dockerfile (`--build-arg GMSH_REF=<tag>` overrides it)

### Run open-DARTS in the container locally

1. Prepare Docker as described in [Docker on a Windows host](#docker-on-a-windows-host) and switch it to
   **Windows containers**. Use a command prompt (`cmd`) with administrator privileges.
2. Build the image from the repository root. The build compiles Gmsh and takes a long time.

   ```bat
   docker build -m 16g -t windows-builder -f .cicd\build-windows\Dockerfile .cicd\build-windows
   ```

   To check the base image alone, run `docker run -it mcr.microsoft.com/windows/servercore:ltsc2022 cmd`.

3. Start a container with enough memory for the MSVC build. To leave it running but detach, press `Ctrl+P`, then `Ctrl+Q`.

   ```bat
   docker run -it -m 16g windows-builder cmd
   ```

   The MSVC environment is already loaded in this shell. Files created in the container are lost when it is removed:
   add `-v <host folder>:C:\results` to `docker run` to keep results on the host.

4. Inside the container, create and activate a conda environment, then build and install open-DARTS:

   ```bat
   call C:\conda\Scripts\activate.bat
   conda create -n darts python=3.11 --yes
   conda activate darts

   git clone --branch development --recursive https://gitlab.com/open-darts/open-darts.git
   cd open-darts
   helper_scripts\build_darts_cmake.bat -w -p -t -j 10
   ```

   `-w` builds the Python wheel and installs open-DARTS from it into the active conda environment, `-p` enables
   Phreeqc support, `-t` runs the solver tests and installs the `test` extra (pytest), `-j` sets the number of build
   threads.

   The headless Gmsh from the image (see above) is on `PYTHONPATH`, so it is the one that gets imported, and pip counts
   it as the installed Gmsh instead of installing the PyPI one. Do not add `--upgrade` when you install open-DARTS with
   pip in the container: pip would then try to replace that Gmsh and fail, because the image's Gmsh has no RECORD file.
   A custom Gmsh is only needed in the container. On a regular machine outside the container the Gmsh from PyPI imports
   fine, and `helper_scripts\install_darts.bat` (which installs the default Gmsh) can be used to install open-DARTS.

5. Run a model, or the whole test suite:

   ```bat
   cd models\cpg_sloping_fault
   python main.py
   cd ..\..

   cd models
   python run_test_suite2.py
   ```

   To build another version of open-DARTS, replace `development` in the `git clone` command with your branch name, or
   mount your working copy into the container (`-v <path to open-darts>:C:\open-darts`) and build from there.

The jobs, the image build, the image selection and the requirements for the runner are described in [CI/CD pipelines](../for_developers/ci_cd_pipelines.md#windows-builder-image).

## Linux

The Linux CI/CD jobs run in a Docker image based on Ubuntu 18.04 (for compatibility of the produced binaries with
older glibc versions). It is defined in `.cicd/build-linux/Dockerfile` and contains:

- GCC 13.3.0, compiled from source and installed into `/opt/gcc-13.3.0` (configured through `Toolchain.cmake`)
- CMake 3.29.3 in `/opt/cmake`
- Miniforge (conda-forge) in `/opt/conda`
- the `mold` linker, `ccache`, `valgrind`, `git` and `smbclient`

The same image can be used locally to reproduce a CI failure. To build a GPU-capable image, change the base image
as described in the comment at the top of the Dockerfile; the GPU jobs in CI run on Apptainer images
(`.cicd/build-linux/singularity.def`).

### Run open-DARTS in the container locally

1. On a Windows host, prepare Docker as described in [Docker on a Windows host](#docker-on-a-windows-host) and switch it
   to **Linux containers**. On a Linux host, make sure the Docker daemon is running.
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
   helper_scripts/build_darts_cmake.sh -w -p -t -j 10
   ```

   `-w` builds the Python wheel, `-p` enables Phreeqc support, `-t` runs the solver tests and installs the `test`
   extra (pytest), `-j` sets the number of build threads. The script also installs open-DARTS into the active conda
   environment.

5. Run a model:

   ```bash
   cd models/cpg_sloping_fault
   python main.py
   ```

   To build another version of open-DARTS, replace `development` in the `git clone` command with your branch name, or
   mount your working copy into the container (`-v "$PWD/open-darts:/open-darts"`) and build from there.

For how the image is built and selected in the CI/CD pipelines, see [CI/CD pipelines](../for_developers/ci_cd_pipelines.md).
