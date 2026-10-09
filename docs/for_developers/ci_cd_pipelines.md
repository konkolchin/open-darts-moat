# CI/CD pipelines

## Linux builder image

The Linux build jobs run in a Docker image defined in `.cicd/build-linux/Dockerfile`
(see [Build containers](../containers/docker.md#linux) for how to use it locally).

- `docker-image-builder` (`.cicd/jobs/build-images.yml`) builds the image with Kaniko and pushes it to
  `$CI_REGISTRY_IMAGE/linux-builder`. It hashes the Dockerfile, `Toolchain.cmake` and `build-images.yml`
  and skips the build if the tag `sha-<hash>` already exists. Set `UPDATE_DOCKER_IMAGE=1` to force a rebuild.
- The `latest` tag is moved only from protected branches and tags (push, web and scheduled pipelines). Merge
  request pipelines push the content-hash tag only. Other pipelines build without pushing.
- The job writes the tag it built (or found) to a dotenv artifact, which overrides `LINUX_BUILDER_IMAGE` in the
  `build-linux*` jobs, so a merge request that changes the Dockerfile is built on its own image. When
  `docker-image-builder` does not run or nothing could be pushed, the jobs use `${CI_REGISTRY_IMAGE}/linux-builder`
  (`latest`). A `LINUX_BUILDER_IMAGE` pipeline variable takes precedence over both. To check which image a pipeline
  used, compare the line `LINUX_BUILDER_IMAGE for downstream jobs => ...` in the `docker-image-builder` log with the
  image pulled by a build job.
- The GPU and Valgrind jobs run on Apptainer images defined in `.cicd/build-linux/singularity.def`.

## Windows builder image

The Windows build and test jobs run in a Docker image defined in `.cicd/build-windows/Dockerfile` (see [Build containers](../containers/docker.md#windows) for how to use it locally).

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
  over both, which allows pinning a specific tag. To check which image a pipeline used, compare the line
  `WINDOWS_BUILDER_IMAGE for downstream jobs => ...` in the `windows-image-builder` log with the image pulled by a
  build job.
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
