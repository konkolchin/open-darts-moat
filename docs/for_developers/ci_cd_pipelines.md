# CI/CD pipelines

## When the builder images are rebuilt

Both builder images (Linux: `docker-image-builder`, Windows: `windows-image-builder`, both in
`.cicd/jobs/build-images.yml`) are rebuilt by content, not by schedule.

**What triggers a rebuild.** Each image gets the tag `sha-<hash>`, where the hash covers

| Image | Files in the hash |
|---|---|
| Linux | `.cicd/build-linux/Dockerfile`, `.cicd/build-linux/Toolchain.cmake`, `.cicd/jobs/build-images.yml` |
| Windows | `.cicd/build-windows/Dockerfile`, `.cicd/jobs/build-images.yml`, the Python build argument `GMSH_PY_VER` and the resolved Gmsh git tag (see below) |

If a tag with this hash is already in the registry, the build is skipped. Otherwise the image is built, so editing any
of the files above is what updates an image. `UPDATE_DOCKER_IMAGE=1` (a variable of a manual or scheduled pipeline)
rebuilds the image regardless.

- `build-images.yml` is hashed as a whole, so **any edit of this file rebuilds both images**, also an edit of an
  unrelated job in it. A Windows rebuild takes hours (the job timeout is 6 hours).
- These do **not** trigger a rebuild: changes to `helper_scripts/*.ps1` and other scripts (jobs read them from the
  repository), and new versions of the base images (`ubuntu:18.04`, `servercore:ltsc2022`). The Linux Dockerfile
  also installs the latest Miniforge and the current apt packages, so an image rebuilt later can differ from the
  previous one even for the same Dockerfile. Nothing rebuilds the images on a schedule; use a scheduled pipeline with
  `UPDATE_DOCKER_IMAGE=1` if periodic refreshes are wanted.
- Pinned downloads (CMake, Miniforge and Git on Windows; GCC, CMake and `mold` on Linux) change only when the
  Dockerfile is edited. When a Windows version is bumped, update its SHA256 in the Dockerfile as well.

**Which pipelines run the image builders.** Pipelines on protected branches, merge request pipelines, pipelines on
`main` or a release tag, and any pipeline with `TEST_CUSTOM_BRANCH=1`, `TEST_ALL_PYTHONS=1` or
`UPDATE_DOCKER_IMAGE=1`.

**Which image the jobs use.**
- Linux: the jobs always use `latest`. A merge request that changes one of the hashed files builds the new image
  without pushing it (to validate the Dockerfile), so its jobs still run on the previous `latest`; the change takes
  effect after the merge, when the pipeline on `development` builds the image and pushes it as `latest`.
- Windows: in a merge request pipeline that changes one of the hashed files, the image is built and the `sha-<hash>`
  tag is pushed, and the build and test jobs of that pipeline are meant to use it (see the image selection notes in
  the Windows section). After the merge, the pipeline on `development` finds that tag in the registry and adds the
  `latest` tag to it without rebuilding.
- `latest` moves only in pipelines on `development` and on the default branch (`main`): push pipelines after a merge,
  and web or scheduled pipelines there. Pipelines on other branches, protected or not, merge request pipelines and
  release-tag pipelines do not move it.

**Updating an image on purpose.** Edit the Dockerfile and open a merge request. For Windows, check in the pipeline log
that the image builder printed the new `sha-<hash>` and which image the build jobs pulled. `latest` is published after
the merge. Every Windows Dockerfile change leaves a `sha-` tag from the merge request in the container registry, and
every merge leaves one for each image, so old tags need a cleanup policy (Settings > Packages and registries >
Container registry cleanup policies).

## Linux builder image

The Linux build jobs run in a Docker image defined in `.cicd/build-linux/Dockerfile`
(see [Build containers](../containers/docker.md#linux) for how to use it locally).

- `docker-image-builder` (`.cicd/jobs/build-images.yml`) builds the image with Kaniko and pushes it to
  `$CI_REGISTRY_IMAGE/linux-builder`. It hashes the Dockerfile, `Toolchain.cmake` and `build-images.yml`
  and skips the build if the tag `sha-<hash>` already exists. Set `UPDATE_DOCKER_IMAGE=1` to force a rebuild.
- The image is pushed only from `development`, the default branch and release tags, in push, web and scheduled
  pipelines: as `sha-<hash>` and `latest` from the branches, as `sha-<hash>` and the git tag from release tags. Trigger,
  API and cross-project pipelines may have no registry write access. All other pipelines, including merge requests and
  other protected branches, build without pushing, which validates a Dockerfile change before it is merged; pushing
  from them would make the pipeline after the merge skip the build and leave `latest` on the previous image.
- The jobs that extend `.build-linux` (`build-linux`, `build-linux-BOS` and the Valgrind job) use
  `${CI_REGISTRY_IMAGE}/linux-builder`, i.e. `latest`.
- The test jobs use the `python:<version>` images. The GPU jobs run on Apptainer images defined in
  `.cicd/build-linux/singularity.def`.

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
  already in the registry. Set `UPDATE_DOCKER_IMAGE=1` to force a rebuild. `latest` is only published from
  `development` and the default branch, and the git tag only from release-tag pipelines; merge request pipelines
  publish neither. If the `sha-<hash>` image already exists, for example because the merge request pipeline pushed it,
  the pipeline on `development` does not rebuild it but adds the missing tags to the existing image (`docker pull`,
  `tag`, `push`). Images are pushed only from `push`, `web`, `schedule` and merge request pipelines, since
  trigger and API pipelines may not have registry write access.
- **Image selection.** The job writes the `sha-<hash>` image it built (or found in the registry) to a dotenv
  artifact, which overrides `WINDOWS_BUILDER_IMAGE` in the build and test jobs. A merge request that changes the
  Dockerfile is therefore tested on its own image. When `windows-image-builder` does not run, the jobs use the default
  `.../windows-builder:latest` from `.gitlab-ci.yml`. A `WINDOWS_BUILDER_IMAGE` pipeline variable takes precedence
  over both, which allows pinning a specific tag. To check which image a pipeline used, compare the line
  `WINDOWS_BUILDER_IMAGE for downstream jobs => ...` in the `windows-image-builder` log with the image pulled by a
  build job.
- **MSVC environment and job result.** The image `ENTRYPOINT` is `cmd /c vcvars64.bat && <command>`: it loads the
  MSVC environment and then starts the container command, which in a CI job is the job shell. The shell inherits the
  environment, and its exit code becomes the exit code of the container, which is the result of the job. The build
  jobs also call `helper_scripts\build_vars.ps1`, which imports the same environment explicitly and stops the job if
  the Build Tools are not found. The script lives in the repository rather than in the image, so editing it does not
  change the image hash and force a full rebuild.
- **Gmsh version.** Linux and local installs get Gmsh from PyPI, limited by the requirement in `pyproject.toml`
  (currently `gmsh<=4.13`). The image compiles Gmsh from source, so `helper_scripts/build_windows_image.ps1` looks up
  the newest PyPI release that satisfies that requirement (4.13.0), checks that the matching git tag
  (`gmsh_4_13_0`) exists in the Gmsh repository, and passes it to the Dockerfile as `GMSH_REF`. All platforms therefore run the
  same Gmsh release, and the image is rebuilt when the requirement or the PyPI release changes. Set the variable
  `GMSH_REF` (a Gmsh branch, tag or commit) in a pipeline to build something else, for example to try a newer release.
  The host of `windows-image-builder` needs access to `pypi.org` and `gitlab.onelab.info`.
- **Python version.** Each job creates its own conda environment from `PY_VER`; the Python used inside the image
  (`GMSH_PY_VER`) only serves to build Gmsh. Right after activating the environment, the jobs check that the
  interpreter version equals `PY_VER`.

### Runner requirements (tag `windows_docker`)

- GitLab Runner with `executor = "docker-windows"`.
- **`shell = "powershell"`** in the runner's `config.toml`. The job scripts are Windows PowerShell scripts, and the
  image has no `pwsh` (PowerShell 7). If the runner uses `pwsh`, for example because `shell` is not set, every job
  fails at once with exit code 9009 (`'pwsh' is not recognized as an internal or external command`).
- The Docker daemon is in Windows-container mode, and the host OS build matches the image base
  (`mcr.microsoft.com/windows/servercore:ltsc2022`), otherwise the container does not start.
- Enough memory per container for the MSVC build, for example:

  ```toml
  [runners.docker]
    image = "mcr.microsoft.com/windows/servercore:ltsc2022"
    memory = "16g"
    cpus = "8"
  ```

- The `windows-image-builder` job needs a runner with the `windows-shell` tag (a shell executor on a host with Docker).
  `docker login` there prints a warning that the password is stored unencrypted; it is harmless because the
  job token is short-lived and the job runs `docker logout` afterwards.
