# CI/CD pipelines

## Linux builder image

The Linux build jobs run in a Docker image defined in `.cicd/build-linux/Dockerfile`
(see [Linux build container](../containers/docker_linux.md) for how to use it locally).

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
