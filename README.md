

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8046982.svg)](https://doi.org/10.5281/zenodo.8046982) [![Latest Release](https://gitlab.com/open-darts/open-darts/-/badges/release.svg)](https://gitlab.com/open-darts/open-darts/-/releases) [![pipeline status](https://gitlab.com/open-darts/open-darts/badges/development/pipeline.svg)](https://gitlab.com/open-darts/open-darts/-/commits/development) [![pypi](https://img.shields.io/pypi/v/open-darts.svg?colorB=blue)](https://pypi.python.org/project/open-darts/)
[![RSD](https://img.shields.io/badge/rsd-openDARTS-00a3e3.svg)](https://research-software-directory.org/software/opendarts)

# openDARTS

[openDARTS](https://darts.citg.tudelft.nl/) is a scalable parallel modeling framework and aims to accelerate the simulation performance while capturing multi-physics processes in geo-engineering fields such as hydrocarbon, geothermal, CO2 sequestration and hydrogen storage.

## Installation

openDARTS with direct linear solvers can be installed from PyPI:

```bash
pip install open-darts
```

Models that rely on PHREEQC/Reaktoro chemistry backends need the optional third-party stack. Activate the Conda environment you use for development, install Reaktoro via `conda install -c conda-forge reaktoro` (see the [official guide](https://reaktoro.org/installation/installation-using-conda.html)), and invoke `./helper_scripts/build_darts_cmake.sh -p` (or the `.bat` variant on Windows) to build the accompanying iPHREEQC libraries.

The recent version of openDARTS is available for Python 3.10 to 3.13 for x86_64 architecture both for Linux and Windows.

To build openDARTS please check the [instructions in our wiki](https://gitlab.com/open-darts/open-darts/-/wikis/Build-instructions).

The CUDA device code also builds as HIP for AMD GPUs on ROCm. The NVIDIA CUDA GPU build is unchanged.

```bash
export CMAKE_PREFIX_PATH=/opt/rocm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}
./helper_scripts/build_install_darts_gpu.sh --rocm
```

`CMAKE_PREFIX_PATH=/opt/rocm` is required on a clean ROCm install that does not put `/opt/rocm/bin` on `PATH`. Do not pin `CMAKE_HIP_ARCHITECTURES` in CMake; pass it at configure time if auto-detect is wrong. AMGX, cuDSS and cuSOLVER sparse QR stay NVIDIA-only; the AMD GPU default solver is `GPU_GMRES_CPR_AMG` (HYPRE AMG + device CPR) with hipSPARSE ILU(0) as the fallback.

## Tutorials

Check the [tutorial section in the documentation](https://open-darts.gitlab.io/open-darts/getting_started/tutorial.html) and Jupyter Notebooks with basic [Geothermal](https://gitlab.com/open-darts/darts-models/-/tree/main/teaching/EAGE?ref_type=heads) and [GCS](https://gitlab.com/open-darts/darts-models/-/tree/main/teaching/CCS_workshop?ref_type=heads) models.

Also to get started take a look at the different examples in [models](https://gitlab.com/open-darts/open-darts/-/tree/development/models?ref_type=heads).

More advanced examples of complex simulations with openDARTS can be found in [open-darts-models](https://gitlab.com/open-darts/open-darts-models).

## Documentation

For more information about how to get started visit the [documentation](https://open-darts.gitlab.io/open-darts/).

## License

Please refer to [LICENSE.md](LICENSE.md) for information about the licensing of openDARTS.

## Information

The [wiki](https://gitlab.com/open-darts/open-darts/-/wikis/home) contains information for developing cycle, in particular [Build instructions](https://gitlab.com/open-darts/open-darts/-/wikis/Build-instructions).

## How to cite

If you use open-DARTS in your research, we ask you to cite the following publication

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8046982.svg)](https://doi.org/10.5281/zenodo.8046982)

## Contribution

Check [how to contribute](https://gitlab.com/open-darts/open-darts/-/wikis/Contributing)
