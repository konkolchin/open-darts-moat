# Source this (do not execute) to make `conda` available in a macOS CI job shell.
# Reuses a runner-wide conda install when there is one; otherwise installs
# Miniforge once into MINIFORGE_DIR (default ~/miniforge3); later jobs on the
# same runner then take the first branch.

MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"

if [ -x "$MINIFORGE_DIR/bin/conda" ]; then
    source "$MINIFORGE_DIR/bin/activate"
elif command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
else
    curl -fsSL -o "${TMPDIR:-/tmp}/miniforge.sh" \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-$(uname -m).sh"
    bash "${TMPDIR:-/tmp}/miniforge.sh" -b -p "$MINIFORGE_DIR"
    source "$MINIFORGE_DIR/bin/activate"
fi
