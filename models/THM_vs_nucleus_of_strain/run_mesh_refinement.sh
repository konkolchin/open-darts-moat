#!/usr/bin/env bash
# Runs the mesh-refinement cases one after another, from this model folder:
#   3D: heter_k0_lc200_y250, homog_k0_lc200_y250 (200 m section, 250 m y layers over y 4 to 6 km, ~406 k cells,
#       ~31 GB each: the cases allow 90% of the available memory, see max_memory_fraction)
#   2D: homog_k0_2D_lc200, heter_k0_2D_lc200 (~17 k cells), homog_k0_2D_lc100, heter_k0_2D_lc100 (~66 k cells)
# Each case writes results/single_phase_thermal_doublet_<case>/run.log; a failed case does not stop the others.
# Compare the meshes afterwards with tools/mesh_refinement.py.
#
# Usage: ./run_mesh_refinement.sh [case ...]       (no arguments: all cases above, in that order)
# Environment: PYTHON (default: python), OMP_NUM_THREADS (default: 16)

set -u
cd "$(dirname "$(readlink -f "$0")")"

PYTHON=${PYTHON:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}

if [ $# -gt 0 ]; then
    cases=("$@")
else
    cases=(heter_k0_lc200_y250 homog_k0_lc200_y250
           homog_k0_2D_lc200 heter_k0_2D_lc200
           homog_k0_2D_lc100 heter_k0_2D_lc100)
fi

for case in "${cases[@]}"; do
    out=results/single_phase_thermal_doublet_${case}
    mkdir -p "$out"
    cmd=("$PYTHON" -c "from main import run; run(model_folder='$case', plot_vtk_timesteps=[0, -1])")
    echo "$(date '+%F %T') ${cmd[*]} > $out/run.log  (OMP_NUM_THREADS=$OMP_NUM_THREADS)"
    "${cmd[@]}" > "$out/run.log" 2>&1
    status=$?
    # main.run returns without running when the memory estimate is over the allowed share of the free memory
    if grep -q "is not run" "$out/run.log"; then
        echo "$(date '+%F %T') $case NOT RUN: $(grep 'is not run' "$out/run.log")"
    else
        echo "$(date '+%F %T') $case exit $status, $(grep 'Total elapsed:' "$out/run.log" | tail -1)"
    fi
done
