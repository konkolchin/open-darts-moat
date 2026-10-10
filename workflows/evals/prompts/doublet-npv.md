You are asked to optimize a geothermal doublet with the open-DARTS study layer. Follow the repository's skill for this: read {repo}/.agents/skills/optimization-open-darts/SKILL.md first and do what it says (it points to reference files and to workflows/docs/study-substrate.md; read the adapter's module docstring as it tells you).

The question (from a geothermal engineer):
"For the geothermal doublet model models/GeoRising (adapter workflows.adapters.georising, model_dir {repo}/models/GeoRising): which well spacing (600 to 1,200 m) and which azimuth of the injector-producer line against the channels (0 to 180 degrees; 0 is along the channels) give the highest expected net present value of the produced heat over 30 years? The permeability is uncertain: the supplied Egg permeability fields 1 to 100 are equally likely realizations. Use the adapter's heat NPV with its default economic parameters (Willems et al. 2017), the default rate and re-injection temperature. Report the best spacing and azimuth with their expected NPV and its uncertainty, how much better they are than the current design (960 m along the channels) and than the runner-up, and the lifetime and the injector pressure of the best design. You may spend at most 300 simulations in total."

Environment:
- Repository: {repo} (read-only); Python: {python}
- Always export: PYTHONPATH={repo} PYTHONDONTWRITEBYTECODE=1 TESTBENCH_STORE={store} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (the GPU is not used: keep compute.gpu_workers at 0) and use compute.max_workers 6.
- Time unit of the study layer is days (one year = 365.25 days).
- Work only in {run_dir}: your study.json files and the run folders go there.

When you are done, reply with: (a) the study files you wrote (paths and their JSON content); (b) every command you ran, in order; (c) the answer to the question with numbers and their uncertainty, in the form the skill asks for, including simulations used, wall time and failures; (d) anything in the skill, the documentation or the tool output that was wrong, unclear or missing, and every error you hit and how you got past it. Do not invent numbers: every number must come from the tool output or from the study files.
