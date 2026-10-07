You are asked to run an ensemble and a parametric sensitivity study with the open-DARTS study layer. Follow the repository's skill for this: read {repo}/.agents/skills/ensemble-study-open-darts/SKILL.md first and do what it says (it points to reference files and to workflows/docs/study-substrate.md; read the adapter's module docstring as it tells you).

The question (from a geothermal engineer):
"For the geothermal doublet model models/GeoRising (adapter workflows.adapters.georising, model_dir {repo}/models/GeoRising): (1) The permeability is uncertain: use the supplied Egg permeability fields 1 to 100 as equally likely realizations (realization key `realization`). What are P10, P50 and P90 of the production temperature (well PRD, quantity BHT) after 10, 20 and 30 years, and of the injector pressure (well INJ, quantity BHP) after 30 years? (2) For the default permeability, how sensitive is the production temperature after 30 years to the circulation rate (4,000 to 10,000 m3/day) and to the re-injection temperature (290 to 320 K)? Use a screening design for (2). You may spend at most 180 simulations in total."

Environment:
- Repository: {repo} (read-only); Python: {python}
- Always export: PYTHONPATH={repo} PYTHONDONTWRITEBYTECODE=1 TESTBENCH_STORE={store} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (the GPU is not used: keep compute.gpu_workers at 0) and use compute.max_workers 6.
- Time unit of the study layer is days (one year = 365.25 days).
- Work only in {run_dir}: your study.json files and the run folders go there.

When you are done, reply with: (a) the study files you wrote (paths and their JSON content); (b) every command you ran, in order; (c) the answer to the two questions with numbers and intervals, in the form the skill's reporting reference asks for, including simulations used, wall time and failures; (d) anything in the skill, the documentation or the tool output that was wrong, unclear or missing, and every error you hit and how you got past it. Do not invent numbers: every number must come from the tool output or from analysis.json.
