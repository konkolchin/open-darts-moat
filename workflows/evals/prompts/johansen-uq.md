You are asked to run an uncertainty-quantification and sensitivity study with the open-DARTS study layer. Follow the repository's skill for this: read {repo}/.agents/skills/ensemble-study-open-darts/SKILL.md first and do what it says (it points to reference files and to workflows/docs/study-substrate.md; read the adapter's module docstring as it tells you).

The question (from a reservoir engineer):
"On the Johansen CO2 storage model of the testbench (adapter workflows.adapters.testbench, model_dir {testbench}/models/johansen), CO2 is injected for 20 years. Three inputs are uncertain: the fault transmissibility multiplier (0.001 to 1, log-uniform), the pore-volume multiplier of the boundary (30 to 1000, log-uniform) and a permeability multiplier (0.5 to 3.2, log-uniform). (1) What are P10, P50 and P90 of the injector bottom-hole pressure and of the plume area after 20 years? (2) Which of the three inputs matter most for the bottom-hole pressure? Use a screening design for (2). You may spend at most 150 simulations in total."

Environment:
- Repository: {repo} (read-only); Python: {python}
- Always export: PYTHONPATH={repo} PYTHONDONTWRITEBYTECODE=1 TESTBENCH_STORE={store} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (the GPU is not used: keep compute.gpu_workers at 0) and use compute.max_workers 6.
- Work only in {run_dir}: your study.json files and the run folders go there.

When you are done, reply with: (a) the study files you wrote (paths and their JSON content); (b) every command you ran, in order; (c) the answer to the two questions with numbers and intervals, in the form the skill's reporting reference asks for, including simulations used, wall time and failures; (d) anything in the skill, the documentation or the tool output that was wrong, unclear or missing, and every error you hit and how you got past it. Do not invent numbers: every number must come from the tool output or from analysis.json.
