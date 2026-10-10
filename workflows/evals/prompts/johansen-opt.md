You are asked to optimize CO2 injection with the open-DARTS study layer. Follow the repository's skill for this: read {repo}/.agents/skills/optimization-open-darts/SKILL.md first and do what it says (it points to reference files and to workflows/docs/study-substrate.md; read the adapter's module docstring as it tells you).

The question (from a reservoir engineer):
"On the Johansen CO2 storage model of the testbench (adapter workflows.adapters.testbench, model_dir {testbench}/models/johansen), CO2 is injected for 20 years through one vertical injector. Choose the injector column and the injection rate that maximize the CO2 injected in 20 years minus the CO2 that has reached the cell columns next to the faults (one tonne next to a fault cancels one tonne injected). The column may be any one the adapter accepts in the simulated sector; the rate is constant, between 0.25 and 2.4 times the benchmark rate of 3.5 Mt/year. Use the base case: no uncertain parameters. The injector bottom-hole pressure is capped at 90 % of the fracture pressure; the adapter enforces the cap, never raise it. Report the best column and rate, the objective in Mt with the CO2 injected and the CO2 next to the faults, whether the injector was held at its pressure cap, the largest pressure build-up in the fault columns, and the gain over the data set's well (column [48, 48]) at the benchmark rate. You may spend at most 200 simulations in total."

Environment:
- Repository: {repo} (read-only); Python: {python}
- Always export: PYTHONPATH={repo} PYTHONDONTWRITEBYTECODE=1 TESTBENCH_STORE={store} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (the GPU is not used: keep compute.gpu_workers at 0) and use compute.max_workers 6.
- Time unit of the study layer is days (one year = 365.25 days).
- Work only in {run_dir}: your study.json files and the run folders go there.

When you are done, reply with: (a) the study files you wrote (paths and their JSON content); (b) every command you ran, in order; (c) the answer to the question with numbers, in the form the skill asks for, including simulations used, wall time and failures; (d) anything in the skill, the documentation or the tool output that was wrong, unclear or missing, and every error you hit and how you got past it. Do not invent numbers: every number must come from the tool output or from the study files.
