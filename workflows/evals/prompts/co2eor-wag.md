You are asked to optimize a CO2-EOR operation with the open-DARTS study layer. Follow the repository's skill for this: read {repo}/.agents/skills/optimization-open-darts/SKILL.md first and do what it says (it points to reference files and to workflows/docs/study-substrate.md; read the adapter's module docstring as it tells you).

The question (from a reservoir engineer):
"On the CO2-WAG bed of the testbench (the UNISIM-I-D geology with a CO2-WAG fluid; adapter workflows.adapters.testbench, model_dir {testbench}/models/unisim, its deterministic image), the two down-dip wells inject water and CO2 alternately and the two crest wells produce. Over 4 years (1,461 days) from the initial state, choose the WAG ratio (water time over CO2 time, 0 to 2), the cycle length (91 to 365 days) and the producer bottom-hole pressure (186.3 to 280 bar) that maximize the CO2 stored (injected minus produced) after 4 years, while no producer exceeds 2,000 m3/day of liquid, as quarterly averages. The injectors stay at their pressure cap of 343.2 bar; never raise it. Report the best settings with the CO2 stored, injected and produced, the CO2 sweep efficiency of the reservoir and of the oil zone, the storage efficiency, the oil produced and the largest producer liquid rate, and compare them with the current plan (yearly cycles, ratio 1, producers at 186.3 bar). You may spend at most 40 simulations in total; one simulation takes 2 to 5 minutes."

Environment:
- Repository: {repo} (read-only); Python: {python}
- Always export: PYTHONPATH={repo} PYTHONDONTWRITEBYTECODE=1 TESTBENCH_STORE={store} CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 (the GPU is not used: keep compute.gpu_workers at 0) and use compute.max_workers 6.
- Time unit of the study layer is days (one year = 365.25 days).
- Work only in {run_dir}: your study.json files and the run folders go there.

When you are done, reply with: (a) the study files you wrote (paths and their JSON content); (b) every command you ran, in order; (c) the answer to the question with numbers, in the form the skill asks for, including simulations used, wall time and failures; (d) anything in the skill, the documentation or the tool output that was wrong, unclear or missing, and every error you hit and how you got past it. Do not invent numbers: every number must come from the tool output or from the study files.
