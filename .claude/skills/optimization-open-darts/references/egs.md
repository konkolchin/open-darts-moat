# EGS doublets (`workflows.adapters.egs`)

Fervo-type multistage doublets of the fevro model, searched with the grid driver; the keys,
quantities and rules are those of the module docstring of `workflows/adapters/egs.py`.

## Keys

- `model.model_dir`: a fevro folder (in agent runs the path the prompt gives, or
  `$WORKFLOWS_MODELS/fevro`, which is expanded). `site`, `fluid` and the decisions with their
  defaults (the reference design) are in the docstring. A `site` dict for another site needs
  `well_depth`, `T_ref_C`, `T_grad`, `P_ref` and `inj_temp_C`; keys it leaves out keep the legacy
  Basel defaults of `input_data.get_input` (aperture 0.3 mm, for example), not those of
  `pannonian`: copy a card of `SITES`, change its values and move the wells with `depth`.
- Scenarios: `parameters: []` runs fracture realization `seed` 1; uncertain fractures draw `seed`
  (`IndexParam`, target `seed`) and `aper_scale`, `het`, `poor_prop` (`ScalarParam`).
- The adapter refuses the other fluid's rate key (water `rate` in L/s, CO2 `mass_rate` in kg/s): run
  each fluid as its own stage of one study folder (`"fluid": ["water"]` with `rate`, then `["co2"]`
  with `mass_rate`) with the same baseline, so the baseline runs once. Each run rewrites the
  summary: keep each printed one (a stage run again reprints it without simulating).
- Set `design.baseline` to the reference decisions with a candidate's keys and number literals
  (`{"fluid": "water", "depth": 4000, "n_stages": 60, "rate": 80}`) so that it shares its members:
  `{}` and `{"rate": 80}`, or `4000` and `4000.0`, are two realizations and two simulations. Within
  a fluid, keep the decision keys of its first stage: a key added later, even at its default,
  reruns every candidate.

## Objective, limits, compute

- `wells` `["DOUBLET"]` with the 14 `quantities` of the docstring and `report_times` (days) that
  end at 10957.5 (30 years), all fixed in the first stage: they enter `member_key` (a change reruns
  every member). `best.final` holds every quantity at the last report time and `lcoe` has no
  `details`: read `P1_MW`, `E_GWh`, `capex_meur` and `T_prod_C` there.
- `design.objective` `{"name": "lcoe"}` (European NOAK; `"market": "US"` for US costs; both LCOE
  quantities must be observed) is minimized; `best.mean` is the LCOE in EUR/MWh (`sense`: grid.md,
  Output).
- The simulator holds the injector at the site's cap (`inj_dp_max`, 150 bar at `pannonian`): a held
  design shows `rate_fraction` below 1 (lower end of `range`) and is feasible; count it as held
  (grid.md, Rules). A stricter declared limit is `DOUBLET:inj_dp_bar` with `max`.
- The model rules of the docstring refuse a candidate before simulation (`n_refused`, `refused`),
  and `estimate` refuses a quantity the adapter does not observe. A report time after 30 years or a CO2
  design whose producer wellhead falls below 10 bar (friction-choked) fails every attempt: 1 +
  `compute.retries` (`"retries": 1` limits that).
- Not computed by the adapter: slip or seismic indicators, a mesh refinement (H1 fixed) and cost
  parameters other than `market` (the basis is in the cost items of `geothermal-knowledge`); report
  them as not evaluated.
- A member (60 stages) takes about 2 min alone on one RTX 5090 (4.5 GiB of GPU memory), 4 min on 8
  CPU threads and up to 10 min on 3 to 4, and keeps about 20 MB (`estimate` assumes 3 MB). One
  member nearly fills the GPU: four under MPS (`workflows/docs/study-substrate.md`) took about 6.5
  min each, about 30 % more throughput. When the GPU also holds other jobs (a local LLM), keep
  `gpu_workers` at 1 and run one study at a time (two studies are two GPU members: out of memory).
  The MPS daemon serves every study on the GPU: never stop it (`nvidia-cuda-mps-control`).

## Example: another site

Candidates do not inherit the keys of `baseline`: keys fixed for the whole stage (`site`, `fluid`)
go into `decisions` as one-value lists, here a water screen at the `forge` card.

```json
{"name": "egs-forge", "workflow": "optimize", "seed_root": 7, "parameters": [],
 "model": {"model_dir": "$WORKFLOWS_MODELS/fevro", "adapter": "workflows.adapters.egs"},
 "observations": {"wells": ["DOUBLET"], "quantities": ["T_prod_C", "BHP_prod_bar", "BHP_inj_bar", "inj_dp_bar", "rate_fraction", "m_prod_kg_s", "P_thermal_MW", "P_net_MW", "lcoe_eur_mwh", "lcoe_us_eur_mwh", "P1_MW", "E_GWh", "capex_meur", "wellfield_meur"],
                  "report_times": [365.25, 730.5, 1095.75, 1461.0, 1826.25, 2191.5, 2556.75, 2922.0, 3287.25, 3652.5, 4017.75, 4383.0, 4748.25, 5113.5, 5478.75, 5844.0, 6209.25, 6574.5, 6939.75, 7305.0, 7670.25, 8035.5, 8400.75, 8766.0, 9131.25, 9496.5, 9861.75, 10227.0, 10592.25, 10957.5]},
 "design": {"driver": "grid", "objective": {"name": "lcoe"},
            "decisions": {"site": ["forge"], "fluid": ["water"], "depth": [2300, 2600], "n_stages": [40, 80], "rate": [60, 100]},
            "baseline": {"site": "forge", "fluid": "water", "depth": 2600, "n_stages": 60, "rate": 80}},
 "compute": {"max_workers": 4, "gpu_workers": 1, "threads_per_member": 3}}
```

`estimate` plans 9 simulations (8 candidates and the baseline), `run` simulates them (`n_attempts`;
`n_members` counts the distinct realizations, reused ones included). A one-at-a-time screen is one
run per decision in the same folder (that decision with several values, the others with one).
Figures need `--minimize`, which `plot_optimization.py` does not take from `sense`; a `map` of two
decisions overlaps candidates that differ in a third, the cheapest on top.

```bash
PYTHONPATH=<repo> <env>/bin/python <skill>/scripts/plot_optimization.py map runs/egs-forge --minimize \
  --x depth --y rate --label "objective=LCOE" --unit "objective=EUR/MWh" --unit "depth=m" --unit "rate=L/s"
```
