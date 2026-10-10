# Drivers — status and protocol

| Driver | Status | Protocol |
|---|---|---|
| `grid` | implemented (`references/grid.md`) | every combination of listed decision values on common scenarios; coarse grid, then a finer one around the best; constraints and `feasible_share` |
| `exhaustive` (cell placement) | implemented (`references/well-placement.md`) | every feasible cell of the Brugge proxy, or a seeded subset |
| Robust objective | implemented in `grid` as the mean over scenarios, with P10/P90 and the paired margin to the runner-up | CVaR at 0.2 of the lower tail not implemented |
| Rate, BHP and schedule controls | discrete levels through `grid` (realization keys of the adapter) | finite differences or CMA-ES over continuous controls not implemented |
| Adjoint controls (T, WI) | spike only (see history-matching `adjoint-hm.md`) | gradient check angle < 5°, line search 10–45 forwards, journal every forward |
| GBT surrogate (XGBoost/CatBoost) | not implemented; deps listed in `workflows/requirements.txt` | database from an ensemble study (≤ 300 points), hold-out R² reported, expected-improvement proposals, every proposal re-simulated |
| Gas-EOR composition | not implemented | simplex transform of injected composition; gas utilization as secondary objective |

Do not present a driver marked "not implemented" as available; offer a grid over discrete levels,
an ensemble-based screening, or a documented plan with its simulation count.
