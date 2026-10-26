# Observations and the reported gates

`observations` in the spec: `wells`, `quantities` (`oil_rate`, `wat_rate`, `gas_rate`, `bhp`,
`bht`, and what the adapter's docstring lists), `report_times` in days, `held_out_fraction`, the
noise `sigma_abs` (one number, or a mapping per quantity or per series, the series' own value
first: `{"bhp": 0.25, "INJ:bhp": 1.0, "sg": 0.05}`; every observed series needs one, other keys
are refused),
`sigma_rel`, `sigma_floor`, and `maps`:
`{"SEIS:dip_rel": {"sigma_abs": 0.005, "noise_range_m": 2600}}`, one vector per map time from an
adapter that returns maps (`seismic-monitoring-clrm`); `map_times` (days, an increasing subset
of `report_times`; default every report time) are the vintages, so the well series can be as dense
as `data-assimilation-knowledge` asks while the maps are taken at the surveys. The held-out split
is by report time, so a vintage after the last assimilated report time is held out. Values are
the adapter's `observe` rows at the report times in the simulator's sign convention (production
rates are negative on the Brugge proxy); the truth and the ensemble use the same convention, so no
sign handling is needed in the spec.
Noise per entry: `max(sigma_abs, sigma_rel·|d|, sigma_floor)` for well series (the series' or
else the quantity's `sigma_abs`), the map's `sigma_abs` for its elements.

`noise_range_m` is the practical range r of the error correlation between the elements of one
vintage of a map quantity: 0.95·exp(-3d²/r²) (0.05 of that share at r) plus an independent 5 %
per element (`esmda.MAP_NUGGET`, which keeps the covariance well conditioned at long ranges);
without it the map errors are independent. `truth` draws the truth's noise with it and records
the error model (`map_errors`) and the source fingerprint (`sources`) in `truth.json`; `run`
whitens the map data with its own spec's value and refuses a truth whose map errors or sources
differ from its own: draw the truth again. A truth of an earlier error model has a `truth.json`
without `map_errors`, and `run` refuses it; tell such folders by that, not by their date. Before
15 October 2026 the code read `noise_range_m` as the length scale L of exp(-d²/L²), a practical
range of about 1.73 L, without the independent share: a truth made then with 1500 m has the noise
correlation of 2600 m in these units, and its `esmda_summary.json` (no `map_errors` key) comes
from an update with independent map errors. On 15 October 2026, before `MAP_NUGGET`, truths and
updates used the practical range without the independent share: their summaries have
`gates_version` 0.2.0 and `map_errors`, and no `dof_signal` in `prior_information`.

Gates (`workflows/gates.py`, version in `gates_version`; per step in `esmda_summary.json`, step 0
being the prior; `nd_train`, `nd_held_out`, `nd_maps`, `nd_plume_train` and `nd_plume_held_out`
count the data). The summary flags one of them, `final_chi2_in_band`: `chi2_train` of the last
step inside the fixed band [0.5, 2]; the others are numbers without a flag, judged against the
gates of `data-assimilation-knowledge` (a rising parameter error of a twin is not flagged).

| Key | What the tool computes | Gate of `data-assimilation-knowledge` |
|---|---|---|
| `chi2_train` | mean over members of the reduced chi² on all training data together | training misfit (defined there as the member median, per well and data type) |
| `chi2_train_maps` | the same on the map part of the training data (absent when every vintage is held out) | training misfit of the maps |
| `held_out_rmse` | normalized RMSE of the ensemble mean on the held-out data | held-out error |
| `coverage80_held_out` | share of held-out data inside the 80 % band of the predictive distribution (every member blurred by its noise) | coverage |
| `spread_ratio` | mean posterior over mean prior standard deviation of all parameters, far from the data included | spread ratio (defined there near the data) |
| `rmse_log10_vs_truth` | twin only: RMSE of the parameter mean to the truth's parameter vector in the smoother's units (log10 mD for `LogPermField`; scores for `GeostatField`, which a truth override of `mean`, `std`, `trend`, `transform`, `bounds` or `derive` leaves unchanged) | parameter error |
| `chi2_train_plume`, `held_out_rmse_plume`, `coverage80_held_out_plume` | the same three on the plume region of the maps: the elements where a tenth of the prior members exceed 1σ, chosen without the data so that their noise does not pick the elements it is scored on (`gates_version` 0.2.0 also took elements whose data exceed 3σ, which biases these keys upwards) | the same gates on the signal region |

The chi², held-out RMSE and coverage keys use the per-datum σ on the simulated data, without the
map error correlation (the update and `prior_information` use the whitened data), so correlated
map data count as independent there (a Johansen-4D vintage of 196 blocks holds about 131 effective
data at 2600 m). Every block of every training vintage is assimilated; the plume region only
selects the plume gates. Summaries of `gates_version` 0.1.0 can hold the coverage the code used
until 14 October 2026: the share of held-out data inside the members' own 10-90 % range, near 0
where the members agree within the noise.

Not computed by the tool, although the knowledge skill reports them: the prior-adequacy test (the
run does not stop before the update; step 0 holds the prior's values of the keys above), the
misfit per well and data type with median and interquartile range over members, the training
misfit of the ensemble mean, the coverage by the 90 % band (only the 80 % band is computed), CRPS
skill, the mean variance ratio, the dummy-parameter gate (a spec cannot carry dummies: `hm-esmda`
takes one field family and nothing else in `parameters` and refuses a second family before any
member runs), the mean parameter shift, the clipped fraction and the alarm of `geology-knowledge`
on extreme updated scores, which the clip makes blind (`references/esmda.md`, `bounds_sigma`),
outlier flags, the effective number of data, the directions above the noise per
data type pooled over wells (`prior_information` has them per well series), the spread-to-error
ratio of a twin, and the member gates of `reservoir-simulation-knowledge` other than failure for the
members and the truth: no delivered fraction, mass-balance error or state range is recorded (the
Johansen-4D `diagnostics` hold no `injected_fraction`, and an `injected_fraction` declared in
`observations` would be assimilated), so a member or truth held at the injector cap is not flagged;
report them as not computed.

`prior_information` (summary, per well series `<well>:<quantity>`, per map quantity and `all`):
`directions_above_noise` (the count of squared singular values s² above 1 of the noise-whitened
prior-predictive spread), `largest_s2` and `dof_signal` (the degrees of freedom for signal,
Σ s²/(1+s²)), as `data-assimilation-knowledge` defines and reads them; a map quantity of the
Johansen-4D twins of protocol v2 has 588 training elements (three vintages of 196 blocks) against
600 members.
The global gates are dominated by the quiet map elements; read the plume-region gates for the maps.

Report all of them; their reading and the remedies are in `data-assimilation-knowledge`.
