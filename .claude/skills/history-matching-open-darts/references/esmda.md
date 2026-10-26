# ES-MDA (`workflow: "hm-esmda"`)

Design keys: `ne` (ensemble size) and `n_steps` (both required), `alphas` (default `n_steps`
equal factors; the inverses must sum to 1), `localization_length_m` (the half-width c of a
Gaspari–Cohn taper on the horizontal distance between a cell centroid and a map block of
`geometry.json`; a well series is not tapered, a pressure having no distance scale; the
taper is about 0.21 at c and zero beyond 2c, so state both, for
example c = 4 km with the cut-off at 8 km; no vertical range; 0 disables), `bounds_sigma` (clip
the updated parameters to the prior mean ± k·σ, default 4: a statistical bound on the scores or
log10 values, not a physical limit; the physical limits of a `GeostatField` are its `bounds`,
applied when a member is realized; neither clip reports how many values it moved, so the clipped
fraction of the knowledge skill is not computed; on a `GeostatField` the clip keeps every updated
score within ± k, so the alarm of `geology-knowledge` on extreme updated scores cannot fire, and
it cuts the prior's own tail at the first update, whatever the data: at k = 3 the 0.27 % of
standard-normal scores beyond ± 3, which the Johansen-4D twins hold at ± 3 after step 1). The
keys are checked when the spec is loaded: an unknown or misspelled key (`localisation_length_m`),
a missing `ne` or `n_steps` or one that is not a positive whole number, `alphas` that are neither
one positive factor per step with inverses summing to 1 nor the integer `n_steps`, a negative
`localization_length_m`, a `bounds_sigma` that is null or not positive, and any infinite value are
spec problems (`SpecError`, exit 2).

Cost: `(n_steps + 1)·ne` simulations (posterior wave included) plus one for the twin `truth`;
`estimate` reports the assimilation count only.

Procedure (`workflows/esmda.py`):
1. Prior: `ne` draws of the field family from the geology stream of the seeds (log10 permeability
   for `LogPermField`, standard-normal scores for `GeostatField`).
2. Per step: forward ensemble (isolated processes), Kalman-like update with the noise inflated by
   `alpha_k` (map data whitened with the symmetric inverse square root of their error correlation
   first: without localization the diagonal update of dageo is then the full-covariance one, and
   localization tapers the gain of each whitened datum at its element, on which the symmetric root
   keeps it centred), localization on the P × nd taper, clipping to bounds.
3. Posterior forward wave; gates per step; `params_step<k>.npy` and `data_step<k>.npy` in the
   study directory.

Twins: `truth` draws the truth with the seed index `TRUTH_SEED_INDEX = 999`, disjoint from the
prior (`reference.truth_seed_index` changes it); `reference.truth_overrides` replaces family
arguments for the truth's draw only (a mis-specified twin). Well data get independent noise, map
data noise correlated within a vintage (`noise_range_m`, a practical range). `truth/truth.json`
keeps the truth's parameter vector, the clean and the noisy data, the per-datum σ, the data
layout with the training split, the map-error model and the source fingerprint it was drawn with;
`run` assimilates and computes the gates with that σ and split (the well σ keys and
`held_out_fraction` of its own spec are not used; its map `sigma_abs` and `noise_range_m` must
equal the truth's) and refuses a truth whose map errors or sources differ from its own
(`references/observations-and-gates.md`).
The parameter vector of a `GeostatField` truth is its scores, set by the seed, `model`, `range_m`
and `azimuth_deg`: an override of `mean`, `std`, `trend`, `transform`, `bounds` or `derive`
changes the truth's property and data but not its scores, so `rmse_log10_vs_truth` does not see
it. Members of an adapter that records `diagnostics` (the Johansen-4D adapter: both maps and the
plume metrics) keep them in `members/<id>/result.json`, so a study without maps can be compared on
map forecasts. The protocol-v2 twins of the application repository (`twin-identical*.json` and
`twin-wells-only*.json` of `cases/johansen-4d` and `cases/spe11b-4d`) use `ne` 600 and 8 steps; the
older Johansen-4D cases `twin-misspecified`, `twin-wide` and `twin-wide-lownoise` keep `ne` 100 and
4 steps on a gridblock `GeostatField` of 8,405 cells, below the ensemble size
`data-assimilation-knowledge` asks for a gridblock field: report their results as below that rule.
