# data-assimilation-knowledge

- 0.2 (2026-10-15): status labels on every rule and number; whether data can inform an ensemble is
  judged jointly, by the directions of the noise-whitened prior-predictive spread (member anomalies
  scaled as in the update equations) with a squared singular value above 1, never by the spread of
  single data (sampling inflates the small singular values; the count is reported per data type;
  weak data add up in full only when their errors are independent, with the correlated-error form
  stated); global misfit and coverage also evaluated on the signal region, in the joint-data gates
  too, with the region not taken from a threshold on the scored data alone (a selection bias seen
  on one case); the linear-Gaussian collapse example marked as a local toy result; the known
  seismic failure restated as the SPE11b prototype run it came from (a 750-1,500 m taper, not none;
  misfit 1.9-3.9) and marked local; an ES-MDA step as a Levenberg-Marquardt iteration stated with
  its fresh perturbation; the published variance ratios attributed; the five-standard-deviation
  width of the twin misfit band credited to the Oliver-Reynolds-Liu criterion; rejection above a
  misfit of 9 marked as this project's gate (Emerick's 3-sigma reference point); the correlation
  cut-off 3/sqrt(N_e) and its pairing with 200 members credited to Evensen, Oliver and Hanea 2026,
  the shuffle threshold to Emerick 2025; the information singular values renamed so that they no
  longer clash with the prediction spread of the outlier test; references added for the published
  labels (Emerick and Reynolds 2013b, Emerick 2019, Oliver and Alfonzo 2018, Rafiee 2017, Evensen,
  Oliver and Hanea 2026, Silva, Seabra and Emerick 2025).
  One rule each, pointed to by geology-knowledge: the ensemble size with one doubling test (the
  joint well-seismic rows included), the prior-adequacy check (noise-blurred P2.5-P97.5 coverage
  per data type and a robust Mahalanobis test; Scheidt et al. 2018, Yin et al. 2020, Alfonzo and
  Oliver 2019 added), the dummy gate posterior against prior; the failure share taken from
  reservoir-simulation-knowledge; the clipped-fraction gate counts clipping by the update only;
  whitening with the symmetric inverse square root under distance localization, not Cholesky.
  The 200 members with correlation-based localization labelled published in the size rule only;
  prior-adequacy coverage decides from about 20 values per data type; the clipped fraction pooled
  over the members; the full dummy gate in the twin acceptance and the reporting; the cost trigger
  to leave ES-MDA tied to the size floor; failed members judged by their class.
  The signal region of the gates is the predicted anomaly alone (a tenth of the prior members beyond
  σ), the observed ∪ predicted anomaly only the mask of the assimilated data; DFS = Σ s²/(1 + s²)
  defined and reported with the direction count, whose sample s² are biased upwards when N_d ≫ N_e;
  the 2-4 misfit reading scoped to fraternal twins and real data; localization radii stated as the
  Gaspari-Cohn half-width c (the SPE11b taper c = 750-1,500 m, the toy's c twice the prior range);
  the whitening offsets 9 m against 294 m with the 5 % independent share; noise lengths of unstated
  convention compared under both readings.
- 0.1 (2026-10-14): first version, split out of history-matching-open-darts (knowledge part; gate, twin and method tables from the plan's gate contract and research digests) / new
