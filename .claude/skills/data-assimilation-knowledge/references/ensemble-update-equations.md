# Ensemble update equations and diagnostics

Notation: m parameters (N_m of them), d observed data (N_d), g(m) predicted data, C_M prior
covariance, C_D observation-error covariance, N_e members (index j), N_a steps (index k); ΔM and ΔD
are the matrices of member anomalies about the ensemble mean, scaled by 1/√(N_e − 1) [identity].

## Objective and posterior
- Gaussian prior and errors: posterior ∝ exp(−O(m)), O(m) = ½ (m − m_pr)ᵀ C_M⁻¹ (m − m_pr) + ½
  (g(m) − d)ᵀ C_D⁻¹ (g(m) − d) [identity].
- Linear g(m) = G m: posterior mean m_pr + C_M Gᵀ (G C_M Gᵀ + C_D)⁻¹ (d − G m_pr), covariance
  (C_M⁻¹ + Gᵀ C_D⁻¹ G)⁻¹ [identity]. Every update code is tested against this closed form
  [practice].
- Two misfit normalizations circulate: χ²_N = (1/N_d) Σ_i ((d_i − g_i)/σ_i)², expectation 1 for a
  posterior sample; and O_d/N_d = χ²_N / 2, expectation 0.5 [identity]. Values called "normalized
  objective" in the literature often carry the factor ½: check before comparing
  [published: Emerick 2025].

## ES-MDA
- Step k, member j: m_j ← m_j + C_MD (C_DD + α_k C_D)⁻¹ (d + √α_k ε_j − g(m_j)), with ε_j ~ N(0,
  C_D), C_MD = ΔM ΔDᵀ, C_DD = ΔD ΔDᵀ; every g(m_j) is a forward run from time zero [identity].
- Inflation constraint Σ_k 1/α_k = 1: with it the linear-Gaussian result equals a single smoother
  update for any schedule. Equal factors: α_k = N_a. Geometric: α_k = α_last · r^(N_a − k); for
  N_a = 4 and α_last = 1.5, r = 2.92 and α = (37.3, 12.8, 4.38, 1.5) [identity].
- Discrepancy principle for the first factor: α_1 at least the squared mean singular value of
  C_D^(−1/2) ΔD (and at least N_a), so that the first update does not fit below the noise; when the
  geometric α_1 falls short, raise N_a (to at most 8 [provisional]) rather than α_last
  [published: Emerick 2019].
- Deterministic (square-root) variant: no perturbation ε_j; it loses less variance when N_d is large
  and avoids unphysical perturbed data when α_k is large [published: Evensen 2022].
- Subspace inversion: with S = C_D^(−1/2) ΔD = U Σ Vᵀ, (C_DD + α C_D)⁻¹ = C_D^(−1/2) U (Σ² + α I)⁻¹
  Uᵀ C_D^(−1/2); keeping the singular values that hold 99-99.9 % of Σ σ_i² makes the cost linear in
  N_d [published: Emerick 2019]; needed beyond a few thousand data [provisional].
- Correlated errors: whiten data and predictions with W, W C_D Wᵀ = I, and update with an identity
  error covariance; without localization this equals the full-covariance update for any such W
  [identity], so the choice of W matters only under localization. Distance localization tapers each
  whitened datum at the position of its original datum, which needs the rows of W centred there:
  the symmetric inverse square root C_D^(−1/2) keeps them centred, away from the edges, for a
  stationary correlation on a regular layout, while a Cholesky factor is triangular and mixes each
  datum only with those before it in the ordering [identity]; on one map of blocks the median offset
  was 9 m against 294 m at a 2,600 m practical noise range with a 5 % independent share of the
  variance [local: Johansen-4D blocks]. Use the symmetric root with distance localization
  [practice]; the localized whitened update still differs from a full-covariance gain localized in
  data space (increments 6-8 % apart at the same accuracy on a linear toy [local: linear toy]). Or
  represent C_D by an ensemble of noise realizations E with C_D ≈ E Eᵀ [published: Evensen 2022].

## Iterative smoother, Levenberg-Marquardt form (approximate)
- Perturb the data once, d_j = d + ε_j. Iteration: m_j ← m_j − ΔM ΔDᵀ (ΔD ΔDᵀ + (1 + λ) C_D)⁻¹
  (g(m_j) − d_j), with ΔM, ΔD recomputed from the current ensemble [published: Chen 2013].
- Accept the iteration if the mean objective falls, then λ ← λ/10; otherwise λ ← 10 λ and retry;
  stop when the relative objective change is below about 1 % or at the iteration cap (5-20)
  [practice]. One ES-MDA step is this iteration with 1 + λ = α_k, the data perturbed afresh by
  √α_k ε_j, and no acceptance test [identity].

## Localization
- Distance-based: K ← ρ ∘ K (element-wise product with the gain), ρ the Gaspari-Cohn taper of
  z = r/c: ρ = 1 − (5/3)z² + (5/8)z³ + (1/2)z⁴ − (1/4)z⁵ for z ≤ 1; ρ = 4 − 5z + (5/3)z² +
  (5/8)z³ − (1/2)z⁴ + (1/12)z⁵ − 2/(3z) for 1 < z ≤ 2; ρ = 0 beyond 2c. ρ(c) = 0.21 [identity]:
  state whether "radius" means c or the cut-off 2c. Anisotropy: scale r per axis, with its own
  vertical range [practice].
- Correlation-based: compute the sample correlation between each parameter and each predicted datum;
  keep the gain entries with |correlation| > θ, θ ≈ 3/√N_e (0.30 at N_e = 100, 0.21 at 200)
  [published: Evensen 2026], or the noise level found by shuffling members
  [published: Emerick 2025]; it removes true weak signal as well [published: Emerick 2025].
- Sampling error: the correlation of two independent variables has standard deviation ≈ 1/√N_e;
  rank(ΔM) ≤ N_e − 1, so without localization the whole update lives in that subspace [identity].
- Local analysis: update each block of parameters with the data inside its radius only; it converges
  faster than gain tapering when N_d ≫ N_e [practice].

## Observation errors
- σ_i = max(σ_abs, σ_rel |d_i|, σ_floor) [practice]; ratios need a floor (0.01 for water cut)
  [published: Emerick 2025]; σ is never zero [identity].
- Reduced data: a linear reduction R (block mean, wavelet, front distance) carries the error as
  C_red = R C_D Rᵀ, or empirically as the spread of noise realizations pushed through R. A block
  mean of n independent values has variance σ²/n; with a noise correlation length larger than the
  block it stays near σ² [identity], so block at the correlation length [practice].
- Outlier test: |d_i − mean_j g_i(m_j)| > 3 (σ_i + s_i), s_i the ensemble standard deviation of the
  prediction; a flagged datum may be model deficiency, not bad data [published: Emerick 2025].
- Total error with model error: C_D ← C_D + C_model, declared in a fraternal twin or estimated
  iteratively from the residuals of the matched ensemble [practice].

## Diagnostics
- χ²_N per member j: (1/N_d) Σ_i ((d_i − g_i(m_j))/σ_i)² [identity]; report median and interquartile
  range over j, per well and data type [published: Emerick 2025]. The misfit of the mean prediction
  has expectation 1 − DFS/N_d, DFS the degrees of freedom for signal of the information item below,
  at most N_e − 1 (linear-Gaussian case) [identity].
- Sampling band of χ²_N for an identical twin: 1 ± 5√(2/N_d), five standard deviations √(2/N_d)
  [identity], the width of the Oliver-Reynolds-Liu criterion [published: Oliver 2008]; correlated
  errors shrink the effective N_d [identity].
- Information of the prior ensemble: the squared singular values Σ_ii² of
  S = C_D^(−1/2) ΔD = U Σ Vᵀ; a linear-Gaussian update keeps 1/(1 + Σ_ii²) of the predictive
  variance along the i-th left singular vector, so each Σ_ii² > 1 is a direction the data inform
  beyond the noise, and the degrees of freedom for signal DFS = Σ_i Σ_ii²/(1 + Σ_ii²) count the
  directions the update constrains, without a threshold [identity]. With N_d ≫ N_e the sample
  Σ_ii² are biased upwards, since at most N_e − 1 of them carry the whole spread [identity]: the
  count above 1 then jumps with the sample, DFS changes continuously and is reported with it
  [practice].
- Prior-predictive check: g(m_j) + ε_j for every prior member on the data to be assimilated;
  coverage per data type is the share of observations inside the P2.5-P97.5 band of these values,
  about 0.95 in expectation for an adequate prior [identity]; the robust Mahalanobis distance
  D² = (d − μ̂)ᵀ Ĉ⁻¹ (d − μ̂), with a robust mean μ̂ and covariance Ĉ of the predictions (minimum
  covariance determinant or similar), is compared with the χ² quantile at 97.5 % with the data
  dimension as degrees of freedom (shown with 250 members) [published: Yin 2020]. A covariance from
  N_e members has rank below N_e [identity], so when the data dimension approaches N_e reduce the
  predictions to leading principal components (about N_e/10 at most) [provisional] or use a
  shrinkage covariance [published: Alfonzo 2019].
- Spread ratio: σ_post/σ_prior per parameter (the variance ratio is its square); dummy variance
  ratio: the same for parameters that do not enter g [identity].
- Spread-to-error (twins): √(mean_i var_j m_j,i) / RMSE_i(mean_j m_j,i − m_true,i); parameter error:
  RMSE to the truth per step [identity].
- Coverage: the fraction of held-out data inside the ensemble's 80 % (or 90 %) interval of
  g(m_j) + ε_j; sampling range at nominal p over n independent values ≈ p ± 2√(p(1 − p)/n)
  [identity].
- CRPS per datum (sample form): mean_j |g_j − d| − ½ mean_{j,j'} |g_j − g_j'|;
  skill = 1 − CRPS_post/CRPS_prior, positive when the posterior is better [identity].
- Normalized model change: mean_i |mean_j m_j,i − m_pr,i| / σ_pr,i [identity]; plausible below 1,
  suspect above 2 [provisional].
- Radius of investigation of a pressure transient: r ≈ 2√(η t), η = k/(φ μ c_t) in SI units; with
  k = 10 mD, φ = 0.2, μ = 0.5 mPa·s and c_t = 1e-9 /Pa, r ≈ 3.5 km after one year (the prefactor
  depends on the detectability criterion; 2 is the usual textbook choice) [identity].
