# Methods in `workflows`

| Method | Status | Cost | Tool caveats |
|---|---|---|---|
| ES-MDA (dageo) | implemented (`hm-esmda`): one field family (`LogPermField`, a dense Karhunen–Loève expansion on at most 4,000 cells, or `GeostatField` for larger grids) and nothing else in `parameters`; well and map data; well errors independent, map errors correlated within a vintage of a map quantity (`noise_range_m`) and whitened before the diagonal update of dageo, so the update uses the full map-error covariance (exactly without localization; with it, the taper acts on the whitened data); Gaspari–Cohn localization on the horizontal distance between a cell and a datum (well or map block) | `(n_steps+1)·ne` simulations | the assimilation σ is the truth's σ (`truth/truth.json`): a twin's declared σ is its generating σ, so a fraternal twin cannot inflate it; the gates use the per-datum σ without the map error correlation; well and map data are assimilated jointly, with no sequential mode (point data first, then the maps from that posterior: every run draws its prior from the field family); every block of every training vintage is assimilated (no anomaly mask; the plume region only selects gates); no vertical localization range and no correlation-based localization (the data of a lone well are tapered by distance too); a member that still fails after `compute.retries` stops the run after its wave (failed members are not dropped; finished ones are reused on resume); bounds by clipping (`bounds_sigma`) |
| Adjoint gradient | verified spike only (`references/adjoint-hm.md`); no driver | 1 forward + 1 adjoint per iteration | controls are transmissibility and well index only; thermal adjoint incomplete; `engine_nc_nl_cpu` gradient is wrong; the forward crash exits the process (run in a subprocess) |
| Iterative smoother (Levenberg–Marquardt form) | not available (not implemented) | | the switch to it that `data-assimilation-knowledge` asks for on a second restart cannot be made here |
| DiWA proxy | not available (MR !330 unmerged, private data) | | not part of this repository |

A method marked "spike" or "not available" is never presented as available: say so and use
ES-MDA, or adapt the spike (a documented, reproducible script) and journal every forward with the
substrate's executor.
