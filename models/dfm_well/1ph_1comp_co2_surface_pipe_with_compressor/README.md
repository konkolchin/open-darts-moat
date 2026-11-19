# CO₂ surface pipe with a compressor

A horizontal, adiabatic DFM pipe transports single-phase CO₂ gas through a mapped compressor. The pipe is 2000 m long, with a 0.1016-m internal diameter, 2.5 × 10⁻⁵-m wall roughness and 200 physical cells of 10 m. The compressor connects the cells centred at 995 and 1005 m and operates at 10000 rpm.

The initial pressure and temperature are uniform at 10 bar absolute and 25 °C. Both end pressures are held at 10 bar. Entering gas is supplied at 25 °C; exiting gas uses extrapolated enthalpy. The compressor drives flow despite equal endpoint pressures. Two disconnected reservoir cells provide the required mesh background; they do not exchange fluid or heat with the pipe.

The surface pipeline is represented by two connected DFM pipe objects, `PIPE` and `OUTLET`, registered through the engine's well interface. Each object's pressure control acts at its head node. `PIPE` therefore starts at the inlet boundary at 0 m and contains the first 199 physical cells. `OUTLET` starts at the outlet boundary at 2000 m and points inward to the final physical cell at 1995 m. A conservative network connection joins the cells at 1985 and 1995 m. This arrangement provides an independently controlled pressure at each end while retaining 200 physical cells along one continuous surface pipeline; `OUTLET` does not represent an additional physical well.

`Compressor.cmp` supplies pressure ratio, temperature ratio and surge mass flow as functions of corrected mass rate and speed. The compressor pressure rise enters momentum, and fluid work enters the downstream energy balance once. The surge curve supplies a diagnostic limit; surge dynamics and recycle are not modeled. Peng–Robinson is the default EOS; set `self.equation_of_state = 'SW'` in `Model.set_physics()` in `model.py` to use Span–Wagner. Axial heat conduction and kinetic-energy storage and transport are omitted.

Run `main.py` to simulate **10 seconds**. `Model()` also defaults to 10 seconds when used directly by the model test suite. The initial timestep is 0.001 s and the maximum timestep is 0.05 s throughout the run. The small maximum timestep is chosen to resolve the rapid pressure, temperature and flow changes during the first few seconds after the compressor starts. Solver output is printed and saved to `results/run.log`; timers are printed at completion.

The run writes:

- `results/profiles.npz`: pressure and temperature at the initial and final times.
- `results/trends.csv`: accepted-step pipe and compressor time series.
- `results/profile_comparison.pdf`: initial and final pressure and temperature profiles.
- `results/trend_comparison.pdf`: the full time series in two columns, with logarithmic time in seconds.

Pressure and temperature trends use the first and last physical cells at 5 and 1995 m. Volume rates are sampled at 0 and 1990 m. Run `plot_results.py` to regenerate figures from saved results.
