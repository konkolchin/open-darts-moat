#ifndef OPERATOR_COMPOSITION_CPU_INTERPOLATOR_HPP
#define OPERATOR_COMPOSITION_CPU_INTERPOLATOR_HPP

#include <vector>
#include <cstdint>
#include <stdexcept>
#include "evaluator_iface.h"

/**
 * @brief Generic post-interpolation operator composition (physics-free).
 *
 * Wraps an inner operator-set interpolator and rewrites selected output operator
 * slots as user-prescribed SUMS OF PRODUCTS of (a) query-state coordinates and
 * (b) other interpolated operator slots:
 *
 *   out[slot] = sum_t coeff_t * prod_a x[state_axis_{t,a}] * prod_s F[op_slot_{t,s}]
 *
 * together with the exact analytic gradient (product rule over every factor:
 * state-coordinate factors contribute exact unit derivatives on their axis; operator
 * factors contribute the inner interpolant's gradient rows). The recipe is pure DATA
 * crossed from Python — this class contains no physical model whatsoever, in keeping
 * with the open-DARTS split: user physics is prescribed in Python, C++ only executes
 * it efficiently on the engine hot path.
 *
 * Primary use (nested kinetics): the Python operator evaluator tabulates SMOOTH
 * fields — e.g. the full chemical-affinity factor g_m = (1 - min(SR_m, cap)^p)^q,
 * the activity-weighted Arrhenius sum A_m and the total molar density rho_t — in the
 * KIN operator slots, and Python prescribes
 *
 *   KIN_i = sum_m (stoich[m][i] * c_m) * z_m * rho_t * A_m * g_m,
 *
 * i.e. one product term per mineral with z_m taken EXACTLY from the query state
 * (rate == 0 at z_m == 0 by construction; kink/singularity handling of the tabulated
 * fields — e.g. affinity exponents q < 1 — lives entirely in the Python field
 * definition, never in composed chain factors). Any other post-interpolation algebra
 * expressible as sums of such products reuses this class unchanged.
 *
 * Consistency: within an inner-grid cell the composed value is a polynomial in the
 * (multilinear) fields times the linear state factors, C-infinity inside the cell and
 * C0 across faces — the same continuity class as plain multilinear — and the returned
 * derivative is the exact analytic gradient of the returned value.
 *
 * Aliasing: output slots may overlap input slots (the nested-kinetics recipe reads
 * the field slots it later overwrites); all outputs are computed into scratch before
 * any slot is written.
 *
 * No 2^d appears anywhere: plain runtime loops, valid for any n_dims (no template
 * instantiation growth toward d = 12-16).
 *
 * Ownership: the inner interpolator is NOT owned (the pybind binding keep_alive's it).
 * Cache registration, hypercube caps and timers stay attached to the inner
 * interpolator, which this class only forwards to.
 */
class operator_composition_cpu_interpolator : public operator_set_gradient_evaluator_cpu
{
public:
   /// One product term: coeff * prod(x[state_axes]) * prod(F[op_slots]).
   struct term_t
   {
      double coeff;
      std::vector<int> state_axes; ///< query-state coordinate factors (exact, non-tabulated)
      std::vector<int> op_slots;   ///< interpolated operator-slot factors
   };
   /// One rewritten output slot as a sum of product terms.
   struct output_t
   {
      int out_slot;
      std::vector<term_t> terms;
   };

   operator_composition_cpu_interpolator(operator_set_gradient_evaluator_iface *inner_,
                                         int n_dims_, int n_ops_,
                                         const std::vector<output_t> &recipe_)
       : inner(inner_), n_dims(n_dims_), n_ops(n_ops_), recipe(recipe_)
   {
      for (const auto &o : recipe)
      {
         if (o.out_slot < 0 || o.out_slot >= n_ops)
            throw std::invalid_argument("operator_composition: output slot out of range");
         for (const auto &t : o.terms)
         {
            for (int a : t.state_axes)
               if (a < 0 || a >= n_dims)
                  throw std::invalid_argument("operator_composition: state axis out of range");
            for (int s : t.op_slots)
               if (s < 0 || s >= n_ops)
                  throw std::invalid_argument("operator_composition: op slot out of range");
         }
      }
      out_vals.resize(recipe.size());
      out_ders.resize(recipe.size() * static_cast<std::size_t>(n_dims));
   }

   int get_n_ops() const override { return n_ops; }
   int init() override { return 0; } // inner is initialized by its own creation path

   // Diagnostics forwarded so the engine's statistics printout keeps working.
   int get_axis_n_points(int axis) const override { return inner->get_axis_n_points(axis); }
   double get_axis_min(int axis) const override { return inner->get_axis_min(axis); }
   double get_axis_max(int axis) const override { return inner->get_axis_max(axis); }
   uint64_t get_n_interpolations() const override { return inner->get_n_interpolations(); }
   uint64_t get_n_points_used() const override { return inner->get_n_points_used(); }
   uint64_t get_n_points_total() const override { return inner->get_n_points_total(); }

   /// Single-point evaluation (values only; incidental path).
   int evaluate(const std::vector<double> &state, std::vector<double> &values) override
   {
      int r = inner->evaluate(state, values);
      if (r != 0)
         return r;
      compose_block(state.data(), &values[0], nullptr);
      return 0;
   }

   /// Engine hot path: inner interpolation, then recipe composition per block.
   int evaluate_with_derivatives(const std::vector<double> &states, const std::vector<int> &states_idxs,
                                 std::vector<double> &values, std::vector<double> &derivatives) override
   {
      int r = inner->evaluate_with_derivatives(states, states_idxs, values, derivatives);
      if (r != 0)
         return r;
      const std::size_t np = states_idxs.size();
      for (std::size_t p = 0; p < np; ++p)
      {
         const std::size_t i = static_cast<std::size_t>(states_idxs[p]);
         compose_block(&states[i * n_dims],
                       &values[i * n_ops],
                       &derivatives[i * static_cast<std::size_t>(n_ops) * n_dims]);
      }
      return 0;
   }

private:
   /**
    * Apply the recipe for one block. vals points at values[i*n_ops]; dervs points at
    * derivatives[(i*n_ops)*n_dims] (row stride n_dims) or nullptr for values only.
    * Two phases: every output is computed into scratch first, then written — so
    * outputs may alias the input slots they consume.
    */
   void compose_block(const double *state, double *vals, double *dervs)
   {
      const std::size_t nr = recipe.size();
      for (std::size_t o = 0; o < nr; ++o)
      {
         double v = 0.0;
         double *dv = dervs ? &out_ders[o * n_dims] : nullptr;
         if (dv)
            for (int k = 0; k < n_dims; ++k)
               dv[k] = 0.0;

         for (const auto &t : recipe[o].terms)
         {
            // gather factor values (state coordinates first, then op slots)
            const int nsf = static_cast<int>(t.state_axes.size());
            const int nof = static_cast<int>(t.op_slots.size());
            const int nf = nsf + nof;
            fac.resize(nf);
            for (int j = 0; j < nsf; ++j)
               fac[j] = state[t.state_axes[j]];
            for (int j = 0; j < nof; ++j)
               fac[nsf + j] = vals[t.op_slots[j]];

            double prod = t.coeff;
            for (int j = 0; j < nf; ++j)
               prod *= fac[j];
            v += prod;

            if (dv)
            {
               // exact product rule with leave-one-out products (robust to zero factors)
               for (int j = 0; j < nf; ++j)
               {
                  double loo = t.coeff;
                  for (int l = 0; l < nf; ++l)
                     if (l != j)
                        loo *= fac[l];
                  if (j < nsf)
                  {
                     // d x[a] / d x_k = delta(k == a)
                     dv[t.state_axes[j]] += loo;
                  }
                  else
                  {
                     const double *dF = &dervs[t.op_slots[j - nsf] * n_dims];
                     for (int k = 0; k < n_dims; ++k)
                        dv[k] += loo * dF[k];
                  }
               }
            }
         }
         out_vals[o] = v;
      }

      // phase 2: write (outputs may alias input slots)
      for (std::size_t o = 0; o < nr; ++o)
      {
         vals[recipe[o].out_slot] = out_vals[o];
         if (dervs)
         {
            double *drow = &dervs[recipe[o].out_slot * n_dims];
            const double *dv = &out_ders[o * n_dims];
            for (int k = 0; k < n_dims; ++k)
               drow[k] = dv[k];
         }
      }
   }

public:
   operator_set_gradient_evaluator_iface *inner; ///< inner field interpolator (not owned)

private:
   int n_dims, n_ops;
   std::vector<output_t> recipe;
   std::vector<double> out_vals, out_ders, fac; ///< scratch
};

#endif /* OPERATOR_COMPOSITION_CPU_INTERPOLATOR_HPP */
