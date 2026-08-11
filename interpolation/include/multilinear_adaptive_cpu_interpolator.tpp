#include <fstream>
#include <string>
#include <iostream>
#include <stdlib.h>
#include <time.h>
#include <limits>
#include <algorithm>
#include <unordered_set>
#include <utility>
#include <cmath>

#include "multilinear_adaptive_cpu_interpolator.hpp"

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::
    multilinear_adaptive_cpu_interpolator(operator_set_evaluator_iface *supporting_point_evaluator_,
                                          const std::vector<double> &axes_origin_,
                                          const std::vector<double> &axes_step_)
    : multilinear_interpolator_base<uint64_t, value_t, N_DIMS, N_OPS>(supporting_point_evaluator_, axes_origin_, axes_step_)

{
}

// ─── multi-index key utilities ──────────────────────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::get_point_coordinates_from_key(
    const key_t &k, point_coordinates_t &coordinates) const
{
  for (uint8_t i = 0; i < N_DIMS; ++i)
  {
    coordinates[i] = this->axes_origin[i] + this->axes_step[i] * static_cast<double>(k.idx[i]);
  }
}

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::get_hypercube_vertex_keys(
    const key_t &hc_key, hypercube_vertex_keys_t &vertex_keys) const
{
  // Vertex layout matches the legacy MSB-first ordering in get_hypercube_points()
  // so an old integer hypercube index decoded into hc_key yields the same vertex set.
  static const uint32_t N_VERTS = (1u << N_DIMS);
  for (uint32_t v = 0; v < N_VERTS; ++v)
  {
    for (uint8_t i = 0; i < N_DIMS; ++i)
    {
      const int32_t bit = static_cast<int32_t>((v >> (N_DIMS - 1 - i)) & 1u);
      vertex_keys[v].idx[i] = hc_key.idx[i] + bit;
    }
  }
}

// ─── cache accessors ────────────────────────────────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
const typename multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::point_data_t &
multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::get_point_data(const key_t &point_key)
{
  auto item = point_data.find(point_key);
  if (item != point_data.end())
    return item->second;

  if (this->timer) this->timer->node["body generation"].node["point generation"].start();
  point_data_t new_point;
  this->get_point_coordinates_from_key(point_key, this->new_point_coords);
  this->supporting_point_evaluator->evaluate(this->new_point_coords, this->new_operator_values);
  for (int op = 0; op < N_OPS; op++)
  {
    new_point[op] = this->new_operator_values[op];
    // isfinite (not just isnan): an inf operator (e.g. mobility kr/mu with an
    // underflowed viscosity) poisons every hypercube touching this point just
    // like a nan does -- inf * 0-weight = nan in the interpolated value/derivative.
    if (!std::isfinite(this->new_operator_values[op]))
    {
      printf("OBL generation warning: non-finite operator detected! Operator %d for point (", op);
      for (int a = 0; a < N_DIMS; a++)
      {
        printf("%lf, ", this->new_point_coords[a]);
      }
      printf(") is %lf\n", this->new_operator_values[op]);
    }
  }
  auto insert_result = point_data.emplace(point_key, new_point);
  // Mark for append-only cache flush after this new point is materialized.
  dirty_point_data.insert(point_key);
  // Stamp the point with the current batch-interpolation (nonlinear-iteration) index.
  dirty_point_epochs[point_key] = eval_index;
  this->n_points_used++;
  if (this->timer) this->timer->node["body generation"].node["point generation"].stop();
  return insert_result.first->second;
}

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
const typename multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::hypercube_data_t &
multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::get_hypercube_data(const key_t &hypercube_key)
{
  auto item = hypercube_data.find(hypercube_key);
  if (item != hypercube_data.end())
  {
    if (hypercube_cap != 0) hc_last_used[hypercube_key] = eval_index;
    return item->second;
  }

  if (this->timer) this->timer->node["body generation"].start();
  hypercube_vertex_keys_t vertex_keys;
  hypercube_data_t new_hypercube;
  this->get_hypercube_vertex_keys(hypercube_key, vertex_keys);

  // Evaluate the vertices that are not cached yet with one evaluate_batch() call, so a
  // vectorised or parallel evaluator handles them together; a single missing vertex is
  // left to the per-point evaluate() in get_point_data().
  static const uint32_t N_VERTS = (1u << N_DIMS);
  std::vector<key_t> missing_vertices;
  for (uint32_t i = 0; i < N_VERTS; ++i)
    if (point_data.find(vertex_keys[i]) == point_data.end())
      missing_vertices.push_back(vertex_keys[i]);
  if (missing_vertices.size() > 1)
    evaluate_points(missing_vertices);

  for (uint32_t i = 0; i < N_VERTS; ++i)
  {
    const point_data_t &p_data = this->get_point_data(vertex_keys[i]);
    for (int op = 0; op < N_OPS; op++)
    {
      new_hypercube[i * N_OPS + op] = p_data[op];
    }
  }
  auto insert_result = hypercube_data.emplace(hypercube_key, new_hypercube);
  if (hypercube_cap != 0) hc_last_used[hypercube_key] = eval_index;
  if (this->timer) this->timer->node["body generation"].stop();
  return insert_result.first->second;
}

// ─── hypercube-key export (multi-index view) ───────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
std::vector<typename multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::key_t>
multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::get_hypercube_keys() const
{
  std::vector<key_t> keys;
  keys.reserve(hypercube_data.size());
  for (const auto &pair : hypercube_data)
    keys.push_back(pair.first);
  return keys;
}

// ─── single-point interpolation (multi-index path) ─────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
int multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::interpolate(
    const std::vector<double> &point, std::vector<double> &values)
{
  if (point.size() != N_DIMS)
  {
    printf("Inconsistence in interpolation! Point size = %zu should be equal to N_DIMS = %d\n", point.size(), N_DIMS);
  }

  double derivatives[N_OPS * N_DIMS];
  value_t axis_low[N_DIMS];
  value_t mult[N_DIMS];
  key_t hc_key;

  int axis_overflows = 0; // branchless tally of int32 cell-index overflows for this point
  for (uint8_t i = 0; i < N_DIMS; ++i)
  {
    hc_key.idx[i] = get_axis_interval_index_low_mult_unbounded<value_t>(
        point[i],
        this->axes_origin_internal[i],
        this->axes_step_internal[i],
        this->axes_step_inv_internal[i],
        &axis_low[i], &mult[i], &axis_overflows);
  }
  this->report_axis_index_overflows(static_cast<uint64_t>(axis_overflows),
                                    this->axes_origin, this->axes_step);

  const hypercube_data_t &hc = this->get_hypercube_data(hc_key);

  interpolate_point_with_derivatives<value_t, N_DIMS, N_OPS>(
      point.data(), hc.data(), &axis_low[0], &mult[0],
      this->axes_step_inv_internal.data(),
      values.data(), &derivatives[0]);

  return 0;
}

// ─── batch materialization ─────────────────────────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::evaluate_points(
    const std::vector<key_t> &point_keys)
{
  if (this->timer) this->timer->node["body generation"].node["point generation"].start();

  const size_t n_missing = point_keys.size();

  std::vector<double> batch_coords(n_missing * N_DIMS);
  point_coordinates_t local_coords(N_DIMS);
  for (size_t i = 0; i < n_missing; ++i)
  {
    this->get_point_coordinates_from_key(point_keys[i], local_coords);
    std::copy(local_coords.begin(), local_coords.end(),
              batch_coords.begin() + i * N_DIMS);
  }

  std::vector<double> batch_values(n_missing * N_OPS);
  this->supporting_point_evaluator->evaluate_batch(
      batch_coords, static_cast<int>(n_missing), batch_values, N_OPS);

  for (size_t i = 0; i < n_missing; ++i)
  {
    const key_t &pt_key = point_keys[i];
    point_data_t new_point;
    for (int op = 0; op < N_OPS; op++)
    {
      double val = batch_values[i * N_OPS + op];
      new_point[op] = val;
      // isfinite (not just isnan): an inf operator poisons every hypercube
      // touching this point just like a nan does (inf * 0-weight = nan).
      if (!std::isfinite(val))
      {
        printf("OBL generation warning: non-finite operator detected! Operator %d for point (", op);
        for (int a = 0; a < N_DIMS; a++)
        {
          printf("%lf, ", batch_coords[i * N_DIMS + a]);
        }
        printf(") is %lf\n", val);
      }
    }
    point_data.emplace(pt_key, new_point);
    // Mark for append-only cache flush after this new point is materialized.
    dirty_point_data.insert(pt_key);
    // Stamp the point with the current batch-interpolation (nonlinear-iteration) index.
    dirty_point_epochs[pt_key] = eval_index;
    this->n_points_used++;
  }

  if (this->timer) this->timer->node["body generation"].node["point generation"].stop();
}

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::materialize_missing_cache(
    const std::vector<key_t> &missing_hc)
{
  // Phase 2a: collect all unique missing supporting-point keys.
  std::vector<key_t> all_point_keys;
  static const uint32_t N_VERTS = (1u << N_DIMS);
  all_point_keys.reserve(missing_hc.size() * N_VERTS);

  hypercube_vertex_keys_t hc_vertices;
  for (size_t h = 0; h < missing_hc.size(); ++h)
  {
    this->get_hypercube_vertex_keys(missing_hc[h], hc_vertices);
    for (uint32_t v = 0; v < N_VERTS; ++v)
    {
      if (point_data.find(hc_vertices[v]) == point_data.end())
      {
        all_point_keys.push_back(hc_vertices[v]);
      }
    }
  }

  // Deduplicate
  std::sort(all_point_keys.begin(), all_point_keys.end());
  all_point_keys.erase(std::unique(all_point_keys.begin(), all_point_keys.end()),
                       all_point_keys.end());

  // Phase 2b: batch-evaluate missing points
  if (!all_point_keys.empty())
  {
    point_data.reserve(point_data.size() + all_point_keys.size());
    evaluate_points(all_point_keys);
  }

  // Phase 2c: assemble missing hypercube payloads in parallel from the now-complete
  // point cache. The serial Phase 2b insertion loop above is the last point_data
  // mutation before this OpenMP region; keep Phase 2c read-only unless point_data
  // synchronization is introduced.
  if (this->timer) this->timer->node["body generation"].node["hypercube generation"].start();

  std::vector<std::pair<key_t, hypercube_data_t>> new_hc_entries(missing_hc.size());

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (missing_hc.size() >= interpolator_omp_min_batch)
#endif
  for (int h = 0; h < static_cast<int>(missing_hc.size()); ++h)
  {
    hypercube_vertex_keys_t vk;
    this->get_hypercube_vertex_keys(missing_hc[h], vk);

    hypercube_data_t payload;
    for (uint32_t v = 0; v < N_VERTS; ++v)
    {
      const point_data_t &p_data = point_data.at(vk[v]);
      for (int op = 0; op < N_OPS; op++)
      {
        payload[v * N_OPS + op] = p_data[op];
      }
    }
    new_hc_entries[h] = std::make_pair(missing_hc[h], std::move(payload));
  }

  // Serial commit
  hypercube_data.reserve(hypercube_data.size() + missing_hc.size());
  for (auto &entry : new_hc_entries)
  {
    hypercube_data.emplace(entry.first, std::move(entry.second));
  }

  if (this->timer) this->timer->node["body generation"].node["hypercube generation"].stop();
}

// ─── derived-cache bounding (LRU eviction of hypercube payloads) ────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::clear_hypercube_data()
{
  // Swap-with-empty so the 130 KiB payloads are actually returned to the allocator.
  // point_data and the on-disk cache are untouched.
  std::unordered_map<key_t, hypercube_data_t, key_hash_t>().swap(hypercube_data);
  std::unordered_map<key_t, uint64_t, key_hash_t>().swap(hc_last_used);
}

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
void multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::evict_hypercubes()
{
  if (hypercube_cap == 0 || hypercube_data.size() <= hypercube_cap)
    return;

  if (this->timer) this->timer->node["body generation"].node["hypercube eviction"].start();

  // Keep ~90% of the cap (hysteresis) so eviction amortizes over many batches.
  const size_t target = static_cast<size_t>(0.9 * static_cast<double>(hypercube_cap));

  // Snapshot (last_used_epoch, key) for every cached hypercube (function-local).
  std::vector<std::pair<uint64_t, key_t>> scratch;
  scratch.reserve(hypercube_data.size());
  for (const auto &kv : hypercube_data)
  {
    uint64_t stamp = 0;
    auto it = hc_last_used.find(kv.first);
    if (it != hc_last_used.end())
      stamp = it->second;
    scratch.emplace_back(stamp, kv.first);
  }

  // Move the (size - target) least-recently-used entries to the front (O(n)).
  const size_t n_evict = scratch.size() - target;
  std::nth_element(
      scratch.begin(), scratch.begin() + n_evict, scratch.end(),
      [](const std::pair<uint64_t, key_t> &a, const std::pair<uint64_t, key_t> &b)
      { return a.first < b.first; });

  for (size_t i = 0; i < n_evict; ++i)
  {
    if (scratch[i].first == eval_index) continue; // never drop the live batch
    hypercube_data.erase(scratch[i].second);
    hc_last_used.erase(scratch[i].second);
  }

  if (this->timer) this->timer->node["body generation"].node["hypercube eviction"].stop();
}

// ─── batch interpolation (multi-index path) ────────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
int multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::interpolate_with_derivatives(
    const std::vector<double> &points, const std::vector<int> &points_idxs,
    std::vector<double> &values, std::vector<double> &derivatives)
{
  const size_t n_cells = points_idxs.size();
  if (n_cells == 0)
    return 0;

  // One batch interpolation call == one nonlinear-iteration assembly of this operator
  // set: advance the epoch stamp applied to points materialized during this call.
  eval_index++;

  // Phase 1: parallel computation of multi-index hypercube key for every requested cell.
  if (this->timer) this->timer->node["body generation"].node["cache lookup"].start();

  std::vector<key_t> hc_keys(n_cells);

  // Branchless per-axis int32 overflow tally, summed across threads via OpenMP
  // reduction (each cell increments a per-iteration stack local, added into the
  // reduction variable) so the hot loop stays lock-free. Reported once, off the loop,
  // below. This is the canonical index computation for the batch; the Phase-3
  // re-computation and the get_hypercube_data path deliberately do NOT count, to
  // avoid double-tallying the same cells.
  long long batch_overflows = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+ : batch_overflows) if (n_cells >= interpolator_omp_min_batch)
#endif
  for (int p = 0; p < static_cast<int>(n_cells); p++)
  {
    int offset = points_idxs[p];
    key_t hc_key;
    int cell_overflows = 0;
    for (uint8_t i = 0; i < N_DIMS; ++i)
    {
      const size_t coord_index = static_cast<size_t>(offset) * N_DIMS + i;
      hc_key.idx[i] = get_axis_interval_index_unbounded<value_t>(
          points[coord_index],
          this->axes_origin_internal[i],
          this->axes_step_inv_internal[i],
          &cell_overflows);
    }
    batch_overflows += cell_overflows;
    hc_keys[p] = hc_key;
  }

  this->report_axis_index_overflows(static_cast<uint64_t>(batch_overflows),
                                    this->axes_origin, this->axes_step);

  // Collect unique missing hypercube keys
  std::vector<key_t> unique_hc(hc_keys.begin(), hc_keys.end());
  std::sort(unique_hc.begin(), unique_hc.end());
  unique_hc.erase(std::unique(unique_hc.begin(), unique_hc.end()), unique_hc.end());

  std::vector<key_t> missing_hc;
  missing_hc.reserve(unique_hc.size());
  for (const auto &k : unique_hc)
  {
    if (hypercube_data.find(k) == hypercube_data.end())
      missing_hc.push_back(k);
  }

  if (this->timer) this->timer->node["body generation"].node["cache lookup"].stop();

  // Phase 2: materialize missing cache entries
  if (!missing_hc.empty())
  {
    if (this->timer) this->timer->node["body generation"].start();
    materialize_missing_cache(missing_hc);
    if (this->timer) this->timer->node["body generation"].stop();
  }

  // Refresh LRU recency for every hypercube touched this batch (cached + just
  // materialized) so eviction below keeps the live working set. eval_index advanced above.
  if (hypercube_cap != 0)
    for (const auto &k : unique_hc)
      hc_last_used[k] = eval_index;

  // Phase 3: parallel read-only interpolation with thread-local workspace.
  static const uint32_t N_VERTS = (1u << N_DIMS);
  static const size_t workspace_size = (2 * N_VERTS - 1) * N_OPS;

#ifdef _OPENMP
#pragma omp parallel if (n_cells >= interpolator_omp_min_batch)
#endif
  {
    std::vector<value_t> workspace(workspace_size);

#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int p = 0; p < static_cast<int>(n_cells); p++)
    {
      int offset = points_idxs[p];
      const double *point = points.data() + offset * N_DIMS;
      double *vals = values.data() + offset * N_OPS;
      double *ders = derivatives.data() + offset * N_OPS * N_DIMS;

      value_t axis_low[N_DIMS];
      value_t mult[N_DIMS];
      for (int i = 0; i < N_DIMS; ++i)
      {
        get_axis_interval_index_low_mult_unbounded<value_t>(
            point[i],
            this->axes_origin_internal[i],
            this->axes_step_internal[i],
            this->axes_step_inv_internal[i],
            &axis_low[i], &mult[i]);
      }

      const hypercube_data_t &hc = hypercube_data.at(hc_keys[p]);

      interpolate_point_with_derivatives_ws<value_t, N_DIMS, N_OPS>(
          point, hc.data(), axis_low, mult,
          this->axes_step_inv_internal.data(),
          workspace.data(),
          vals, ders);
    }
  }

  // Bound the derived hypercube cache (LRU by batch epoch). Single-threaded here:
  // the parallel read region above has joined, and the kernel copied each hypercube
  // into its thread-local workspace, so no reader holds a reference into hypercube_data.
  if (hypercube_cap != 0)
    evict_hypercubes();

  return 0;
}

// ─── adjoint of interpolation ───────────────────────────────────────────────────

template <typename value_t, uint8_t N_DIMS, uint16_t N_OPS>
int multilinear_adaptive_cpu_interpolator<value_t, N_DIMS, N_OPS>::accumulate_operator_gradient(
    const std::vector<double> &states, const std::vector<int> &states_idxs,
    const std::vector<double> &gradient)
{
  // The transpose of the Phase-3 kernel above. That one reads the 2^N_DIMS vertex values
  // and contracts them with the multilinear weights to make one cell value; this one takes
  // one cell gradient and scatters it back over the same vertices with the same weights.
  // Both must therefore compute the weights identically -- hence the axis-index call and
  // the MSB-first bit order below are taken from the kernel and from
  // `get_hypercube_vertex_keys` rather than re-derived.
  //
  // Deliberately serial. The forward kernel parallelises because each cell writes its own
  // output slot; here many cells write the same supporting point, so a parallel version
  // would need atomics or per-thread maps for a loop that costs microseconds against the
  // linear solve it sits next to.
  static const uint32_t N_VERTS = (1u << N_DIMS);

  for (size_t p = 0; p < states_idxs.size(); p++)
  {
    const int offset = states_idxs[p];
    const double *state = states.data() + static_cast<size_t>(offset) * N_DIMS;
    const double *grad = gradient.data() + static_cast<size_t>(offset) * N_OPS;

    // Skip cells carrying no gradient -- the common case when a single operator block is
    // being differentiated, and it keeps `op_gradient` to the points that contribute.
    bool any = false;
    for (uint16_t op = 0; op < N_OPS && !any; ++op)
      any = (grad[op] != 0.0);
    if (!any)
      continue;

    key_t hc_key;
    value_t axis_low[N_DIMS];
    value_t mult[N_DIMS];
    for (uint8_t i = 0; i < N_DIMS; ++i)
    {
      hc_key.idx[i] = get_axis_interval_index_low_mult_unbounded<value_t>(
          state[i],
          this->axes_origin_internal[i],
          this->axes_step_internal[i],
          this->axes_step_inv_internal[i],
          &axis_low[i], &mult[i]);
    }

    hypercube_vertex_keys_t vertex_keys;
    this->get_hypercube_vertex_keys(hc_key, vertex_keys);

    for (uint32_t v = 0; v < N_VERTS; ++v)
    {
      // weight_v = prod_i (bit_i ? mult_i : 1 - mult_i), bits MSB-first over the axes
      value_t weight = 1.0;
      for (uint8_t i = 0; i < N_DIMS; ++i)
      {
        const uint32_t bit = (v >> (N_DIMS - 1 - i)) & 1u;
        weight *= bit ? mult[i] : (static_cast<value_t>(1.0) - mult[i]);
      }
      if (weight == 0.0)
        continue;

      auto item = op_gradient.find(vertex_keys[v]);
      if (item == op_gradient.end())
      {
        std::array<value_t, N_OPS> zero;
        zero.fill(0.0);
        item = op_gradient.emplace(vertex_keys[v], zero).first;
      }
      for (uint16_t op = 0; op < N_OPS; ++op)
        item->second[op] += weight * static_cast<value_t>(grad[op]);
    }
  }

  return 0;
}
