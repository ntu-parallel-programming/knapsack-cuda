// Host launchers of the cuda_v3 grid kernels (cooperative launches).
// Same Python signatures as the emulated entry points in dp_emulate_v3.cpp.
//
// A cooperative launch deadlocks if its blocks cannot all be resident, so every
// launch is preceded by a capacity check: batch * tiles must not exceed the
// occupancy-based number of resident blocks (the minimum over the four grid
// kernels), and an oversize request raises instead of launching.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <tuple>
#include <vector>

#include "dp_kernels_v3.cuh"

namespace kc_cuda {

namespace {

int64_t slot_bytes(int threads, int64_t itemsize) { return kc::round16(2 * ((threads + 31) / 32) * itemsize); }

template <class T>
int64_t compute_capacity(int device, int threads) {
  int cooperative = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
  if (!cooperative) return 0;
  int sms = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const size_t shared = static_cast<size_t>(slot_bytes(threads, sizeof(T)));
  const void* kernels[] = {reinterpret_cast<const void*>(&kc::value_grid_kernel<T>),
                           reinterpret_cast<const void*>(&kc::layer_grid_kernel<T>),
                           reinterpret_cast<const void*>(&kc::vdot_grid_kernel<T>),
                           reinterpret_cast<const void*>(&kc::vjp_back_grid_kernel<T>)};
  int64_t capacity = -1;
  for (const void* kernel : kernels) {
    int per_sm = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, shared));
    const int64_t total = static_cast<int64_t>(per_sm) * sms;
    capacity = capacity < 0 ? total : std::min(capacity, total);
  }
  return std::max<int64_t>(capacity, 0);
}

// Resident blocks of the grid kernels for (device, threads, itemsize), cached.
int64_t capacity_for(int device, int threads, int64_t itemsize) {
  static std::mutex mutex;
  static std::map<std::tuple<int, int, int64_t>, int64_t> cache;
  const auto key = std::make_tuple(device, threads, itemsize);
  {
    std::lock_guard<std::mutex> lock(mutex);
    const auto found = cache.find(key);
    if (found != cache.end()) return found->second;
  }
  const int64_t capacity = itemsize == 4 ? compute_capacity<float>(device, threads)
                                         : compute_capacity<double>(device, threads);
  std::lock_guard<std::mutex> lock(mutex);
  cache[key] = capacity;
  return capacity;
}

void check_grid(const at::Tensor& like, int64_t batch, int64_t threads, int64_t tiles) {
  TORCH_CHECK(threads >= 32 && threads <= KC_MAX_BLOCK && threads % 32 == 0,
              "grid launches need a multiple of 32 threads per block, up to 1024");
  TORCH_CHECK(tiles >= 1, "a grid launch needs at least one block per instance");
  const int64_t capacity = capacity_for(like.get_device(), static_cast<int>(threads), like.element_size());
  TORCH_CHECK(batch * tiles <= capacity, "grid of ", batch * tiles, " blocks exceeds the ", capacity,
              " blocks that can be resident at once (cooperative launch); use fewer tiles");
}

void launch(const void* kernel, int64_t blocks, int64_t threads, int64_t shared, void** args) {
  C10_CUDA_CHECK(cudaLaunchCooperativeKernel(kernel, dim3(static_cast<unsigned>(blocks)),
                                             dim3(static_cast<unsigned>(threads)), args,
                                             static_cast<size_t>(shared), c10::cuda::getCurrentCUDAStream()));
}

void check_cuda(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be a contiguous CUDA tensor");
}

void check_weights(const at::Tensor& weights, int64_t batch, int64_t n) {
  check_cuda(weights, "weights");
  TORCH_CHECK(weights.scalar_type() == at::kLong, "weights must be int64");
  TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch && weights.size(1) == n, "weights must be (B, n)");
}

template <class T>
void reduce(const at::Tensor& partials, int64_t tiles, at::Tensor& out) {
  const int64_t count = out.numel();
  if (count == 0) return;
  const int threads = 256;
  kc::reduce_partials_kernel<T><<<(count + threads - 1) / threads, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      partials.data_ptr<T>(), static_cast<int>(tiles), count, out.data_ptr<T>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<at::Tensor> value_v3(at::Tensor theta, at::Tensor weights, int64_t capacity, double gamma,
                                 int64_t constraint, int64_t regularizer, int64_t threads, int64_t tiles) {
  check_cuda(theta, "theta");
  TORCH_CHECK(theta.dim() == 2, "theta must be (B, n)");
  int64_t batch = theta.size(0), n = theta.size(1), C = capacity;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(theta.device());
  auto Q = at::empty({batch, n + 1, C + 1}, theta.options());
  auto v_final = at::empty({batch}, theta.options());
  if (batch == 0) return {v_final, Q};
  check_grid(theta, batch, threads, tiles);
  auto scratch = at::empty({batch * 2 * (C + 1)}, theta.options());
  AT_DISPATCH_FLOATING_TYPES(theta.scalar_type(), "kc_value_v3", [&] {
    const scalar_t* th = theta.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t g = static_cast<scalar_t>(gamma);
    int cons = static_cast<int>(constraint), reg = static_cast<int>(regularizer), t = static_cast<int>(tiles);
    scalar_t* q = Q.data_ptr<scalar_t>();
    scalar_t* vf = v_final.data_ptr<scalar_t>();
    scalar_t* scr = scratch.data_ptr<scalar_t>();
    void* args[] = {&th, &w, &n, &C, &g, &cons, &reg, &q, &vf, &scr, &t};
    launch(reinterpret_cast<const void*>(&kc::value_grid_kernel<scalar_t>), batch * tiles, threads,
           slot_bytes(static_cast<int>(threads), sizeof(scalar_t)), args);
  });
  return {v_final, Q};
}

at::Tensor layer_v3(at::Tensor Q, at::Tensor weights, int64_t threads, int64_t tiles) {
  check_cuda(Q, "Q");
  TORCH_CHECK(Q.dim() == 3, "Q must be (B, n+1, C+1)");
  int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1;
  check_weights(weights, batch, n);
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto y = at::empty({batch, n}, Q.options());
  if (batch == 0) return y;
  check_grid(Q, batch, threads, tiles);
  auto scratch = at::empty({batch * 2 * (C + 1)}, Q.options());
  auto partials = at::empty({std::max<int64_t>(batch * n * tiles, 1)}, Q.options());
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_layer_v3", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    scalar_t* part = partials.data_ptr<scalar_t>();
    scalar_t* scr = scratch.data_ptr<scalar_t>();
    int t = static_cast<int>(tiles);
    void* args[] = {&q, &w, &n, &C, &part, &scr, &t};
    launch(reinterpret_cast<const void*>(&kc::layer_grid_kernel<scalar_t>), batch * tiles, threads,
           slot_bytes(static_cast<int>(threads), sizeof(scalar_t)), args);
    reduce<scalar_t>(partials, tiles, y);
  });
  return y;
}

at::Tensor vjp_v3(at::Tensor Q, at::Tensor weights, at::Tensor z, double gamma, int64_t regularizer, int64_t threads,
                  int64_t tiles) {
  check_cuda(Q, "Q");
  check_cuda(z, "z");
  TORCH_CHECK(Q.dim() == 3, "Q must be (B, n+1, C+1)");
  int64_t batch = Q.size(0), n = Q.size(1) - 1, C = Q.size(2) - 1;
  check_weights(weights, batch, n);
  TORCH_CHECK(z.dim() == 2 && z.size(0) == batch && z.size(1) == n && z.scalar_type() == Q.scalar_type(),
              "z must be (B, n) with the dtype of Q");
  const at::cuda::OptionalCUDAGuard guard(Q.device());
  auto out = at::empty({batch, n}, Q.options());
  if (batch == 0) return out;
  check_grid(Q, batch, threads, tiles);
  auto Vd = at::empty_like(Q);
  auto scratch = at::empty({batch * 4 * (C + 1)}, Q.options());
  auto partials = at::empty({std::max<int64_t>(batch * n * tiles, 1)}, Q.options());
  AT_DISPATCH_FLOATING_TYPES(Q.scalar_type(), "kc_vjp_v3", [&] {
    const scalar_t* q = Q.data_ptr<scalar_t>();
    const int64_t* w = weights.data_ptr<int64_t>();
    const scalar_t* zz = z.data_ptr<scalar_t>();
    scalar_t* vd = Vd.data_ptr<scalar_t>();
    scalar_t* part = partials.data_ptr<scalar_t>();
    scalar_t* scr = scratch.data_ptr<scalar_t>();
    scalar_t g = static_cast<scalar_t>(gamma);
    int reg = static_cast<int>(regularizer), t = static_cast<int>(tiles);
    const int64_t shared = slot_bytes(static_cast<int>(threads), sizeof(scalar_t));
    void* forward[] = {&q, &w, &zz, &n, &C, &vd, &scr, &t};
    launch(reinterpret_cast<const void*>(&kc::vdot_grid_kernel<scalar_t>), batch * tiles, threads, shared, forward);
    const scalar_t* vd_in = vd;
    void* backward[] = {&q, &vd_in, &w, &zz, &n, &C, &g, &reg, &part, &scr, &t};
    launch(reinterpret_cast<const void*>(&kc::vjp_back_grid_kernel<scalar_t>), batch * tiles, threads, shared,
           backward);
    reduce<scalar_t>(partials, tiles, out);
  });
  return out;
}

// Blocks of `threads` threads that can be resident at once for the grid kernels (0 without cooperative launch).
int64_t grid_capacity(int64_t threads, int64_t itemsize) {
  TORCH_CHECK(itemsize == 4 || itemsize == 8, "itemsize must be 4 or 8");
  int device = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  return capacity_for(device, static_cast<int>(threads), itemsize);
}

}  // namespace kc_cuda
