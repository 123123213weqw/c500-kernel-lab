// Standalone C500 experiment: preserve the profiled MACA mean lane order.
#include <mc_runtime.h>
#include <common/maca_bfloat16.h>
#include <cstdint>

namespace {
using Bf = maca_bfloat16;
constexpr int kColumns = 5120;
constexpr int kLanes = 64;
constexpr int kVector = 4;

struct alignas(8) Four {
  Bf v[kVector];
};

template <int kRows, bool HasResidual, bool Full>
__global__ void norm(const Four* x, const Four* res, const Four* w, Four* out,
                     Four* res_out, float* variance, int m, float eps) {
  const int row = blockIdx.x * kRows + threadIdx.y;
  if (row >= m) return;
  const int lane = threadIdx.x;
  const int start = row * (kColumns / kVector);
  float total = 0.0f;
  // The installed mean is one 64-lane wave per row, with groups of four
  // consumed sequentially, then increasing-distance shuffle additions.
  for (int j = lane; j < kColumns / kVector; j += kLanes) {
    Four a = x[start + j];
    Four r;
    if constexpr (HasResidual) r = res[start + j];
    Four residual_frag;
#pragma unroll
    for (int k = 0; k < kVector; ++k) {
      float t = static_cast<float>(a.v[k]);
      if constexpr (HasResidual) t = __fadd_rn(t, static_cast<float>(r.v[k]));
      // The stock route materializes every FP32 square before mean. Explicit
      // round-to-nearest operations prevent contractor differences in t*t+sum.
      const float square = __fmul_rn(t,t);
      total = __fadd_rn(total,square);
      if constexpr (HasResidual && !Full) residual_frag.v[k] = static_cast<Bf>(t);
    }
    if constexpr (HasResidual && !Full) res_out[start + j] = residual_frag;
  }
#pragma unroll
  for (int delta = 1; delta < kLanes; delta *= 2) {
    total = __fadd_rn(total,__shfl_down_sync(UINT64_MAX, total, delta, kLanes));
  }
  const float mean = __fmul_rn(total,1.0f / kColumns);
  if constexpr (!Full) {
    if (lane == 0) variance[row] = mean;
    return;
  }
  const float s = rsqrtf(__fadd_rn(__shfl_sync(UINT64_MAX, mean, 0, kLanes),eps));
  for (int j = lane; j < kColumns / kVector; j += kLanes) {
    Four a = x[start + j];
    Four ww = w[j], rr, yy, rp;
    if constexpr (HasResidual) rr = res[start + j];
#pragma unroll
    for (int k = 0; k < kVector; ++k) {
      float t = static_cast<float>(a.v[k]);
      if constexpr (HasResidual) {
        t = __fadd_rn(t,static_cast<float>(rr.v[k]));
        rp.v[k] = static_cast<Bf>(t);
      }
      yy.v[k] = static_cast<Bf>(__fmul_rn(__fmul_rn(t,s),
                                        __fadd_rn(1.0f,static_cast<float>(ww.v[k]))));
    }
    out[start + j] = yy;
    if constexpr (HasResidual) res_out[start + j] = rp;
  }
}

bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) % 8 == 0); }

template <int kRows>
void call(bool has_res, bool full, const void* x, const void* res, const void* w,
          void* out, void* res_out, float* variance, int m, float eps, mcStream_t s) {
  const dim3 grid((m + kRows - 1) / kRows);
  const dim3 threads(kLanes, kRows, 1);
  auto a = static_cast<const Four*>(x);
  auto r = static_cast<const Four*>(res);
  auto ww = static_cast<const Four*>(w);
  auto y = static_cast<Four*>(out);
  auto ro = static_cast<Four*>(res_out);
  if (has_res) {
    if (full) norm<kRows,true,true><<<grid,threads,0,s>>>(a,r,ww,y,ro,variance,m,eps);
    else norm<kRows,true,false><<<grid,threads,0,s>>>(a,r,ww,y,ro,variance,m,eps);
  } else {
    if (full) norm<kRows,false,true><<<grid,threads,0,s>>>(a,r,ww,y,ro,variance,m,eps);
    else norm<kRows,false,false><<<grid,threads,0,s>>>(a,r,ww,y,ro,variance,m,eps);
  }
}
}  // namespace

extern "C" int c500_gemma_wave(const void* x, const void* res, const void* w,
    void* out, void* res_out, float* variance, int rows, int packed_rows,
    int full, float eps, void* stream) {
  if (rows < 256 || rows > 4096 || !aligned(x) || eps != 1e-6f ||
      (full != 0 && full != 1) ||
      (res && (!aligned(res) || !aligned(res_out))) ||
      (full ? (!aligned(w) || !aligned(out)) : !aligned(variance))) return -1;
  const auto s = reinterpret_cast<mcStream_t>(stream);
  if (packed_rows == 4) call<4>(res,full,x,res,w,out,res_out,variance,rows,eps,s);
  else if (packed_rows == 8) call<8>(res,full,x,res,w,out,res_out,variance,rows,eps,s);
  else return -2;
  return static_cast<int>(mcGetLastError());
}
