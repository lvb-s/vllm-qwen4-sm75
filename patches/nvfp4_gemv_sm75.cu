// SPDX-License-Identifier: Apache-2.0
// Weight-only NVFP4 GEMV for SM75 tensor cores (mma.sync m16n8k8, fp32 accumulate).
//
// Packed layout (built by nvfp4_gemv.repack): weight tile (rt, kc) = 16 rows x 64 k is
// 32 lanes x int4. Lane = g * 4 + c holds rows rt*16 + g and rt*16 + g + 8 for
// k = kc*64 + c*16 + 2*j + h (mma step j = 0..7, h = 0..1); word i covers steps 2i, 2i+1,
// pair p = (j & 1) * 2 + (row g + 8) sits at nibbles 4p (h = 0) and 16 + 4p (h = 1).
// So a lane's activations are 16 contiguous halves and its block scale is fixed per
// tile: scales are uint16 per lane = (e4m3 of row g, e4m3 of row g + 8) for group c.
#include <algorithm>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <torch/library.h>
#include <torch/all.h>

namespace {

template <int P>
__device__ __forceinline__ uint32_t deq(uint32_t w) {
  // E2M1 code -> fp16 bits (code << 9 with sign moved to bit 15) = value * 2^-14.
  uint32_t x = P == 3 ? (w >> 3) : (w << (9 - 4 * P));
  return (x & 0x0E000E00u) | ((x << 3) & 0x80008000u);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

__device__ __forceinline__ uint32_t scale2(uint32_t e4m3) {
  // E4M3 -> fp16 bits = s * 2^-8 in both halves, times 2^15 -> s * 2^7 (exact, <= 57344).
  uint32_t b = (e4m3 & 0x7Fu) << 7;
  return hmul2(b | (b << 16), 0x78007800u);
}

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

template <int MT, int KW, int UNROLL>
__global__ void __launch_bounds__(KW * 32) gemv_kernel(
    const half* __restrict__ x, int M, int ldx, const int4* __restrict__ w,
    const uint16_t* __restrict__ s, const float* __restrict__ g,
    const half* __restrict__ bias, half* __restrict__ out, int ldo, int N, int KC) {
  const int rt = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int gq = lane >> 2, c = lane & 3;
  const int tok0 = blockIdx.y * 8 * MT;
  x += (size_t)tok0 * ldx;
  out += (size_t)tok0 * ldo;
  M -= tok0;

  float acc[MT][4];
#pragma unroll
  for (int t = 0; t < MT; ++t)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[t][r] = 0.f;

  const int4* wp = w + (size_t)rt * KC * 32 + lane;
  const uint16_t* sp = s + (size_t)rt * KC * 32 + lane;
  const int4* xp[MT];
  bool xv[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    const int tok = gq + 8 * t;
    xv[t] = tok < M;
    xp[t] = reinterpret_cast<const int4*>(x + (size_t)(xv[t] ? tok : 0) * ldx + c * 16);
  }

  for (int kc0 = warp; kc0 < KC; kc0 += KW * UNROLL) {
    int4 wv[UNROLL];
    uint32_t sv[UNROLL];
    int4 xa[UNROLL][MT][2];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int kc = kc0 + u * KW;
      const bool ok = kc < KC;
      wv[u] = ok ? __ldcs(wp + (size_t)kc * 32) : make_int4(0, 0, 0, 0);
      sv[u] = ok ? __ldg(sp + (size_t)kc * 32) : 0u;
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        const bool xo = ok && xv[t];
        xa[u][t][0] = xo ? __ldg(xp[t] + kc * 8) : make_int4(0, 0, 0, 0);
        xa[u][t][1] = xo ? __ldg(xp[t] + kc * 8 + 1) : make_int4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const uint32_t s0 = scale2(sv[u]), s1 = scale2(sv[u] >> 8);
      const uint32_t wd[4] = {(uint32_t)wv[u].x, (uint32_t)wv[u].y, (uint32_t)wv[u].z,
                              (uint32_t)wv[u].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a00 = hmul2(deq<0>(wd[i]), s0), a01 = hmul2(deq<1>(wd[i]), s1);
        const uint32_t a10 = hmul2(deq<2>(wd[i]), s0), a11 = hmul2(deq<3>(wd[i]), s1);
#pragma unroll
        for (int t = 0; t < MT; ++t) {
          const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xa[u][t][i >> 1]);
          mma(acc[t], a00, a01, xw[(i & 1) * 2]);
          mma(acc[t], a10, a11, xw[(i & 1) * 2 + 1]);
        }
      }
    }
  }

  if constexpr (KW > 1) {
    __shared__ float red[KW - 1][MT * 4][32];
    if (warp > 0) {
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) red[warp - 1][t * 4 + r][lane] = acc[t][r];
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int v = 0; v < KW - 1; ++v)
#pragma unroll
      for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int r = 0; r < 4; ++r) acc[t][r] += red[v][t * 4 + r][lane];
  }

  const float gs = __ldg(g) * 128.f;
  const int row0 = rt * 16 + gq;
  float b0 = 0.f, b1 = 0.f;
  if (bias != nullptr) {
    b0 = __half2float(bias[row0]);
    b1 = __half2float(bias[row0 + 8]);
  }
#pragma unroll
  for (int t = 0; t < MT; ++t) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tok = t * 8 + c * 2 + h;
      if (tok < M) {
        out[(size_t)tok * ldo + row0] = __float2half(acc[t][h] * gs + b0);
        out[(size_t)tok * ldo + row0 + 8] = __float2half(acc[t][2 + h] * gs + b1);
      }
    }
  }
}

__global__ void dequant_kernel(const int4* __restrict__ w, const uint16_t* __restrict__ s,
                               const float* __restrict__ g, half* __restrict__ out, int K,
                               int KC, int tiles) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tiles * 32) return;
  const int lane = idx & 31, tile = idx >> 5;
  const int rt = tile / KC, kc = tile % KC;
  const int gq = lane >> 2, c = lane & 3;
  const int4 wv = w[idx];
  const uint32_t sv = s[idx];
  const float gs = __ldg(g) * 128.f;
  const float s0 = __half2float(__ushort_as_half((uint16_t)scale2(sv))) * gs;
  const float s1 = __half2float(__ushort_as_half((uint16_t)scale2(sv >> 8))) * gs;
  const uint32_t wd[4] = {(uint32_t)wv.x, (uint32_t)wv.y, (uint32_t)wv.z, (uint32_t)wv.w};
  __align__(16) half r0[16];
  __align__(16) half r1[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t q[4] = {deq<0>(wd[i]), deq<1>(wd[i]), deq<2>(wd[i]), deq<3>(wd[i])};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int j = 2 * i + (p >> 1);
      half* dst = (p & 1) ? r1 : r0;
      const float sc = (p & 1) ? s1 : s0;
      dst[2 * j] = __float2half(__half2float(__ushort_as_half((uint16_t)q[p])) * sc);
      dst[2 * j + 1] = __float2half(__half2float(__ushort_as_half((uint16_t)(q[p] >> 16))) * sc);
    }
  }
  const size_t base = (size_t)(rt * 16 + gq) * K + kc * 64 + c * 16;
  int4* o0 = reinterpret_cast<int4*>(out + base);
  int4* o1 = reinterpret_cast<int4*>(out + base + (size_t)8 * K);
  o0[0] = reinterpret_cast<int4*>(r0)[0];
  o0[1] = reinterpret_cast<int4*>(r0)[1];
  o1[0] = reinterpret_cast<int4*>(r1)[0];
  o1[1] = reinterpret_cast<int4*>(r1)[1];
}

template <int MT, int KW>
void launch_unroll(int unroll, dim3 grid, cudaStream_t st, const half* x, int M, int ldx,
                   const int4* w, const uint16_t* s, const float* g, const half* bias, half* out,
                   int N, int KC) {
  switch (unroll) {
#define CASE(U)                                                                         \
  case U:                                                                               \
    gemv_kernel<MT, KW, U><<<grid, KW * 32, 0, st>>>(x, M, ldx, w, s, g, bias, out, N, N, \
                                                     KC);                               \
    break;
    CASE(1) CASE(2) CASE(4)
#undef CASE
    default: TORCH_CHECK(false, "unroll must be 1, 2 or 4");
  }
}

template <int MT>
void launch_kw(int kw, int unroll, dim3 grid, cudaStream_t st, const half* x, int M, int ldx,
               const int4* w, const uint16_t* s, const float* g, const half* bias, half* out,
               int N, int KC) {
  // Shared-memory reduction is (kw - 1) * MT * 512 bytes; wide token tiles use fewer warps.
  if constexpr (MT >= 4) {
    kw = std::min(kw, 32 / MT);
    unroll = 1;
  }
  switch (kw) {
    case 2: launch_unroll<MT, 2>(unroll, grid, st, x, M, ldx, w, s, g, bias, out, N, KC); break;
    case 4: launch_unroll<MT, 4>(unroll, grid, st, x, M, ldx, w, s, g, bias, out, N, KC); break;
    case 8:
      if constexpr (MT <= 4)
        launch_unroll<MT, 8>(unroll, grid, st, x, M, ldx, w, s, g, bias, out, N, KC);
      break;
    case 16:
      if constexpr (MT <= 2)
        launch_unroll<MT, 16>(unroll, grid, st, x, M, ldx, w, s, g, bias, out, N, KC);
      break;
    default: TORCH_CHECK(false, "warps must be 2, 4, 8 or 16");
  }
}

torch::Tensor gemv(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s,
                   const torch::Tensor& g, const std::optional<torch::Tensor>& bias, int64_t n,
                   int64_t warps, int64_t unroll) {
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kHalf && x.stride(1) == 1);
  const int M = x.size(0), K = x.size(1);
  TORCH_CHECK(M >= 1, "gemv needs at least one row");
  TORCH_CHECK(n % 16 == 0 && K % 64 == 0);
  TORCH_CHECK(x.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0);
  TORCH_CHECK(w.numel() * w.element_size() == n * K / 2 && s.numel() * s.element_size() == n * K / 16);
  TORCH_CHECK(g.scalar_type() == at::kFloat);
  if (bias) TORCH_CHECK(bias->scalar_type() == at::kHalf && bias->numel() == n);
  const c10::cuda::OptionalCUDAGuard guard(x.device());
  auto out = torch::empty({M, n}, x.options());
  const int mt = M <= 8 ? 1 : M <= 16 ? 2 : M <= 32 ? 4 : 8;
  const dim3 grid(n / 16, (M + 8 * mt - 1) / (8 * mt));
  auto st = c10::cuda::getCurrentCUDAStream();
  auto* xp = reinterpret_cast<const half*>(x.data_ptr());
  auto* wp = reinterpret_cast<const int4*>(w.data_ptr());
  auto* sp = reinterpret_cast<const uint16_t*>(s.data_ptr());
  auto* bp = bias ? reinterpret_cast<const half*>(bias->data_ptr()) : nullptr;
  auto* op = reinterpret_cast<half*>(out.data_ptr());
  auto* gp = g.data_ptr<float>();
  const int ldx = x.stride(0);
  switch (mt) {
    case 1: launch_kw<1>(warps, unroll, grid, st, xp, M, ldx, wp, sp, gp, bp, op, n, K / 64); break;
    case 2: launch_kw<2>(warps, unroll, grid, st, xp, M, ldx, wp, sp, gp, bp, op, n, K / 64); break;
    case 4: launch_kw<4>(warps, unroll, grid, st, xp, M, ldx, wp, sp, gp, bp, op, n, K / 64); break;
    default: launch_kw<8>(warps, unroll, grid, st, xp, M, ldx, wp, sp, gp, bp, op, n, K / 64);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dequant(const torch::Tensor& w, const torch::Tensor& s, const torch::Tensor& g,
                      int64_t n, int64_t k) {
  TORCH_CHECK(n % 16 == 0 && k % 64 == 0 && g.scalar_type() == at::kFloat);
  const c10::cuda::OptionalCUDAGuard guard(w.device());
  auto out = torch::empty({n, k}, w.options().dtype(at::kHalf));
  const int tiles = (n / 16) * (k / 64);
  dequant_kernel<<<(tiles * 32 + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const int4*>(w.data_ptr()), reinterpret_cast<const uint16_t*>(s.data_ptr()),
      g.data_ptr<float>(), reinterpret_cast<half*>(out.data_ptr()), k, k / 64, tiles);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Tensor-core GEMV up to max_m rows, fp16 dequant + cuBLAS above. The branch lives here so
// torch.compile never traces a guard on the token count.
torch::Tensor linear(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& s,
                     const torch::Tensor& g, const std::optional<torch::Tensor>& bias, int64_t n,
                     int64_t warps, int64_t unroll, int64_t max_m) {
  TORCH_CHECK(x.dim() == 2);
  if (x.size(0) == 0) return torch::empty({0, n}, x.options());
  if (x.size(0) > max_m) return at::linear(x, dequant(w, s, g, n, x.size(1)), bias);
  const bool aligned = x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                       reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0;
  return gemv(aligned ? x : x.contiguous(), w, s, g, bias, n, warps, unroll);
}

}  // namespace

TORCH_LIBRARY(sm75_nvfp4, m) {
  m.def("gemv(Tensor x, Tensor w, Tensor s, Tensor g, Tensor? bias, int n, int warps, int unroll) -> Tensor");
  m.def("dequant(Tensor w, Tensor s, Tensor g, int n, int k) -> Tensor");
  m.def("linear(Tensor x, Tensor w, Tensor s, Tensor g, Tensor? bias, int n, int warps, int unroll, int max_m) -> Tensor");
}

TORCH_LIBRARY_IMPL(sm75_nvfp4, CUDA, m) {
  m.impl("gemv", &gemv);
  m.impl("dequant", &dequant);
  m.impl("linear", &linear);
}
