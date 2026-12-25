// DSA prefill on an eight-rank DCP group. The caller synchronizes the
// multicast buffers before each write and before reading a local replica.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <cub/block/block_radix_sort.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang::dsa_prefill_multicast {

constexpr int kRanks = 8;
constexpr int kThreads = 256;
constexpr int kKeyBytes = 128;
constexpr int kKeyVecs = kKeyBytes / sizeof(uint4);
constexpr int kPageRows = 64;
constexpr int kPageBytes = kPageRows * (kKeyBytes + sizeof(float));
constexpr int kItems = 8;
constexpr int kTopK = kThreads * kItems;
constexpr int kMaxRows = 16384;
constexpr int kMaxWidth = 524288;

SGL_DEVICE void multicast_vector(uint4* dst, uint4 value) {
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
               :
               : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}

// Each request restarts at rank zero. Eight lanes handle one 128-byte key,
// and lane zero also writes its scale at the corresponding global position.
// PageId=void uses already compacted keys and scales instead of a page table.
template <typename PageId>
__global__ void scatter_keys(
    const uint4* keys,
    const uint32_t* scales,
    const PageId* table,
    int64_t stride,
    const int32_t* lengths,
    uint4* dst,
    uint32_t* dst_scales,
    int rank) {
  const int request = blockIdx.y;
  const int local = (blockIdx.x * kThreads + threadIdx.x) / kKeyVecs;
  const int row = local * kRanks + rank;
  if (row >= lengths[request]) return;  // Never read a padding page ID.

  int base = 0;
  int local_base = 0;
  for (int j = 0; j < request; ++j) {
    base += lengths[j];
    if constexpr (std::is_void_v<PageId>) local_base += (lengths[j] + kRanks - 1 - rank) / kRanks;
  }
  int slot = local_base + local;
  if constexpr (!std::is_void_v<PageId>) {
    // The page contains all key vectors followed by a plane of FP32 scales.
    const int64_t page_id = table[request * stride + local / kPageRows];
    keys += page_id * (kPageBytes / sizeof(uint4));
    scales = reinterpret_cast<const uint32_t*>(keys + kPageRows * kKeyVecs);
    slot = local % kPageRows;
  }
  const int lane = threadIdx.x % kKeyVecs;
  multicast_vector(dst + (base + row) * kKeyVecs + lane, keys[slot * kKeyVecs + lane]);
  if (lane == 0) device::ptx::multimem_store_relaxed(dst_scales + base + row, scales[slot]);
}

// One CTA owns a row. Sort unsigned indices so -1 follows valid positions.
// The low 16 bits form a dense plane. The optional remaining 1, 2, or 4 bits
// share a word across 4, 2, or 1 lanes respectively, without crossing rows.
template <int Bits>
__global__ void order_and_pack(const uint4* src, uint4* dst, int start, int rows) {
  using Sort = cub::BlockRadixSort<uint32_t, kThreads, kItems>;
  __shared__ typename Sort::TempStorage storage;
  const int i = blockIdx.x * kThreads + threadIdx.x;
  const uint4 a = src[2 * i];
  const uint4 b = src[2 * i + 1];
  uint32_t x[kItems] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  Sort(storage).Sort(x, 0, Bits);

  const int index = start * kThreads + i;
  const uint4 low = make_uint4(
      (x[0] & 0xffffu) | (x[1] << 16),
      (x[2] & 0xffffu) | (x[3] << 16),
      (x[4] & 0xffffu) | (x[5] << 16),
      (x[6] & 0xffffu) | (x[7] << 16));
  multicast_vector(dst + index, low);
  if constexpr (Bits > 16) {
    constexpr int kHigh = Bits - 16;
    constexpr int kLanes = 4 / kHigh;
    uint32_t high = 0;
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
      high |= ((x[j] >> 16) & ((1u << kHigh) - 1)) << (j * kHigh);
    }
    if constexpr (kLanes >= 2) high |= __shfl_down_sync(0xffffffff, high, 1) << (kItems * kHigh);
    if constexpr (kLanes == 4) high |= __shfl_down_sync(0xffffffff, high, 2) << 16;
    if (threadIdx.x % kLanes == 0) {
      auto* plane = reinterpret_cast<uint32_t*>(dst + rows * kThreads);
      device::ptx::multimem_store_relaxed(plane + index / kLanes, high);
    }
  }
}

template <int Bits>
__global__ void unpack_indices(const uint4* src, uint4* dst) {
  constexpr int kHigh = Bits - 16;
  constexpr uint32_t kInvalid = (1u << Bits) - 1;
  const int index = blockIdx.x * kThreads + threadIdx.x;
  const uint4 low = src[index];
  const uint32_t words[4] = {low.x, low.y, low.z, low.w};
  uint32_t high = 0;
  if constexpr (Bits > 16) {
    constexpr int kLanes = 4 / kHigh;
    const auto* plane = reinterpret_cast<const uint32_t*>(src + gridDim.x * kThreads);
    high = plane[index / kLanes] >> ((index % kLanes) * kItems * kHigh);
  }
  uint32_t x[kItems];
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const uint32_t lo = (words[j / 2] >> (16 * (j % 2))) & 0xffffu;
    const uint32_t hi = (high >> (kHigh * j)) & ((1u << kHigh) - 1);
    const uint32_t value = lo | (hi << 16);
    x[j] = value == kInvalid ? ~0u : value;
  }
  dst[2 * index] = make_uint4(x[0], x[1], x[2], x[3]);
  dst[2 * index + 1] = make_uint4(x[4], x[5], x[6], x[7]);
}

__global__ void visible_indices(const int32_t* lengths, const int32_t* offsets, int4* dst) {
  const int row = blockIdx.x;
  const int count = lengths[row];
  const int base = offsets[row];
#pragma unroll
  for (int vec = threadIdx.x; vec < kTopK / 4; vec += kThreads) {
    const int c = vec * 4;
    dst[row * (kTopK / 4) + vec] = make_int4(
        c < count ? base + c : -1,
        c + 1 < count ? base + c + 1 : -1,
        c + 2 < count ? base + c + 2 : -1,
        c + 3 < count ? base + c + 3 : -1);
  }
}

using tvm::ffi::TensorView;

inline uint4* multicast_address(int64_t ptr) {
  host::RuntimeCheck(ptr != 0 && ptr % alignof(uint4) == 0, "Expected a non-null, 16-byte aligned multicast address");
  return reinterpret_cast<uint4*>(ptr);
}

template <typename PageId>
void launch_scatter(
    TensorView keys,
    TensorView scales_or_table,
    TensorView lengths,
    int64_t multicast_ptr,
    int64_t width,
    int64_t rank,
    int64_t max_len) {
  using namespace host;
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  auto batch = SymbolicSize{"batch"};
  TensorMatcher({batch}).with_dtype<int32_t>().with_device(device_).verify(lengths);
  RuntimeCheck(batch.unwrap() > 0 && batch.unwrap() <= 32, "Invalid multicast batch size");
  RuntimeCheck(0 <= rank && rank < kRanks, "Invalid DCP rank");
  RuntimeCheck(0 < max_len && max_len <= width && width <= kMaxWidth, "Invalid index key lengths");

  const uint32_t* scales = nullptr;
  const PageId* table = nullptr;
  int64_t stride = 0;
  if constexpr (std::is_void_v<PageId>) {
    auto rows = SymbolicSize{"local_rows"};
    TensorMatcher({rows, kKeyBytes}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(keys);
    TensorMatcher({rows, 4}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(4).verify(scales_or_table);
    scales = static_cast<const uint32_t*>(scales_or_table.data_ptr());
  } else {
    TensorMatcher({-1, kPageBytes}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(keys);
    TensorMatcher({batch, -1}).with_strides({-1, 1}).with_dtype<PageId>().with_device(device_).verify(scales_or_table);
    RuntimeCheck(scales_or_table.size(1) * kRanks * kPageRows >= max_len, "Page table is too short");
    table = static_cast<const PageId*>(scales_or_table.data_ptr());
    stride = scales_or_table.stride(0);
  }

  auto* dst = multicast_address(multicast_ptr);
  constexpr int kPositionsPerBlock = kThreads / kKeyVecs * kRanks;
  const dim3 grid((max_len + kPositionsPerBlock - 1) / kPositionsPerBlock, batch.unwrap());
  LaunchKernel(grid, kThreads, device_.unwrap())(
      scatter_keys<PageId>,
      static_cast<const uint4*>(keys.data_ptr()),
      scales,
      table,
      stride,
      static_cast<const int32_t*>(lengths.data_ptr()),
      dst,
      reinterpret_cast<uint32_t*>(dst + width * kKeyVecs),
      static_cast<int>(rank));
}

inline void multicast_pages(
    TensorView cache,
    TensorView table,
    TensorView lengths,
    int64_t multicast_ptr,
    int64_t width,
    int64_t rank,
    int64_t max_len) {
  if (host::is_type<int32_t>(table.dtype())) {
    launch_scatter<int32_t>(cache, table, lengths, multicast_ptr, width, rank, max_len);
  } else {
    launch_scatter<int64_t>(cache, table, lengths, multicast_ptr, width, rank, max_len);
  }
}

inline void multicast_keys(
    TensorView keys,
    TensorView scales,
    TensorView lengths,
    int64_t multicast_ptr,
    int64_t width,
    int64_t rank,
    int64_t max_len) {
  launch_scatter<void>(keys, scales, lengths, multicast_ptr, width, rank, max_len);
}

template <typename F>
void dispatch_bits(int64_t bits, F launch) {
  switch (bits) {
    case 16:
      return launch.template operator()<16>();
    case 17:
      return launch.template operator()<17>();
    case 18:
      return launch.template operator()<18>();
    case 20:
      return launch.template operator()<20>();
    default:
      host::RuntimeCheck(false, "Unsupported DSA top-k bit width: ", bits);
  }
}

inline void multicast_topk(TensorView indices, int64_t multicast_ptr, int64_t start, int64_t rows, int64_t bits) {
  using namespace host;
  TensorMatcher({-1, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>().ensure_alignment(16).verify(indices);
  RuntimeCheck(0 < rows && rows <= kMaxRows && 0 <= start && start < rows, "Invalid top-k row bounds");
  RuntimeCheck(indices.size(0) > 0 && indices.size(0) <= rows - start, "Invalid local top-k row count");
  auto* dst = multicast_address(multicast_ptr);
  dispatch_bits(bits, [&]<int Bits>() {
    LaunchKernel(indices.size(0), kThreads, indices.device())(
        order_and_pack<Bits>,
        static_cast<const uint4*>(indices.data_ptr()),
        dst,
        static_cast<int>(start),
        static_cast<int>(rows));
  });
}

inline void unpack_topk(TensorView packed, TensorView output, int64_t bits) {
  using namespace host;
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).ensure_alignment(16).verify(packed);
  TensorMatcher({-1, kTopK}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(output);
  const int64_t rows = output.size(0);
  RuntimeCheck(0 < rows && rows <= kMaxRows, "Invalid top-k output size");
  dispatch_bits(bits, [&]<int Bits>() {
    RuntimeCheck(packed.size(0) >= rows * kTopK * Bits / 8, "Packed top-k buffer is too short");
    LaunchKernel(rows, kThreads, device_.unwrap())(
        unpack_indices<Bits>, static_cast<const uint4*>(packed.data_ptr()), static_cast<uint4*>(output.data_ptr()));
  });
}

inline void fill_visible(TensorView lengths, TensorView offsets, TensorView output) {
  using namespace host;
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  auto rows = SymbolicSize{"rows"};
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device_).verify(lengths);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device_).verify(offsets);
  TensorMatcher({-1, kTopK}).with_dtype<int32_t>().with_device(device_).ensure_alignment(16).verify(output);
  RuntimeCheck(rows.unwrap() <= kMaxRows && rows.unwrap() <= output.size(0), "Invalid visible row count");
  if (rows.unwrap() == 0) return;
  LaunchKernel(rows.unwrap(), kThreads, device_.unwrap())(
      visible_indices,
      static_cast<const int32_t*>(lengths.data_ptr()),
      static_cast<const int32_t*>(offsets.data_ptr()),
      static_cast<int4*>(output.data_ptr()));
}

}  // namespace sglang::dsa_prefill_multicast
