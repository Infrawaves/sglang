// Ascending order for DSA top-k indices, one CTA per row: the top-k kernels
// hand out output slots by atomic counters, so their order follows thread
// timing, and the sparse attention sums in index order. Sorts the row-local
// indices (-1 last) and then optionally maps them through a page table.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <cub/block/block_radix_sort.cuh>
#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace dsa_topk_order {

constexpr int kThreads = 256;
constexpr int kItems = 8;
constexpr int kMaxTopK = kThreads * kItems;
constexpr uint32_t kInvalid = 0x80000000u;  // as uint32, -1 and every other negative index

struct Params {
  const int32_t* src;                        // [rows, topk] indices, -1 padded; may alias out
  int32_t* out;                              // [rows, topk]
  const int32_t* __restrict__ page_table;    // [*, pages] or null
  const int32_t* __restrict__ row_to_batch;  // [rows] page-table row of each row, or null
  int64_t src_stride;
  int64_t out_stride;
  int64_t page_table_stride;
  int32_t topk;
  int32_t page_size;
};

__global__ void __launch_bounds__(kThreads) order_kernel(const __grid_constant__ Params p) {
  using BlockSort = cub::BlockRadixSort<uint32_t, kThreads, kItems>;
  __shared__ typename BlockSort::TempStorage sort_storage;
  __shared__ uint32_t s_end;

  const int64_t row = blockIdx.x;
  const int first = threadIdx.x * kItems;
  const int32_t* src = p.src + row * p.src_stride;

  // Blocked arrangement. As uint32, -1 compares above every index, so a row
  // is in the target order iff its keys do not decrease.
  uint32_t key[kItems];
#pragma unroll
  for (int i = 0; i < kItems; ++i)
    key[i] = first + i < p.topk ? static_cast<uint32_t>(src[first + i]) : ~0u;
  const uint32_t next = first + kItems < p.topk ? static_cast<uint32_t>(src[first + kItems]) : ~0u;

  bool ordered = key[kItems - 1] <= next;
  uint32_t end = 0;  // largest index + 1, 0 when the row has none
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    if (i + 1 < kItems) ordered &= key[i] <= key[i + 1];
    if (key[i] < kInvalid) end = max(end, key[i] + 1);
  }
  if (threadIdx.x == 0) s_end = 0;
  __syncthreads();
  end = device::warp::reduce_max(end);
  if (device::get_lane_id() == 0) atomicMax(&s_end, end);
  // every read of src is above this barrier, so writing in place is safe
  ordered = __syncthreads_and(ordered);
  end = s_end;

  const int32_t* table = nullptr;
  if (p.page_table != nullptr) {
    const int64_t b = p.row_to_batch != nullptr ? p.row_to_batch[row] : row;
    table = p.page_table + b * p.page_table_stride;
  }
  if (ordered && table == nullptr && p.out == p.src) return;

  if (!ordered) {
    // -1 becomes `end`, which ranks after every index within the sorted bits
#pragma unroll
    for (int i = 0; i < kItems; ++i)
      key[i] = key[i] < kInvalid ? key[i] : end;
    BlockSort(sort_storage).Sort(key, 0, 32 - __clz(end));
  }

  int32_t* out = p.out + row * p.out_stride;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    if (first + i < p.topk) {
      int32_t v = -1;
      if (key[i] < end) {
        v = static_cast<int32_t>(key[i]);
        if (table != nullptr) v = table[v / p.page_size] * p.page_size + v % p.page_size;
      }
      out[first + i] = v;
    }
  }
}

}  // namespace dsa_topk_order

struct DsaTopKOrderKernel {
  /// \brief Sorts each row of `src` ascending, -1 last, into `out` (`src` itself allowed).
  /// \param src [rows, topk] int32 indices, topk <= 2048, -1 padded, unit column stride.
  /// \param out [rows, topk] int32; each sorted index p becomes
  ///        page_table[b, p / page_size] * page_size + p % page_size when `page_table` is given.
  /// \param page_table [*, pages] int32 table, or none to write the sorted indices.
  /// \param row_to_batch [rows] int32 table row b of each row, or none for b = row.
  /// \param page_size positions per table entry, > 0 when `page_table` is given.
  static void
  run(tvm::ffi::TensorView src,
      tvm::ffi::TensorView out,
      tvm::ffi::Optional<tvm::ffi::TensorView> page_table,
      tvm::ffi::Optional<tvm::ffi::TensorView> row_to_batch,
      int64_t page_size) {
    using namespace host;

    auto R = SymbolicSize{"rows"};
    auto K = SymbolicSize{"topk"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({R, K}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(src);
    TensorMatcher({R, K}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(out);

    const int32_t* table_ptr = nullptr;
    int64_t table_stride = 0;
    if (page_table.has_value()) {
      TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(device_).verify(
          page_table.value());
      RuntimeCheck(page_size > 0, "dsa_topk_order: page_size ", page_size, " must be positive");
      table_ptr = static_cast<const int32_t*>(page_table.value().data_ptr());
      table_stride = page_table.value().stride(0);
    }
    const int32_t* row_to_batch_ptr = nullptr;
    if (row_to_batch.has_value()) {
      RuntimeCheck(page_table.has_value(), "dsa_topk_order: row_to_batch needs a page_table");
      TensorMatcher({R}).with_dtype<int32_t>().with_device(device_).verify(row_to_batch.value());
      row_to_batch_ptr = static_cast<const int32_t*>(row_to_batch.value().data_ptr());
    }

    const auto rows = R.unwrap();
    const auto topk = K.unwrap();
    RuntimeCheck(0 < topk && topk <= dsa_topk_order::kMaxTopK, "dsa_topk_order: topk ", topk, " must be in (0, 2048]");
    if (rows == 0) return;

    const auto params = dsa_topk_order::Params{
        .src = static_cast<const int32_t*>(src.data_ptr()),
        .out = static_cast<int32_t*>(out.data_ptr()),
        .page_table = table_ptr,
        .row_to_batch = row_to_batch_ptr,
        .src_stride = src.stride(0),
        .out_stride = out.stride(0),
        .page_table_stride = table_stride,
        .topk = static_cast<int32_t>(topk),
        .page_size = static_cast<int32_t>(page_size),
    };
    LaunchKernel(static_cast<uint32_t>(rows), dsa_topk_order::kThreads, device_.unwrap())(
        dsa_topk_order::order_kernel, params);
  }
};

}  // namespace sglang
