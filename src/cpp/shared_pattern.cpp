// The check behind vmap's rule that a batch shares one sparsity pattern.
#include <cstring>

#include "handlers.h"

namespace ffi = xla::ffi;

// rows [..., B, nnz] -> row [..., nnz]: the one row that all B hold, or an error.
// Batching a lax.cond or a lax.scan hands the solvers B copies of a pattern, and only
// their contents tell those from B patterns.  The leading dimensions are outer vmaps,
// each checked in turn as its own batch.
static ffi::Error SharedPatternImpl(ffi::Buffer<ffi::S32> rows,
                                    ffi::ResultBuffer<ffi::S32> row) {
  const auto dims = rows.dimensions();
  if (dims.size() < 2)
    return ffi::Error::InvalidArgument("sparsax: a batched pattern must be 2D or more");
  const int64_t nnz = dims[dims.size() - 1];
  const int64_t batch = dims[dims.size() - 2];
  const int64_t out_count = static_cast<int64_t>(row->element_count());
  if (batch == 0 || nnz == 0) {
    std::memset(row->typed_data(), 0, out_count * sizeof(int32_t));
    return ffi::Error::Success();
  }
  const size_t bytes = nnz * sizeof(int32_t);
  for (int64_t g = 0; g < out_count / nnz; ++g) {
    const int32_t* first = rows.typed_data() + g * batch * nnz;
    for (int64_t s = 1; s < batch; ++s)
      if (std::memcmp(first, first + s * nnz, bytes) != 0)
        return ffi::Error::InvalidArgument(
            "sparsax: a vmap batch must share one sparsity pattern, but Ai or Aj "
            "differs between its elements.  Give every element the union of the "
            "patterns, with explicit zeros in Ax, or loop with jax.lax.map");
    std::memcpy(row->typed_data() + g * nnz, first, bytes);
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(SparsaxSharedPatternS32, SharedPatternImpl,
                              ffi::Ffi::Bind()
                                  .Arg<ffi::Buffer<ffi::S32>>()    // rows
                                  .Ret<ffi::Buffer<ffi::S32>>());  // row
