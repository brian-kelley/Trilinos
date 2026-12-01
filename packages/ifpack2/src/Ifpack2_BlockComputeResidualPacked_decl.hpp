// @HEADER
// *****************************************************************************
//       Ifpack2: Templated Object-Oriented Algebraic Preconditioner Package
//
// Copyright 2009 NTESS and the Ifpack2 contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef IFPACK2_BLOCKCOMPUTERESIDUAL_PACKED_DECL_HPP
#define IFPACK2_BLOCKCOMPUTERESIDUAL_PACKED_DECL_HPP

// Packed (SIMD-lane-interleaved) representation of R = A - tridiag(A), and
// the kernels that use it: residual, fused block-Jacobi residual+solve, and
// conversion of multivectors between Tpetra and packed layouts.
//
// Packed layout: rows of the parts (lines) are grouped in packs of
// vector_length parts. Pack row pri holds row j of each of the (up to)
// vector_length parts of a pack, and lane v (innermost dimension) selects the
// part. All packed multivectors here have layout (npackrows, blocksize,
// num_vectors, vector_length), the same as the solver's packed work vector
// (vector_type (npackrows, blocksize, num_vectors)).
//
// R is stored as a "packed CSR" over pack rows: pack row pri owns slots
// rowptr(pri) ... rowptr(pri+1)-1. A slot holds one blocksize x blocksize
// block for each lane, plus the location of the x entries that block
// multiplies. The number of slots in a pack row is the max over its lanes of
// the number of R blocks in that row; lanes with fewer blocks are padded with
// zero blocks and an "absent" x index.

#include <KokkosBatched_Util.hpp>
#include <KokkosBatched_Vector.hpp>
#include <Tpetra_BlockMultiVector.hpp>
#include <Tpetra_BlockCrsMatrix_decl.hpp>
#include "Ifpack2_BlockHelper.hpp"
#include "Ifpack2_BlockHelper_ETI.hpp"

namespace Ifpack2::BlockHelperDetails {

template <typename MatrixType>
struct PackedAmD {
  using impl_type          = ImplType<MatrixType>;
  using device_type        = typename impl_type::device_type;
  using local_ordinal_type = typename impl_type::local_ordinal_type;
  using impl_scalar_type   = typename impl_type::impl_scalar_type;
  using size_type_1d_view  = typename impl_type::size_type_1d_view;

  using lo_2d_view     = Kokkos::View<local_ordinal_type **, Kokkos::LayoutRight, device_type>;
  using i64_2d_view    = Kokkos::View<int64_t **, Kokkos::LayoutRight, device_type>;
  using values_view    = Kokkos::View<impl_scalar_type ****, Kokkos::LayoutRight, device_type>;
  using values_1d_view = Kokkos::View<impl_scalar_type *, device_type>;

  // Values of A (BlockCrsMatrix or CrsMatrix), and for a CrsMatrix its point row pointers
  using A_values_type       = Kokkos::View<const impl_scalar_type *, typename impl_type::node_device_type, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using A_point_rowptr_type = Kokkos::View<const size_t *, typename impl_type::node_device_type, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

  // Special values of xidx
  static constexpr local_ordinal_type absent = -1;
  // remote column with remote LID r is encoded as -(r + 2)
  KOKKOS_INLINE_FUNCTION static constexpr local_ordinal_type encodeRemote(const local_ordinal_type r) { return -(r + 2); }
  KOKKOS_INLINE_FUNCTION static constexpr local_ordinal_type decodeRemote(const local_ordinal_type x) { return -x - 2; }

  struct Graph {
    // (npackrows + 1): slot pointers
    size_type_1d_view rowptr;
    // (nslots, vector_length): packed source of x for each slot and lane:
    // >= 0: packed local row index (pri * vector_length + v) of x
    // == absent: no block here (padding)
    // <= -2: remote, decodeRemote gives the row of the remote multivector
    lo_2d_view xidx;
    // (nslots, vector_length): source of the block in A's values
    // (BlockCrsMatrix: offset of the block; CrsMatrix: block column offset within the point rows).
    // -1 if absent.
    i64_2d_view src;
    // (nslots, vector_length): CrsMatrix only: local block row of the source block.
    lo_2d_view src_row;
    // (nslots, blocksize, blocksize, vector_length): values(slot, k1, k0, lane) is
    // entry (k0, k1) of the block (i.e. the packed blocks are column-major)
    values_view values;
    // Number of slots
    size_t nslots = 0;
  };

  // If the container overlaps communication and computation, owned holds the
  // blocks multiplying owned columns and remote the ones multiplying remote
  // columns. Otherwise, owned holds all of R and remote is empty.
  Graph owned, remote;

  // (number of local rows): row LID -> packed row index (pri * vector_length + v)
  Kokkos::View<local_ordinal_type *, device_type> lid2packed;

  // Execution space instance in which R is filled when that runs concurrently with the factorization
  typename impl_type::execution_space fill_exec;

  local_ordinal_type blocksize      = 0;
  local_ordinal_type num_pack_rows  = 0;
  bool is_block_crs                 = true;
  bool overlap                      = false;

  PackedAmD()                   = default;
  PackedAmD(const PackedAmD &b) = default;
};

// Packed multivectors: (npackrows, blocksize, num_vectors, vector_length)
template <typename MatrixType>
struct PackedMultiVector {
  using impl_type = ImplType<MatrixType>;
  using view_type = Kokkos::View<typename impl_type::impl_scalar_type ****, Kokkos::LayoutRight, typename impl_type::device_type>;
};

///
/// Numeric phase, fused variant: device-side copier of slots of R from A, used
/// inside the fused block Jacobi factorization kernel (which is latency bound
/// and has many teams, so the copy traffic is hidden behind the factorization).
///
/// Unlike FillPackedAmDFunctor, there is no transpose through scratch: the
/// writes are coalesced and the reads go through L1 (the blocks of a slot are
/// a few kB, so the cache lines are reused within the slot). This leaves the
/// scratch use, register use and occupancy of the factorization kernel unchanged.
///
template <typename MatrixType>
struct PackedAmDCopier {
  using impl_type          = ImplType<MatrixType>;
  using impl_scalar_type   = typename impl_type::impl_scalar_type;
  using local_ordinal_type = typename impl_type::local_ordinal_type;
  using size_type          = typename impl_type::size_type;
  static constexpr int vl  = impl_type::vector_length;

  impl_scalar_type *values           = nullptr;
  const int64_t *src                 = nullptr;
  const local_ordinal_type *src_row  = nullptr;
  const size_type *rowptr            = nullptr;
  const impl_scalar_type *A_values   = nullptr;
  const size_t *A_point_rowptr       = nullptr;
  local_ordinal_type num_pack_rows   = 0;
  int blocksize                      = 0;
  bool is_block_crs                  = true;
  // If false, the copier does nothing (R is filled by PackedResidual::fillValues instead).
  bool active = false;

  PackedAmDCopier() = default;

  PackedAmDCopier(const typename PackedAmD<MatrixType>::Graph &graph,
                  const typename PackedAmD<MatrixType>::A_values_type &A_values_,
                  const typename PackedAmD<MatrixType>::A_point_rowptr_type &A_point_rowptr_,
                  const local_ordinal_type num_pack_rows_, const int blocksize_, const bool is_block_crs_)
    : values(graph.values.data())
    , src(graph.src.data())
    , src_row(graph.src_row.data())
    , rowptr(graph.rowptr.data())
    , A_values(A_values_.data())
    , A_point_rowptr(A_point_rowptr_.data())
    , num_pack_rows(num_pack_rows_)
    , blocksize(blocksize_)
    , is_block_crs(is_block_crs_)
    , active(graph.nslots > 0) {}

  KOKKOS_INLINE_FUNCTION int slotSize() const { return blocksize * blocksize * vl; }

  // Slot range [s0, s1) of pack row pri
  KOKKOS_INLINE_FUNCTION size_type slotBegin(const local_ordinal_type pri) const { return rowptr[pri]; }
  KOKKOS_INLINE_FUNCTION size_type slotEnd(const local_ordinal_type pri) const { return rowptr[pri + 1]; }

  // Copy scalar t (in values' storage order: (slot, k1, k0, lane)) of the
  // slots starting at slot0.
  KOKKOS_INLINE_FUNCTION void copyItem(const size_type slot0, const int t) const {
    const int bs        = blocksize;
    const int slot_size = bs * bs * vl;
    const int ls        = t / slot_size;
    int r               = t - ls * slot_size;
    const int k1        = r / (bs * vl);
    r -= k1 * bs * vl;
    const int k0          = r / vl;
    const int v           = r - k0 * vl;
    const size_type slot  = slot0 + ls;
    const int64_t sv      = src[slot * vl + v];
    impl_scalar_type a(0);
    if (sv >= 0) {
      if (is_block_crs)
        a = A_values[sv + k0 * bs + k1];
      else
        a = A_values[A_point_rowptr[int64_t(src_row[slot * vl + v]) * bs + k0] + sv + k1];
    }
    values[int64_t(slot0) * slot_size + t] = a;
  }
};

/// Modes of the fused block Jacobi sweep (see PackedResidual::jacobi)
enum class PackedJacobiMode { YZero,
                              Init,
                              Accum };

///
/// Host interface to the packed R: construction (symbolic and numeric phases),
/// conversion of multivectors between Tpetra and packed layouts, and the packed
/// residual and fused block Jacobi kernels. Defined (and explicitly
/// instantiated) in Ifpack2_BlockComputeResidualPacked_def.hpp.
///
template <typename MatrixType,
          typename ImplTagType = typename BlockTriDiContainerDetails::ImplTag<typename MatrixType::scalar_type>::type>
struct PackedResidual;

template <typename MatrixType>
struct PackedResidual<MatrixType, BlockTriDiContainerDetails::ImplSimdTag> {
  using impl_type                       = ImplType<MatrixType>;
  using execution_space                 = typename impl_type::execution_space;
  using device_type                     = typename impl_type::device_type;
  using local_ordinal_type              = typename impl_type::local_ordinal_type;
  using impl_scalar_type                = typename impl_type::impl_scalar_type;
  using btdm_scalar_type                = typename impl_type::btdm_scalar_type;
  using size_type_1d_view               = typename impl_type::size_type_1d_view;
  using local_ordinal_type_1d_view      = typename impl_type::local_ordinal_type_1d_view;
  using impl_scalar_type_1d_view        = typename impl_type::impl_scalar_type_1d_view;
  using impl_scalar_type_2d_view_tpetra = typename impl_type::impl_scalar_type_2d_view_tpetra;
  using local_crs_graph_type            = typename impl_type::local_crs_graph_type;
  using packed_amd_type                 = PackedAmD<MatrixType>;
  using graph_type                      = typename packed_amd_type::Graph;
  using A_values_type                   = typename packed_amd_type::A_values_type;
  using A_point_rowptr_type             = typename packed_amd_type::A_point_rowptr_type;
  using lo_view_type                    = Kokkos::View<const local_ordinal_type *, execution_space>;
  using packed_mv_type                  = typename PackedMultiVector<MatrixType>::view_type;
  using const_tpetra_mv_type            = Kokkos::View<const impl_scalar_type **, Kokkos::LayoutLeft, typename impl_type::node_device_type>;
  using btdm_mv_type                    = Kokkos::View<btdm_scalar_type ****, Kokkos::LayoutRight, device_type, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using remote_mv_type                  = impl_scalar_type_2d_view_tpetra;
  static constexpr int vl               = impl_type::vector_length;

  ///
  /// Symbolic phase: build a packed R graph.
  ///
  /// R_rowptr/R_colindsub: per local row (LID) lists of indices (into A's local
  /// row) of the blocks in R, as in AmD. col2row maps column LID -> row LID of
  /// owned columns (-1 if remote) and lclrow2idx maps row LID -> row index.
  ///
  static void buildGraph(graph_type &graph,
                         const PartInterface<MatrixType> &interf,
                         const size_type_1d_view &R_rowptr,
                         const local_ordinal_type_1d_view &R_colindsub,
                         const typename local_crs_graph_type::row_map_type &A_rowptr,
                         const typename local_crs_graph_type::entries_type &A_colidx,
                         const lo_view_type &col2row,
                         const lo_view_type &lclrow2idx,
                         const local_ordinal_type num_pack_rows,
                         const local_ordinal_type blocksize,
                         const bool is_block_crs);

  ///
  /// Numeric phase: gather the values of R from A into the packed graph, in
  /// execution space instance exec. The packed blocks are column-major:
  /// values(slot, k1, k0, lane) = A(k0, k1).
  ///
  static void fillValues(const graph_type &graph,
                         const A_values_type &A_values,
                         const A_point_rowptr_type &A_point_rowptr,
                         const local_ordinal_type blocksize,
                         const bool is_block_crs,
                         const execution_space &exec);

  /// packed(lid2packed(lr)) = tpetra(lr)
  static void pack(const packed_mv_type &packed,
                   const const_tpetra_mv_type &mv,
                   const Kokkos::View<local_ordinal_type *, device_type> &lid2packed);

  /// tpetra(lr) = packed(lid2packed(lr))
  static void unpack(const impl_scalar_type_2d_view_tpetra &mv,
                     const packed_mv_type &packed,
                     const Kokkos::View<local_ordinal_type *, device_type> &lid2packed);

  /// out = b - R x   (init = true)  or   out -= R x   (init = false)
  static void residual(const graph_type &graph,
                       const packed_mv_type &b,
                       const packed_mv_type &x,
                       const remote_mv_type &x_remote,
                       const btdm_mv_type &out,
                       const local_ordinal_type blocksize,
                       const bool init);

  /// Number of pack rows per team in the fused Jacobi kernel
  static local_ordinal_type jacobiRowsPerTeam(const local_ordinal_type blocksize) {
    return Kokkos::max(local_ordinal_type(1), local_ordinal_type(256 / (blocksize * vl)));
  }
  /// Size of W needed by the fused Jacobi kernel
  static local_ordinal_type jacobiNumTeams(const local_ordinal_type num_pack_rows, const local_ordinal_type blocksize) {
    const local_ordinal_type rpt = jacobiRowsPerTeam(blocksize);
    return (num_pack_rows + rpt - 1) / rpt;
  }

  ///
  /// Fused block Jacobi sweep (all parts have one row; D^-1 is stored in the
  /// packed tridiag values, one block per pack row):
  ///   YZero: y_new = df * D^-1 b                       (y = 0)
  ///   Init:  y_new = y + df * (D^-1 (b - R x) - y)
  ///   Accum: y_new = y + df * (D^-1 (in - R x) - y)
  /// where x is y and/or the remote part of y. W(team) gets the squared norm of
  /// the update (as if df = 1) for the pack rows of the team.
  ///
  static void jacobi(const PackedJacobiMode mode,
                     const graph_type &graph,
                     const packed_mv_type &b,
                     const packed_mv_type &x,
                     const remote_mv_type &x_remote,
                     const btdm_mv_type &in,
                     const btdm_mv_type &Dinv,
                     const packed_mv_type &y_new,
                     const impl_scalar_type_1d_view &W,
                     const impl_scalar_type df,
                     const local_ordinal_type blocksize);
};

// Not available for this scalar type: BlockTriDiContainer never uses it, this
// only exists so that ETI can be done for all scalar types.
template <typename MatrixType>
struct PackedResidual<MatrixType, BlockTriDiContainerDetails::ImplNotAvailTag> {};

// Find the offset (in scalars) of the diagonal block of each block row of a BlockCrsMatrix.
// Used by the fused block Jacobi factorization.
template <typename ExecSpace, typename DiagOffsets, typename Rowptrs,
          typename Entries>
DiagOffsets findDiagOffsets(const Rowptrs& rowptrs, const Entries& entries,
                            size_t nrows, int blocksize) {
  DiagOffsets diag_offsets(do_not_initialize_tag("btdm.diag_offsets"), nrows);
  int err1 = 0;
  Kokkos::parallel_reduce(
      Kokkos::RangePolicy<ExecSpace>(0, nrows),
      KOKKOS_LAMBDA(size_t row, int& err2) {
        auto rowBegin = rowptrs(row);
        auto rowEnd   = rowptrs(row + 1);
        for (size_t j = rowBegin; j < rowEnd; j++) {
          if (size_t(entries(j)) == row) {
            diag_offsets(row) = j * blocksize * blocksize;
            return;
          }
        }
        err2++;
      },
      err1);
  TEUCHOS_TEST_FOR_EXCEPT_MSG(
      err1, "Ifpack2 BTD: at least one row has no diagonal entry");
  return diag_offsets;
}

}  // namespace Ifpack2::BlockHelperDetails

#endif
