//*************************************************************************
//    Copyright (c) 2022
//    Delft University of Technology, the Netherlands
//    Netherlands eScience Center
//
//    This file is part of the open Delft Advanced Research Terra Simulator (opendarts)
//
//    opendarts is free software: you can redistribute it and/or modify
//    it under the terms of the Apache License.
//
//    DARTS is distributed in the hope that it will be useful,
//    but WITHOUT ANY WARRANTY; without even the implied warranty of
//    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// *************************************************************************

//--------------------------------------------------------------------------
#ifndef OPENDARTS_LINEAR_SOLVERS_CSR_MATRIX_H
#define OPENDARTS_LINEAR_SOLVERS_CSR_MATRIX_H
//--------------------------------------------------------------------------
#include <cstdint>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "openDARTS/config/data_types.hpp"
#include "openDARTS/linear_solvers/csr_matrix_base.hpp"

namespace opendarts
{
  namespace linear_solvers
  {
    /** @brief Allocator that default-initializes elements instead of value-initializing them.

        For trivially constructible types (double, int) "default-initialization"
        leaves the storage untouched, so `std::vector::resize`/construction does
        NOT write every element. This lets a subsequent parallel loop be the
        *first touch* of the memory, so pages are placed on the NUMA node of the
        thread that touches them (Linux first-touch policy) rather than all on the
        thread that allocated. Behaviourally identical for correctness as long as
        the elements are written before they are read.
    */
    template <class T, class BaseAlloc = std::allocator<T>>
    struct default_init_allocator : public BaseAlloc
    {
      using base_traits = std::allocator_traits<BaseAlloc>;

      template <class U>
      struct rebind
      {
        using other = default_init_allocator<U, typename base_traits::template rebind_alloc<U>>;
      };

      default_init_allocator() = default;
      using BaseAlloc::BaseAlloc;

      template <class U, class B>
      default_init_allocator(const default_init_allocator<U, B> &other) noexcept : BaseAlloc(other)
      {
      }

      // default-initialize (note: no parentheses) -> no zeroing for trivial U
      template <class U>
      void construct(U *p) noexcept(std::is_nothrow_default_constructible<U>::value)
      {
        ::new (static_cast<void *>(p)) U;
      }

      // forward all other constructions (e.g. copy) to the base allocator
      template <class U, class... Args>
      void construct(U *p, Args &&...args)
      {
        base_traits::construct(static_cast<BaseAlloc &>(*this), p, std::forward<Args>(args)...);
      }
    };

    // std::vector whose resize/allocation leaves trivial elements untouched, so that
    // a parallel first-touch loop determines NUMA page placement.
    template <class T>
    using numa_vector = std::vector<T, default_init_allocator<T>>;
    /** @brief Matrix storage class in block CSR format.

        This class implements the storage format of block CSR sparse matrices.
        Currently, only storage functionality is implemented. No linear algebra
        is avaible. This means that matrix-matrix and matrix-vector multiplication
        are not available, for example.
        @author apalha
        @date October 2022
    */
    template <uint8_t N_BLOCK_SIZE>
    class csr_matrix : public opendarts::linear_solvers::csr_matrix_base
    {
    public:
      // Data members
      const opendarts::config::index_t n_block_size_ = N_BLOCK_SIZE;        // TODO: name must be n_block_size, n_block_size_ is for backwards compatiblity
      const opendarts::config::index_t b_sqr = N_BLOCK_SIZE * N_BLOCK_SIZE; // TODO: name must be n_block_size_square, b_sqr is for backwards compatiblity
      opendarts::config::index_t n_total_non_zeros;                         // the total number of non zero values is
                                                                            // equal to n_block_size * n_block_size *
                                                                            // n_non_zeros, since n_non_zeros refers to
                                                                            // nonzero blocks

      // NUMA-aware storage: allocated without serial zeroing so that the parallel
      // first-touch in init() (and the engines' structure/assembly passes) places
      // pages on the accessing thread's node. See default_init_allocator above.
      numa_vector<opendarts::config::mat_float> values;          // from original csr_matrix, but changed to std::vector
      numa_vector<opendarts::config::index_t> diag_ind;          // from original csr_matrix, but changed to std::vector
      numa_vector<opendarts::config::index_t> cols_ind;          // from original csr_matrix, but changed to std::vector
      numa_vector<opendarts::config::index_t> rows_ptr;          // from original csr_matrix, but changed to std::vector
      std::vector<opendarts::config::index_t> row_thread_starts; // from original csr_matrix, but changed to std::vector

      // Member functions

      // Initialization member functions

      /** Default Constructor.
          Initializes an empty block csr matrix with block size 0x0 and dimension 0x0.
      */
      csr_matrix();

      /** Constructs an empty block csr matrix of specific dimension.
          Initializes an empty block csr matrix with of dimension \p n_rows x \p n_cols,
          \p n_non_zeros non zero elements, and block size of \p n_block_size x \p n_block_size
          and with memory storage for \p n_non_zeros nonzero coefficients.
          @param n_rows - Number of rows of the matrix.
          @param n_cols - Number of columns of the matrix.
          @param n_non_zeros - The number of nonzero elements in the matrix. This must be set once, preferably with the
         constructor, or using csr_matrix::init
      */
      csr_matrix(opendarts::config::index_t n_rows_input,
        opendarts::config::index_t n_cols_input,
        opendarts::config::index_t n_non_zeros_input);

      /** Constructs a block csr matrix from another block csr matrix.
          @param csr_matrix - The sparse block csr matrix to use to initialize this sparse matrix.
      */
      csr_matrix(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &csr_matrix_in);

      /** Initializes the memory storage of block csr matrix with a specific dimension.
          Initializes an empty block csr matrix with of dimension \p n_rows x \p n_cols,
          \p n_non_zeros non zero elements, and block size of \p n_block_size x \p n_block_size
          and with memory storage for \p n_non_zeros nonzero coefficients.

          NOTE: This member function should be used only once, to initialize the
                sparse matrix. Further executions of this member function will reset
                the data. The matrix will be an empty matrix (with allocated data).

          @param n_rows - Number of rows of the matrix.
          @param n_cols - Number of columns of the matrix.
          @param n_block_size - The block size of the matrix, each indexed element will be a dense matrix of \p
         n_block_size x \p n_block_size .
          @param n_non_zeros - The number of nonzero elements in the matrix. This must be set once, preferably with the
         constructor, or using this member function.
      */
      int init(opendarts::config::index_t n_rows_input, opendarts::config::index_t n_cols_input, opendarts::config::index_t n_non_zeros_input);

      /** Initializes the block csr matrix with the raw data to populate the matrix.

          NOTE: This member function should be used only once, to initialize the
                sparse matrix. Further executions of this member function will break
                the underlying data if data has already been assigned to the matrix.

          @param n_rows - Number of rows of the matrix.
          @param n_cols - Number of columns of the matrix.
          @param n_block_size - The block size of the matrix, each indexed element will be a dense matrix of \p
         n_block_size x \p n_block_size .
          @param n_non_zeros - The number of nonzero elements in the matrix. This must be set once, preferably with the
         constructor, or using this member function.
          @param values - The vector containing the data of the n_non_zeros blocks, i.e., n_non_zeros * n_block_size *
         n_block_size values.
          @param rows_ptr - The vector with the index (pointer) to the start location of the list of column indices for
         the non zero values of the row.
          @param cols_ind - The vector with the indices of the column of the block.
      */
      int init(opendarts::config::index_t n_rows_input, opendarts::config::index_t n_cols_input, opendarts::config::index_t n_non_zeros_input, const numa_vector<opendarts::config::mat_float> &values, const numa_vector<opendarts::config::index_t> &rows_ptr, const numa_vector<opendarts::config::index_t> &cols_ind);

      /** Initializes the sparse block CSR matrix with another block csr matrix.
          Initializes the matrix as a copy of the input csr matrix \p csr_matrix.

          @param csr_matrix - CSR matrix to copy.
      */
      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &csr_matrix_in);

      // Data access Member functions

      // This part should be removed in the future and direct access to the values
      // of the data members should be used, instead of accessing a pointer to
      // the underlying data of std::vector. This is done for backwards compatiblity.
      // The issue is that std::vector rescales
      // its size as needed. This hides potential errors. An alternative is to use
      // setters and getters that also do checks, but this adds an overhead that
      // penalizes performance.

      /** Provides direct access to the matrix values of the sparse matrix block CSR format.
          See csr_matrix::values for a detailed description.

          It is preferrable to directly access the data member csr_matrix::values .
          This member function is provided for backwards compatibility.

          @return pointer to the data memory array of the std::vector containing
          the nonzero values of the sparse array (csr_matrix::values).
      */
      opendarts::config::mat_float *get_values() override; // from original csr_matrix to keep compatibility

      /** Provides direct access to the row pointer data structure of the sparse matrix block CSR format.
          See csr_matrix::rows_ptr for a detailed description.

          It is preferrable to directly access the data member csr_matrix::rows_ptr .
          This member function is provided for backwards compatibility.

          @return pointer to the data memory array of the std::vector containing
          the rows pointers of the sparse array (csr_matrix::rows_ptr).
      */
      opendarts::config::index_t *get_rows_ptr() override; // from original csr_matrix to keep compatibility

      /** Provides direct access to the column index data structure of the sparse matrix block CSR format.
          See csr_matrix::cols_ind for a detailed description.

          It is preferrable to directly access the data member csr_matrix::cols_ind .
          This member function is provided for backwards compatibility.

          @return pointer to the data memory array of the std::vector containing
          the column indices of the sparse array (csr_matrix::rows_ptr).
      */
      opendarts::config::index_t *get_cols_ind() override; // from original csr_matrix to keep compatibility

      /** Provides direct access to the index data structure of the diagonal elements
          of the sparse matrix block CSR format.

          It is preferrable to directly access the data member csr_matrix::diag_ind .
          This member function is provided for backwards compatibility.

          @return pointer to the data memory array of the std::vector containing
          the indices of the diagonal elements of the sparse array (csr_matrix::diag_ind).
      */
      opendarts::config::index_t *get_diag_ind() override; // from original csr_matrix to keep compatibility

      /** The number of nonzero elements in the sparse matrix.
          See csr_matrix::cols_ind for a detailed description.

          It is preferrable to directly access the data member csr_matrix::n_non_zeros .
          This member function is provided for backwards compatibility.

          @return the number of nonzero elements in the spare matrix.
      */
      opendarts::config::index_t get_n_non_zeros(); // from original csr_matrix, direct access to
                                                    // this->n_non_zeros is more direct

      // Matrix transformation

      /** Computes a copy of this matrix with a block size 1.
          The block size 1 matrix is equivalent to this matrix, i.e.,
          it has the same nonzero values at the same (row, column) indices. The
          only difference is that formally it has a block size of 1 instead the
          block size of this matrix.

          @param csr_matrix_nb_1 - The block size 1 matrix where to convert this matrix.
      */
      void as_nb_1(opendarts::linear_solvers::csr_matrix<1> &csr_matrix_nb_1) const;

      /** Computes a copy of this matrix with a block size 1.
          The block size 1 matrix is equivalent to this matrix, i.e.,
          it has the same nonzero values at the same (row, column) indices. The
          only difference is that formally it has a block size of 1 instead the
          block size of this matrix.

          NOTE: this function takes as input a pointer, if this is a block size 1
                matrix then csr_matrix_nb_1 will point to this.

          @param csr_matrix_nb_1 - The block size 1 matrix where to convert this matrix.
      */
      template <uint8_t D = N_BLOCK_SIZE>
      typename std::enable_if<D == 1, void>::type as_nb_1(opendarts::linear_solvers::csr_matrix<1> *&csr_matrix_nb_1)
      {
        // Since the original matrix is already block size 1, just make csr_matrix_nb_1 point to this.
        csr_matrix_nb_1 = this;
      }

      /** Computes a copy of this matrix with a block size 1.
          The block size 1 matrix is equivalent to this matrix, i.e.,
          it has the same nonzero values at the same (row, column) indices. The
          only difference is that formally it has a block size of 1 instead the
          block size of this matrix.

          NOTE: this function takes as input a pointer, if this is a block size 1
                matrix then csr_matrix_nb_1 will point to this.

          @param csr_matrix_nb_1 - The block size 1 matrix where to convert this matrix.
      */
      template <uint8_t D = N_BLOCK_SIZE>
      typename std::enable_if<(D > 1), void>::type as_nb_1(opendarts::linear_solvers::csr_matrix<1> *&csr_matrix_nb_1)
      {
        // In this case we always need to copy, so just use the other function
        this->as_nb_1(*csr_matrix_nb_1);
      }

      /** Computes the transpose of this matrix.

          @param csr_matrix_transpose - The transpose matrix.
      */
      void transpose(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> &csr_matrix_transpose) const;

      /** Computes the transpose matrix vector product.
          r = A^t v

          @param v - The vector to apply the transpose of the matrix A^t.
          @param r - The vector with the result of the matrix vector product.
      */
      int matrix_vector_product_t(opendarts::config::mat_float *v, opendarts::config::mat_float *r);

      // Input/Output
      int export_matrix_to_file(const std::string &filename, opendarts::linear_solvers::sparse_matrix_export_format export_format) override;

      int import_matrix_from_file(const std::string &filename, opendarts::linear_solvers::sparse_matrix_import_format import_format) override;

    private:
      /** Writes the matrix to file in human_readable format.
          The sparse matrix will be written to file as a matrix, in the format
          -----------------------------
                  0      1     ...
          -----------------------------
            0 |   0      3.4    ...
            1 |   0.0    0      ...
          ... |   ...    ...    ...

          NOTE: The blocks are expanded. This means that a block matrix is shown as
                as if first converted to block size 1 and then saved.

          @param filename - The name of the file where to save the matrix.
          @return the error code:
             0  : no error
             10 : invalid matrix export format
      */
      int export_matrix_to_file_human_readable(const std::string &filename);

      /** Writes the matrix to file in csr format.
          The sparse matrix will be written to file in csr matrix format. For example
          The matrix n x n matrix

          1.0   0.0     0     0  -1.0  -3.0
          2.0   3.0     0     0  -2.0   0.0
            0     0     0     0     0     0
            0     0     0     0     0     0
            0     0     0     0   5.0   7.0
            0     0     0     0   6.0   8.0

          Can be stored as a 3 x 3 matrix of block size 2.

          NOTE 1: because we chose a block size 2, some of the zeros are real stored
          values and we have displayed them as 0.0. These are zeros within a
          block and will have to be stored. This is in contrast to the off block
          zeros, which are part of the sparsity pattern of the matrix, and therefore
          are represented as 0.

          NOTE 2: There are 3 non zero blocks in this matrix. Therefore n_non_zeros = 3.

          The output of this matrix will be:

          // N_ROWS	N_COLS	N_NON_ZEROS	N_BLOCK_SIZE
          3	3	3	2
          // Rows indexes[1..n_rows] (with out 0)
          2
          2
          4
          // END of Rows indexes
          // Values n_non_zeros elements
          // COLUMN	VALUE
          // ROW 0
          0	 1.0  0.0  2.0  3.0
          2	-1.0 -3.0 -2.0  0.0
          // ROW 1
          // ROW 2
          2	 5.0  7.0  6.0  8.0
          // END OF VALUES
          // END OF FILE

          @param filename - The name of the file where to save the matrix.
          @return the error code:
             0  : no error
             10 : invalid matrix export format
      */
      int export_matrix_to_file_csr(const std::string &filename);

      /** Reads the matrix from file in csr format.
          The sparse matrix will be read from file in csr matrix format. For example

          // N_ROWS	N_COLS	N_NON_ZEROS	N_BLOCK_SIZE
          3	3	3	2
          // Rows indexes[1..n_rows] (with out 0)
          2
          2
          4
          // END of Rows indexes
          // Values n_non_zeros elements
          // COLUMN	VALUE
          // ROW 0
          0	 1.0  0.0  2.0  3.0
          2	-1.0 -3.0 -2.0  0.0
          // ROW 1
          // ROW 2
          2	 5.0  7.0  6.0  8.0
          // END OF VALUES
          // END OF FILE

          Will results in a 3x3 matrix of block size 2x2:

          1.0   0.0     0     0  -1.0  -3.0
          2.0   3.0     0     0  -2.0   0.0
            0     0     0     0     0     0
            0     0     0     0     0     0
            0     0     0     0   5.0   7.0
            0     0     0     0   6.0   8.0

          NOTE 1: because we chose a block size 2, some of the zeros are real stored
          values and we have displayed them as 0.0. These are zeros within a
          block and are stored. This is in contrast to the off block
          zeros, which are part of the sparsity pattern of the matrix, and therefore
          are represented as 0.

          NOTE 2: There are 3 non zero blocks in this matrix. Therefore n_non_zeros = 3.

          @param filename - The name of the file where to save the matrix.
          @return the error code:
              0  : no error
             10  : invalid matrix import format
            100  : incompatible block size
      */
      int import_matrix_from_file_csr(const std::string &filename);

    public:
      // TODO: Implemented for backwards compatibility, to be removed or restructured

      // TODO: n_block_size_input makes no sense as input parameter, since this is
      //       a templated matrix with block size as the template parameter. By allowing
      //       this, one can declare the matrix with block size N and then with this
      //       function set it to M, which gives rise to all sorts of errors.
      //       Was kept for now for backwards compatibility, but as optional, so that
      //       it is removed in the (very near) future.
      int init(opendarts::config::index_t n_rows_input, opendarts::config::index_t n_cols_input, opendarts::config::index_t n_block_size_input, opendarts::config::index_t n_non_zeros_input, opendarts::config::index_t *new_row_thread_starts = 0);

      int init_struct(opendarts::config::index_t n_rows_input, opendarts::config::index_t n_cols_input, opendarts::config::index_t n_non_zeros_input);

      /** Provides direct access to the start row index for each thread.

          This member function is provided for backwards compatibility. Currently no functionality
          exists for more than one thread.

          @return pointer to the data memory array of the std::vector containing
          the start row indices for each thread for the sparse array.
      */
      opendarts::config::index_t *get_row_thread_starts() override; // from original csr_matrix_base to keep compatibility

      int init(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *csr_matrix_in); // TODO: may be redundant, check if we can use the function above only

      int build_transpose(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *csr_matrix_in); // TODO: may be redundant with respect to csr_matrix::transpose

      int build_transpose_struct(opendarts::linear_solvers::csr_matrix<N_BLOCK_SIZE> *csr_matrix_in); // TODO: may be redundant with respect to csr_matrix::transpose

      template <uint8_t M_BLOCK_SIZE>
      int to_nb_1(const opendarts::linear_solvers::csr_matrix<M_BLOCK_SIZE> *csr_matrix_in); // TODO: do we need this function or as_nb_1 is enough?
    };
  } // namespace linear_solvers
} // namespace opendarts

//--------------------------------------------------------------------------
#endif // OPENDARTS_LINEAR_SOLVERS_CSR_MATRIX_H
//--------------------------------------------------------------------------
