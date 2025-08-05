# OpenCL Matrix Addition

This repository contains a C++ program (`openCL_basics.cpp`) that performs element-wise addition of two 10,000 × 10,000 matrices using OpenCL (not optimized) for GPU parallelization. The program uses 2D vectors to represent matrices, flattens them for OpenCL compatibility, and measures execution time with `std::chrono`.

## Overview

The program adds two matrices (`A` and `B`) to produce a result matrix (`C`), where each element `C[i][j] = A[i][j] + B[i][j]`. It leverages OpenCL to parallelize the computation on a GPU using a 2D grid kernel, ensuring efficient memory access and high performance.

## Prerequisites

- An OpenCL-compatible GPU.
- OpenCL SDK installed.
- C++ compiler with support for C++11 or later.
- OpenCL C++ header (`CL/cl.hpp`) included in your project.
- Compile with the OpenCL library (`g++ openCL_basics.cpp -o openCL_basics -lOpenCL`).

## File

- `openCL_basics.cpp`: The implementation of matrix addition using OpenCL with 2D vectors and helper functions for flattening/unflattening.

## Compilation and Execution

1. **Compile**:
   ```bash
   g++ openCL_basics.cpp -o openCL_basics -lOpenCL
   ```

2. **Run**:
   ```bash
   ./openCL_basics
   ```

3. **Output**:
   - The program lists available OpenCL platforms and GPU devices.
   - It prints the execution time in seconds for the matrix addition.
   - The result matrix is not printed by default due to its large size (10,000 × 10,000).

## Notes

- The matrix size is set to 10,000 × 10,000 (`size = 10000`). Adjust the `size` variable in `main()` to test with smaller or larger matrices.
- The OpenCL kernel uses a 2D grid (`get_global_id(0)` for rows, `get_global_id(1)` for columns) with row-major memory access for coalescing.
- The kernel processes one element per work-item, which may not fully utilize modern GPU capabilities. 
- Helper functions `flatten` and `unflatten` convert between 2D and 1D representations for OpenCL buffer compatibility.
