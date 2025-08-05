#include <CL/cl.hpp>
#include <iostream>
#include <vector>
#include <chrono>

using namespace std;

// This kernel uses int
// Uses a 2D grid (get_global_id(0) for row, get_global_id(1) for column).
// The kernel processes data one element at a time, which can be less efficient, especially on modern GPUs that benefit from vectorized operations.
// If the data is stored row-wise, the memory accesses should be coalesced (efficient), but it still might not fully utilize the hardware's capabilities.
const char *kernelSource = R"(
__kernel void addition(const int N, __global const int* A, __global const int* B, __global int* C) {
    int row = get_global_id(0);
    int col = get_global_id(1);
    int index = row * N + col;
    C[index] = A[index] + B[index];
}
)";

// Flattens a 2D vector into a 1D vector (row-major order)
vector<int> flatten(const vector<vector<int>> &matrix)
{
    vector<int> flat;
    for (const auto &row : matrix)
    {
        flat.insert(flat.end(), row.begin(), row.end());
    }
    return flat;
}

// Converts a 1D vector back into a 2D vector of given size
vector<vector<int>> unflatten(const vector<int> &flat, int size)
{
    vector<vector<int>> matrix(size, vector<int>(size));
    for (int i = 0; i < size; ++i)
    {
        for (int j = 0; j < size; ++j)
        {
            matrix[i][j] = flat[i * size + j];
        }
    }
    return matrix;
}

int main()
{
    int size = 10000; // Size of the matrix (size x size)

    // Initialize input matrices A and B, and output matrix C (all 2D)
    vector<vector<int>> A_2D(size, vector<int>(size, 1));
    vector<vector<int>> B_2D(size, vector<int>(size, 2));
    vector<vector<int>> C_2D(size, vector<int>(size, 0));

    // Flatten 2D matrices to 1D for OpenCL buffer compatibility
    vector<int> A = flatten(A_2D);
    vector<int> B = flatten(B_2D);
    vector<int> C(size * size, 0);

    // Query available OpenCL platforms
    vector<cl::Platform> platforms;
    cl::Platform::get(&platforms);
    if (platforms.empty())
    {
        cerr << "No OpenCL platforms found" << endl;
        exit(0);
    }

    // Print information about each platform
    for (auto &platform : platforms)
    {
        string platformName, platformVendor, platformVersion;
        platform.getInfo(CL_PLATFORM_NAME, &platformName);
        platform.getInfo(CL_PLATFORM_VENDOR, &platformVendor);
        platform.getInfo(CL_PLATFORM_VERSION, &platformVersion);

        cout << "Platform Name           : " << platformName << '\n';
        cout << "Vendor                  : " << platformVendor << '\n';
        cout << "Version of the Platform : " << platformVersion << '\n';
    }

    // Select the first platform and query for GPU devices
    cl::Platform platform = platforms.front();
    vector<cl::Device> devices;
    platform.getDevices(CL_DEVICE_TYPE_GPU, &devices);

    if (devices.empty())
    {
        cerr << "No GPU devices found." << endl;
    }

    // Print information about each device
    for (auto &device : devices)
    {
        string deviceName, deviceVendor, driverVersion;
        cl_uint numCores;
        cl_ulong memSize;

        device.getInfo(CL_DEVICE_NAME, &deviceName);
        device.getInfo(CL_DEVICE_VENDOR, &deviceVendor);
        device.getInfo(CL_DRIVER_VERSION, &driverVersion);
        device.getInfo(CL_DEVICE_MAX_COMPUTE_UNITS, &numCores);
        device.getInfo(CL_DEVICE_GLOBAL_MEM_SIZE, &memSize);

        cout << "Device Name             : " << deviceName << '\n';
        cout << "Device Vendor           : " << deviceVendor << '\n';
        cout << "Driver Version          : " << driverVersion << '\n';
        cout << "Num of Cores            : " << numCores << '\n';
        cout << "Memory Size             : " << memSize / (1024 * 1024) << "MB\n\n";
    }

    // Select the first GPU device
    cl::Device device = devices.front();

    // Get device name (for display or debugging)
    string selectedDevice = device.getInfo<CL_DEVICE_NAME>();

    // Create OpenCL context and command queue for the selected device
    cl::Context context(device);
    cl::CommandQueue queue(context, device);

    // Create OpenCL buffers for input and output matrices
    cl::Buffer bufferA(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int) * size * size, A.data());
    cl::Buffer bufferB(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(int) * size * size, B.data());
    cl::Buffer bufferC(context, CL_MEM_WRITE_ONLY, sizeof(int) * size * size);

    // Build the OpenCL program from source and create the kernel
    cl::Program program(context, kernelSource);
    program.build({device});

    cl::Kernel kernel(program, "addition");
    kernel.setArg(0, size);      // Matrix size
    kernel.setArg(1, bufferA);   // Input buffer A
    kernel.setArg(2, bufferB);   // Input buffer B
    kernel.setArg(3, bufferC);   // Output buffer C

    // Define the global work size (2D grid)
    cl::NDRange global(size, size);

    // Start timing the kernel execution
    auto start = chrono::high_resolution_clock::now();

    // Enqueue the kernel for execution
    queue.enqueueNDRangeKernel(kernel, cl::NullRange, global, cl::NullRange);
    queue.finish(); // Wait for kernel to finish

    // Read the result back from the device to host memory
    queue.enqueueReadBuffer(bufferC, CL_TRUE, 0, sizeof(int) * size * size, C.data());

    // Stop timing
    auto end = chrono::high_resolution_clock::now();

    // Calculate and print the duration
    chrono::duration<double> duration = end - start;
    cout << "OpenCL matrix addition took " << duration.count() << " seconds" << endl;

    return 0;
}
