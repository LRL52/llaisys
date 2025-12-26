#include "../runtime_api.hpp"

#include "helper_cuda.h"
#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>

namespace llaisys::device::nvidia {

namespace runtime_api {
int getDeviceCount() {
    int count = 0;
    checkCudaErrors(cudaGetDeviceCount(&count));
    return count;
}

void setDevice(int device) {
    checkCudaErrors(cudaSetDevice(device));
}

void deviceSynchronize() {
    checkCudaErrors(cudaDeviceSynchronize());
}

llaisysStream_t createStream() {
    cudaStream_t stream;
    checkCudaErrors(cudaStreamCreate(&stream));
    return reinterpret_cast<llaisysStream_t>(stream);
}

void destroyStream(llaisysStream_t stream) {
    if (stream == nullptr) {
        return;
    }
    checkCudaErrors(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
}
void streamSynchronize(llaisysStream_t stream) {
    checkCudaErrors(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *ptr = nullptr;
    checkCudaErrors(cudaMalloc(&ptr, size));
    return ptr;
}

void freeDevice(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    checkCudaErrors(cudaFree(ptr));
}

void *mallocHost(size_t size) {
    void *ptr = nullptr;
    checkCudaErrors(cudaMallocHost(&ptr, size));
    return ptr;
}

void freeHost(void *ptr) {
    if (ptr == nullptr) {
        return;
    }
    checkCudaErrors(cudaFreeHost(ptr));
}

void memcpySync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind) {
    if (size == 0) {
        return;
    }
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        std::memcpy(dst, src, size);
        break;
    case LLAISYS_MEMCPY_H2D:
        checkCudaErrors(cudaMemcpy(dst, src, size, cudaMemcpyHostToDevice));
        break;
    case LLAISYS_MEMCPY_D2H:
        checkCudaErrors(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToHost));
        break;
    case LLAISYS_MEMCPY_D2D:
        checkCudaErrors(cudaMemcpy(dst, src, size, cudaMemcpyDeviceToDevice));
        break;
    default:
        CHECK_ARGUMENT(false, "Unsupported memcpy kind");
    }
}

void memcpyAsync(void *dst, const void *src, size_t size, llaisysMemcpyKind_t kind, llaisysStream_t stream) {
    if (size == 0) {
        return;
    }
    cudaStream_t cu_stream = stream == nullptr ? nullptr : reinterpret_cast<cudaStream_t>(stream);
    switch (kind) {
    case LLAISYS_MEMCPY_H2H:
        std::memcpy(dst, src, size);
        break;
    case LLAISYS_MEMCPY_H2D:
        checkCudaErrors(cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, cu_stream));
        break;
    case LLAISYS_MEMCPY_D2H:
        checkCudaErrors(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToHost, cu_stream));
        break;
    case LLAISYS_MEMCPY_D2D:
        checkCudaErrors(cudaMemcpyAsync(dst, src, size, cudaMemcpyDeviceToDevice, cu_stream));
        break;
    default:
        CHECK_ARGUMENT(false, "Unsupported memcpy kind");
    }
}

static const LlaisysRuntimeAPI RUNTIME_API = {
    &getDeviceCount,
    &setDevice,
    &deviceSynchronize,
    &createStream,
    &destroyStream,
    &streamSynchronize,
    &mallocDevice,
    &freeDevice,
    &mallocHost,
    &freeHost,
    &memcpySync,
    &memcpyAsync};

} // namespace runtime_api

const LlaisysRuntimeAPI *getRuntimeAPI() {
    return &runtime_api::RUNTIME_API;
}
} // namespace llaisys::device::nvidia
