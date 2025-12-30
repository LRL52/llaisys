#include "tensor.hpp"

#include "../utils.hpp"

#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>
#include <sstream>

namespace llaisys {

namespace {
size_t numel_from_shape(const std::vector<size_t> &shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
}

std::vector<ptrdiff_t> contiguous_strides(const std::vector<size_t> &shape) {
    std::vector<ptrdiff_t> strides(shape.size());
    ptrdiff_t stride = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        strides[i - 1] = stride;
        stride *= static_cast<ptrdiff_t>(shape[i - 1]);
    }
    return strides;
}

bool compute_view_strides(const std::vector<size_t> &old_shape,
                          const std::vector<ptrdiff_t> &old_strides,
                          const std::vector<size_t> &new_shape,
                          std::vector<ptrdiff_t> &new_strides) {
    size_t old_numel = numel_from_shape(old_shape);
    size_t new_numel = numel_from_shape(new_shape);
    if (old_numel != new_numel) {
        return false;
    }
    if (old_numel == 0) {
        new_strides = contiguous_strides(new_shape);
        return true;
    }

    struct Block {
        size_t size;
        ptrdiff_t base_stride;
    };

    std::vector<Block> blocks; // inner -> outer
    bool have_prev = false;
    size_t prev_size = 1;
    ptrdiff_t prev_stride = 1;
    for (int i = static_cast<int>(old_shape.size()) - 1; i >= 0; --i) {
        size_t dim = old_shape[i];
        ptrdiff_t stride = old_strides[i];
        if (dim == 1) {
            continue;
        }
        if (stride <= 0) {
            return false;
        }
        if (!have_prev) {
            blocks.push_back({dim, stride});
            have_prev = true;
        } else {
            if (stride == prev_stride * static_cast<ptrdiff_t>(prev_size)) {
                blocks.back().size *= dim;
            } else {
                blocks.push_back({dim, stride});
            }
        }
        prev_size = dim;
        prev_stride = stride;
    }

    if (blocks.empty()) {
        new_strides = contiguous_strides(new_shape);
        return true;
    }

    new_strides.assign(new_shape.size(), 0);
    size_t block_idx = 0;
    size_t remaining = blocks[block_idx].size;
    ptrdiff_t current_stride = blocks[block_idx].base_stride;

    for (int i = static_cast<int>(new_shape.size()) - 1; i >= 0; --i) {
        size_t dim = new_shape[i];
        if (dim == 1) {
            new_strides[i] = current_stride;
            continue;
        }
        if (block_idx >= blocks.size()) {
            return false;
        }
        if (dim > remaining || remaining % dim != 0) {
            return false;
        }
        new_strides[i] = current_stride;
        current_stride *= static_cast<ptrdiff_t>(dim);
        remaining /= dim;
        if (remaining == 1) {
            block_idx++;
            if (block_idx < blocks.size()) {
                remaining = blocks[block_idx].size;
                current_stride = blocks[block_idx].base_stride;
            }
        }
    }

    if (block_idx < blocks.size()) {
        return false;
    }
    return true;
}
} // namespace

Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

tensor_t Tensor::create(const std::vector<size_t> &shape,
                        llaisysDataType_t dtype,
                        llaisysDeviceType_t device_type,
                        int device) {
    size_t ndim_ = shape.size();
    std::vector<ptrdiff_t> strides(ndim_);
    size_t stride = 1;
    for (size_t i = 1; i <= ndim_; i++) {
        strides[ndim_ - i] = stride;
        stride *= shape[ndim_ - i];
    }
    TensorMeta meta{dtype, shape, strides};
    size_t total_elems = stride;
    size_t dtype_size = utils::dsize(dtype);

    if (device_type == LLAISYS_DEVICE_CPU && core::context().runtime().deviceType() != LLAISYS_DEVICE_CPU) {
        auto storage = core::context().runtime().allocateHostStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    } else {
        core::context().setDevice(device_type, device);
        auto storage = core::context().runtime().allocateDeviceStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    }
}

tensor_t Tensor::createIntTensor(const int64_t *data, size_t len, llaisysDeviceType_t device_type, int device) {
    std::vector<size_t> shape = {len};
    auto t = create(shape, LLAISYS_DTYPE_I64, device_type, device);
    if (len > 0) {
        t->load(data);
    }
    return t;
}

std::byte *Tensor::data() {
    return _storage->memory() + _offset;
}

const std::byte *Tensor::data() const {
    return _storage->memory() + _offset;
}

size_t Tensor::ndim() const {
    return _meta.shape.size();
}

const std::vector<size_t> &Tensor::shape() const {
    return _meta.shape;
}

const std::vector<ptrdiff_t> &Tensor::strides() const {
    return _meta.strides;
}

llaisysDataType_t Tensor::dtype() const {
    return _meta.dtype;
}

llaisysDeviceType_t Tensor::deviceType() const {
    return _storage->deviceType();
}

int Tensor::deviceId() const {
    return _storage->deviceId();
}

size_t Tensor::numel() const {
    return std::accumulate(_meta.shape.begin(), _meta.shape.end(), size_t(1), std::multiplies<size_t>());
}

size_t Tensor::elementSize() const {
    return utils::dsize(_meta.dtype);
}

std::string Tensor::info() const {
    std::stringstream ss;

    ss << "Tensor: "
       << "shape[ ";
    for (auto s : this->shape()) {
        ss << s << " ";
    }
    ss << "] strides[ ";
    for (auto s : this->strides()) {
        ss << s << " ";
    }
    ss << "] dtype=" << this->dtype();

    return ss.str();
}

template <typename T>
void print_data(const T *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, size_t dim) {
    if (dim == shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            if constexpr (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) {
                std::cout << utils::cast<float>(data[i * strides[dim]]) << " ";
            } else {
                std::cout << data[i * strides[dim]] << " ";
            }
        }
        std::cout << std::endl;
    } else if (dim < shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            print_data(data + i * strides[dim], shape, strides, dim + 1);
        }
    }
}

void debug_print(const std::byte *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:
        return print_data(reinterpret_cast<const char *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BOOL:
        return print_data(reinterpret_cast<const bool *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I8:
        return print_data(reinterpret_cast<const int8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I16:
        return print_data(reinterpret_cast<const int16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I32:
        return print_data(reinterpret_cast<const int32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I64:
        return print_data(reinterpret_cast<const int64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U8:
        return print_data(reinterpret_cast<const uint8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U16:
        return print_data(reinterpret_cast<const uint16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U32:
        return print_data(reinterpret_cast<const uint32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U64:
        return print_data(reinterpret_cast<const uint64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F16:
        return print_data(reinterpret_cast<const fp16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F32:
        return print_data(reinterpret_cast<const float *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F64:
        return print_data(reinterpret_cast<const double *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BF16:
        return print_data(reinterpret_cast<const bf16_t *>(data), shape, strides, 0);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

void Tensor::debug() const {
    core::context().setDevice(this->deviceType(), this->deviceId());
    core::context().runtime().api()->device_synchronize();
    std::cout << this->info() << std::endl;
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        debug_print(this->data(), this->shape(), this->strides(), this->dtype());
    } else {
        auto tmp_tensor = create({this->_storage->size()}, this->dtype());
        core::context().runtime().api()->memcpy_sync(
            tmp_tensor->data(),
            this->data(),
            this->numel() * this->elementSize(),
            LLAISYS_MEMCPY_D2H);
        debug_print(tmp_tensor->data(), this->shape(), this->strides(), this->dtype());
    }
}

bool Tensor::isContiguous() const {
    if (_meta.shape.empty()) {
        return true;
    }
    ptrdiff_t expected = 1;
    for (int i = static_cast<int>(_meta.shape.size()) - 1; i >= 0; --i) {
        size_t dim = _meta.shape[i];
        ptrdiff_t stride = _meta.strides[i];
        if (stride < 0 || stride != expected) {
            return false;
        }
        expected *= static_cast<ptrdiff_t>(dim);
    }
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == this->ndim(), "Permute: order size mismatch");
    std::vector<bool> seen(this->ndim(), false);
    for (size_t idx : order) {
        CHECK_ARGUMENT(idx < this->ndim(), "Permute: invalid dimension index");
        CHECK_ARGUMENT(!seen[idx], "Permute: duplicated dimension index");
        seen[idx] = true;
    }

    TensorMeta meta;
    meta.dtype = _meta.dtype;
    meta.shape.resize(order.size());
    meta.strides.resize(order.size());
    for (size_t i = 0; i < order.size(); i++) {
        meta.shape[i] = _meta.shape[order[i]];
        meta.strides[i] = _meta.strides[order[i]];
    }
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    size_t new_numel = numel_from_shape(shape);
    CHECK_ARGUMENT(new_numel == this->numel(), "View: number of elements mismatch");

    TensorMeta meta;
    meta.dtype = _meta.dtype;
    meta.shape = shape;
    if (this->isContiguous()) {
        meta.strides = contiguous_strides(shape);
        return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
    }

    std::vector<ptrdiff_t> new_strides;
    bool ok = compute_view_strides(_meta.shape, _meta.strides, shape, new_strides);
    CHECK_ARGUMENT(ok, "View: incompatible shape for current strides");
    meta.strides = std::move(new_strides);
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    CHECK_ARGUMENT(dim < this->ndim(), "Slice: dim out of range");
    CHECK_ARGUMENT(start <= end, "Slice: start must be <= end");
    CHECK_ARGUMENT(end <= _meta.shape[dim], "Slice: end out of range");
    CHECK_ARGUMENT(_meta.strides[dim] >= 0, "Slice: negative stride unsupported");

    TensorMeta meta = _meta;
    meta.shape[dim] = end - start;
    size_t byte_offset = static_cast<size_t>(_meta.strides[dim]) * start * this->elementSize();
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset + byte_offset));
}

void Tensor::load(const void *src_) {
    size_t bytes = this->numel() * this->elementSize();
    core::context().setDevice(this->deviceType(), this->deviceId());
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        core::context().runtime().api()->memcpy_sync(this->data(), src_, bytes, LLAISYS_MEMCPY_H2H);
    } else {
        core::context().runtime().api()->memcpy_sync(this->data(), src_, bytes, LLAISYS_MEMCPY_H2D);
    }
}

void Tensor::loadFromDevice(const void *src_) {
    size_t bytes = this->numel() * this->elementSize();
    core::context().setDevice(this->deviceType(), this->deviceId());
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        core::context().runtime().api()->memcpy_sync(this->data(), src_, bytes, LLAISYS_MEMCPY_H2H);
    } else {
        core::context().runtime().api()->memcpy_sync(this->data(), src_, bytes, LLAISYS_MEMCPY_D2D);
    }
}

tensor_t Tensor::contiguous() const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

} // namespace llaisys
