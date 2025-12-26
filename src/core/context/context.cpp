#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace llaisys::core {

Context::Context() {
    // All device types, put CPU at the end
    std::vector<llaisysDeviceType_t> device_typs;
    for (int i = 1; i < LLAISYS_DEVICE_TYPE_COUNT; i++) {
        device_typs.push_back(static_cast<llaisysDeviceType_t>(i));
    }
    device_typs.push_back(LLAISYS_DEVICE_CPU);

    // Create runtimes for each device type.
    // Activate the first available device. If no other device is available, activate CPU runtime.
    for (auto device_type : device_typs) {
        const LlaisysRuntimeAPI *api_ = llaisysGetRuntimeAPI(device_type);
        int device_count = api_->get_device_count();
        std::vector<Runtime *> runtimes_(device_count);
        for (int device_id = 0; device_id < device_count; device_id++) {

            if (_current_runtime == nullptr) {
                auto runtime = new Runtime(device_type, device_id);
                runtime->_activate();
                runtimes_[device_id] = runtime;
                _current_runtime = runtime;
            }
        }
        _runtime_map[device_type] = runtimes_;
    }
}

Context::~Context() {
    shutdown();
}

void Context::setDevice(llaisysDeviceType_t device_type, int device_id) {
    // If doest not match the current runtime.
    if (_current_runtime == nullptr || _current_runtime->deviceType() != device_type || _current_runtime->deviceId() != device_id) {
        auto runtimes = _runtime_map[device_type];
        CHECK_ARGUMENT((size_t)device_id < runtimes.size() && device_id >= 0, "invalid device id");
        if (_current_runtime != nullptr) {
            _current_runtime->_deactivate();
        }
        if (runtimes[device_id] == nullptr) {
            runtimes[device_id] = new Runtime(device_type, device_id);
        }
        runtimes[device_id]->_activate();
        _current_runtime = runtimes[device_id];
    }
}

Runtime &Context::runtime() {
    ASSERT(_current_runtime != nullptr, "No runtime is activated, please call setDevice() first.");
    return *_current_runtime;
}

void Context::shutdown() {
    // shutdown 会先被前端 Python 的 _shutdown_llaisys 在退出程序时显示调用
    // 然后 Python 解释器退出，动态库卸载顺序开始
    // libcudart 可能先开始卸载，再卸载 libllaisys（即 LIB_LLAISYS）
    // Context 的析构函数再次被调用，这时如果继续调用 CUDA Runtime API 就会出错
    if (_is_shutdown) {
        return;
    }
    _is_shutdown = true;

    Runtime *current = _current_runtime;
    _current_runtime = nullptr;

    // Destroy current runtime first.
    if (current != nullptr) {
        delete current;
    }

    for (auto &runtime_entry : _runtime_map) {
        auto &runtimes = runtime_entry.second;
        for (auto &runtime : runtimes) {
            if (runtime != nullptr && runtime != current) {
                runtime->_activate();
                delete runtime;
            }
            runtime = nullptr;
        }
    }
    _runtime_map.clear();
}

// Global API to get thread-local context.
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace llaisys::core
