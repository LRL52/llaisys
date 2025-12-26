-- NVIDIA / CUDA build configuration

target("llaisys-device-nvidia")
    set_kind("static")
    add_rules("cuda")
    set_policy("build.cuda.devlink", true)
    set_languages("cxx17")
    set_warnings("all", "error")
    if not is_plat("windows") then
        add_cxflags("-fPIC", "-Wno-unknown-pragmas")
        add_cuflags("-Xcompiler=-fPIC")
        add_culdflags("-Xcompiler=-fPIC")
    end

    -- CUDA 12.8 installation path
    -- add_includedirs("/usr/local/cuda-12.8/include", {public = true})

    -- RTX4090 (sm_89); adjust if needed
    add_cuflags("-arch=sm_89")

    -- local helper headers
    add_includedirs("../src/device/nvidia", {public = true})

    add_files("../src/device/nvidia/*.cu")

    on_install(function (target) end)
target_end()

-- Ensure NVIDIA runtime objects are linked after core device layer
target("llaisys-device")
    add_deps("llaisys-device-nvidia")
target_end()

-- Ensure the final shared library links CUDA runtime
target("llaisys")
    add_syslinks("cudart", "cudadevrt")
    -- add_linkdirs("/usr/local/cuda-12.8/lib64")
    -- add_includedirs("/usr/local/cuda-12.8/include")
target_end()
