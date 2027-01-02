#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace duna {
using u32 = std::uint32_t;
enum class Backend { vulkan, gcn };
enum class Op { axpy, gemm };
struct Job {
    Op op;
    u32 m, n, k;
    float alpha;
    static Job axpy(u32 count, float alpha) { return {Op::axpy,1,count,1,alpha}; }
    static Job gemm(u32 rows,u32 cols,u32 inner) { return {Op::gemm,rows,cols,inner,1}; }
};
struct Info {
    std::string device, driver, target;
    std::uint64_t vram = 0;
    u32 wave = 0;
};
struct Stats {
    u32 vgpr = 0, sgpr = 0, lds = 0;
    std::string assembly;
};
namespace detail { struct Engine; struct Memory; struct Dispatch; }

class Buffer {
    friend class Device;
    std::shared_ptr<detail::Memory> mem;
public:
    u32 size() const;
    void write(std::span<const float>) const;
    void write(std::span<const float>, u32 offset) const;
    void read(std::span<float>) const;
    void read(std::span<float>, u32 offset) const;
};

class Plan {
    friend class Device;
    std::shared_ptr<detail::Dispatch> dispatch;
public:
    std::string name() const;
    void run() const;                        // Synchronous. Buffers stay on device.
    double time_ms() const;                  // One dispatch, device timestamps.
    Stats inspect() const;
};

class Device {
    std::shared_ptr<detail::Engine> engine;
    Job profiled{};
    std::string winner;
public:
    explicit Device(Backend backend = Backend::vulkan, u32 index = 0);
    // Select the fastest matching backend and variant before allocating buffers.
    // If no record matches, use a shape-dependent Vulkan default.
    static Device select(Job job, const std::string& profile);
    const Info& info() const;
    Buffer allocate(u32 floats) const;
    std::vector<std::string> variants(Job job) const;
    // Row-major, out-of-place. A, B and C must be allocated by this device.
    Plan prepare(Job job, Buffer a, Buffer b, Buffer c, std::string variant = {}) const;
    // Benchmarks eligible kernels on the supplied buffers and returns the fastest.
    // Overwrites C. Inputs must be initialized. All calls use the same queue.
    Plan tune(Job job, Buffer a, Buffer b, Buffer c, u32 samples = 9,
              std::span<const float> reference = {}) const;
    // Keep dependencies on the GPU and wait only once for the whole sequence.
    Plan sequence(std::span<const Plan> steps) const;
    // Three SSBOs (set 0, bindings 0..2), entry "main", optional push data.
    Plan spirv(std::span<const u32> code, Buffer a, Buffer b, Buffer c,
               u32 groups_x, u32 groups_y = 1, std::span<const u32> constants = {}) const;
};
}
