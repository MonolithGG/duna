#pragma once
#include "duna.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>

namespace duna::detail {
inline void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
constexpr u32 divup(u32 a,u32 b) { return a / b + (a % b != 0); }
struct Kernel {
    const char* name;
    const char* target;
    Op op;
    u32 tile_x, tile_y, align_k, group_size;
    const unsigned char* binary;
    size_t bytes;
    const char* source;
};
std::span<const Kernel> registry();
struct Memory {
    std::shared_ptr<Engine> owner;
    u32 count;
    size_t bytes;
    Memory(std::shared_ptr<Engine> e, u32 n):owner(std::move(e)),count(n),bytes(size_t(divup(n,4))*16){}
    virtual ~Memory() = default;
    virtual void transfer(float*,bool write) = 0;
    virtual void transfer_range(float* host, u32 offset, u32 n, bool write) {
        require(offset==0 && n==count,"Partial transfer unsupported");
        transfer(host,write);
    }
};
using Args = std::array<std::shared_ptr<Memory>,3>;
using Steps=std::vector<std::shared_ptr<Dispatch>>;
struct Dispatch {
    Steps parts;
    Args args;
    std::string label;
    virtual ~Dispatch() = default;
    virtual double launch(bool timed) = 0;
    virtual Stats inspect() = 0;
};
struct Engine : std::enable_shared_from_this<Engine> {
    Info info;
    virtual ~Engine() = default;
    virtual std::shared_ptr<Dispatch> sequence(Steps) = 0;
    virtual std::shared_ptr<Memory> allocate(u32) = 0;
    virtual std::shared_ptr<Dispatch> prepare(const Kernel&,Args,u32,u32,std::span<const u32>) = 0;
};
std::shared_ptr<Engine> vulkan(u32 index);
std::shared_ptr<Engine> gcn(u32 index);
}
