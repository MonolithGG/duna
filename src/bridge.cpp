#include "duna.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
using namespace duna;
struct Operation {
    Device gpu;
    Buffer a,b,c;
    Plan plan;
    Operation(Job j,const char* profile):gpu(Device::select(j,profile)) {
        if(gpu.variants(j).empty()) throw std::runtime_error("Unsupported shape");
        a=gpu.allocate(j.op==Op::axpy?j.n:j.m*j.k);
        b=gpu.allocate(j.k*j.n);
        c=gpu.allocate(j.m*j.n);
        plan=gpu.prepare(j,a,b,c);
    }
};
thread_local char error[512];
void failure(const std::exception& e) { std::snprintf(error,sizeof(error),"%s",e.what()); }
}
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
API const char* duna_error() noexcept {return error;}
API Operation* duna_create(unsigned op,unsigned m,unsigned n,unsigned k,float alpha,const char* profile) noexcept {
    try {
        if(op>1 || !profile) throw std::runtime_error("Invalid configuration");
        return new Operation(op?Job::gemm(m,n,k):Job::axpy(n,alpha),profile);
    } catch(const std::exception& e) { failure(e); return nullptr; }
}
API int duna_compute(Operation* p,const float* a,const float* b,float* c) noexcept {
    try {
        if(!p || !a || !b || !c) throw std::runtime_error("Empty tensor");
        p->a.write({a,p->a.size()}); p->b.write({b,p->b.size()});
        p->plan.run(); p->c.read({c,p->c.size()});
        return 0;
    } catch(const std::exception& e) { failure(e); return 1; }
}
API void duna_destroy(Operation* p) noexcept { delete p; }
