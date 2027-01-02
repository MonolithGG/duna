#include "duna.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using namespace duna;
struct Pool {
    std::mutex mu;
    std::weak_ptr<Device> vk;
    std::weak_ptr<Device> gcn;
    bool gcnUnavailable=false;
    std::pair<std::shared_ptr<Device>,std::string> select(Job j,const char* profile) {
        std::lock_guard lock(mu);
        auto vkd=vk.lock();
        if(!vkd) { vkd=std::make_shared<Device>(Backend::vulkan); vk=vkd; }
        std::shared_ptr<Device> gcnd=gcn.lock();
        std::ifstream file(profile);
        std::string line,bestName;
        bool useGcn=false;
        double lowest=std::numeric_limits<double>::infinity();
        while(std::getline(file,line)) {
            std::istringstream in(line);
            std::string version,target,board,driver,name,op;
            u32 m,n,k;
            double ms;
            if(!(in>>version>>target>>std::quoted(board)>>std::quoted(driver)>>op>>m>>n>>k>>name>>ms)) continue;
            if(version!="DUNA1" || !(ms>0 && ms<lowest) || m!=j.m || n!=j.n || k!=j.k ||
               op!=(j.op==Op::gemm?"gemm":"axpy")) continue;
            if(target!="spirv" && !gcnd && !gcnUnavailable) {
                try { gcnd=std::make_shared<Device>(Backend::gcn); gcn=gcnd; }
                catch(const std::runtime_error&) { gcnUnavailable=true; }
            }
            if(target!="spirv" && !gcnd) continue;
            const auto& d=(target=="spirv")?*vkd:*gcnd;
            if(d.info().device!=board || d.info().driver!=driver || d.info().target!=target) continue;
            auto names=d.variants(j);
            if(std::find(names.begin(),names.end(),name)==names.end()) continue;
            lowest=ms; bestName=name; useGcn=(target!="spirv");
        }
        return {useGcn?gcnd:vkd,bestName};
    }
};
Pool& pool() { static Pool p; return p; }
struct Operation {
    std::shared_ptr<Device> gpu;
    Buffer a,b,c;
    Plan plan;
    Operation(std::pair<std::shared_ptr<Device>,std::string> sel,Job j):gpu(std::move(sel.first)) {
        if(gpu->variants(j).empty()) throw std::runtime_error("Unsupported shape");
        a=gpu->allocate(j.op==Op::axpy?j.n:j.m*j.k);
        b=gpu->allocate(j.k*j.n);
        c=gpu->allocate(j.m*j.n);
        plan=gpu->prepare(j,a,b,c,sel.second);
    }
    Operation(Job j,const char* profile):Operation(pool().select(j,profile),j) {}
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
