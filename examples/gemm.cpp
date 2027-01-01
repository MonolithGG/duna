#include "duna.hpp"
#include <iostream>
#include <vector>

int main() try {
    constexpr unsigned n=1024;
    auto job=duna::Job::gemm(n,n,n);
    auto gpu=duna::Device::select(job,"reports/full.profile");
    auto a=gpu.allocate(n*n), b=gpu.allocate(n*n), c=gpu.allocate(n*n);
    std::vector<float> x(n*n,0.5f), y(n*n,0.25f), result(n*n);
    a.write(x);
    b.write(y);
    auto plan=gpu.prepare(job,a,b,c);
    plan.run();
    double ms=plan.time_ms();
    c.read(result);
    if(result!=std::vector<float>(n*n,n*0.125f)) return 1;
    std::cout<<gpu.info().device<<" | "<<plan.name()<<" | "<<ms<<" ms | C[0] = "<<result[0]<<"\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
