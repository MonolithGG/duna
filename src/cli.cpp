#include "duna.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>

using namespace duna;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Vec=std::vector<float>;

struct Dataset {
    Job job;
    Vec a,b,ref;
    explicit Dataset(Job j):job(j),a(j.op==Op::gemm?j.m*j.k:j.n),b(j.k*j.n),ref(j.m*j.n) {
        // Exact FP32 reference for these bounded dyadic inputs, including the full stress suite.
        std::mt19937 rand(17171+j.n);
        for(auto* v:{&a,&b})
            for(auto& x:*v) x=(int(rand()%65)-32)*0.03125f;
        if(j.op==Op::axpy) {
            for(size_t i=0;i<a.size();i++) ref[i]=a[i]*j.alpha+b[i];
        } else {
            std::vector<std::thread> threads;
            u32 workers=std::min({j.m,12u,std::max(1u,std::thread::hardware_concurrency())});
            for(u32 w=0;w<workers;++w) threads.emplace_back([&,w]{
                for(u32 row=w;row<j.m;row+=workers) {
                    float* out=ref.data()+row*j.n;
                    for(u32 q=0;q<j.k;q++) {
                        float av=a[row*j.k+q];
                        const float* bv=b.data()+q*j.n;
                        for(u32 col=0;col<j.n;col++) out[col]+=av*bv[col];
                    }
                }
            });
            for(auto& t:threads) t.join();
        }
    }
    void verify(const Vec& out,const std::string& name) const {
        for(size_t i=0;i<ref.size();i++) if(out[i]!=ref[i])
            throw std::runtime_error(name+" failed @"+std::to_string(i)+" expected "+
                                     std::to_string(ref[i])+" got "+std::to_string(out[i]));
    }
    double rate(double ms) const {
        return job.op==Op::axpy?12.e-6*job.n/ms:2.e-6*job.m*job.n*job.k/ms;
    }
};
struct Case {
    const Dataset& data;
    Buffer a,b,c;
    Vec out;
    double upload=0,download=0;
    Case(Device& d,const Dataset& set):data(set),a(d.allocate(u32(set.a.size()))),
        b(d.allocate(u32(set.b.size()))),c(d.allocate(u32(set.ref.size()))),out(set.ref.size()) {
        auto start=Clock::now();
        a.write(data.a); b.write(data.b);
        upload=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    void verify(const Plan& p) {
        std::fill(out.begin(),out.end(),std::numeric_limits<float>::quiet_NaN());
        c.write(out);
        p.run();
        auto start=Clock::now();
        c.read(out);
        download=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        data.verify(out,p.name());
    }
};
void negative(auto fn) {
    try { fn(); } catch(const std::runtime_error&) { return; }
    throw std::runtime_error("Invalid call accepted");
}
void test(Device& d) {
    u32 checked=0;
    auto run=[&](Job j){
        Dataset data(j);
        Case t(d,data);
        auto variants=d.variants(j);
        if(variants.empty() && d.info().target=="spirv") throw std::runtime_error("Missing fallback");
        for(auto& name:variants) {
            auto plan=d.prepare(j,t.a,t.b,t.c,name);
            t.verify(plan);
            if(!(plan.time_ms()>0)) throw std::runtime_error("No timestamp");
            ++checked;
        }
    };
    for(auto n:{1u,3u,4u,63u,64u,255u,257u,511u,1027u,65537u}) run(Job::axpy(n,-1.25f));
    run(Job::gemm(128,128,8)); run(Job::gemm(128,128,16)); run(Job::gemm(128,128,24));
    run(Job::gemm(1,1,1)); run(Job::gemm(19,35,17)); run(Job::gemm(128,256,128));
    run(Job::gemm(256,128,64)); run(Job::gemm(65,33,7)); run(Job::gemm(32,32,8));
    auto x=d.allocate(8),y=d.allocate(8),z=d.allocate(8);
    negative([&]{ d.allocate(0); });
    negative([&]{ d.variants(Job::gemm(65536,65536,1)); });
    negative([&]{ d.prepare(Job::axpy(7,1),x,y,z); });
    negative([&]{ d.prepare(Job::axpy(8,1),x,y,x); });
    negative([&]{ d.prepare(Job::axpy(8,1),x,y,z,"unknown"); });
    negative([&]{ x.write(Vec(4)); });
    Dataset data(Job::axpy(4099,0.75f));
    Case t(d,data);
    auto tuned=d.tune(data.job,t.a,t.b,t.c,5,data.ref);
    negative([&]{d.tune(data.job,t.a,t.b,t.c,3,Vec(data.ref.size(),99));});
    t.verify(tuned);
    std::cout<<"PASS "<<checked<<" kernels/shapes + validation + tune "<<tuned.name()<<"\n";
}
struct Row {
    Plan plan;
    Stats stats;
    std::vector<double> times;
    double download;
};
void bench(Device& d,const Dataset& data,u32 samples,std::ofstream& csv,std::ofstream& profile) {
    auto j=data.job;
    auto names=d.variants(j);
    if(names.empty()) return;
    std::string op=j.op==Op::axpy?"axpy":"gemm",unit=j.op==Op::axpy?"GB/s":"GFLOP/s";
    std::cout<<d.info().target<<" "<<op<<" "<<j.m<<"x"<<j.n<<"x"<<j.k<<"\n";
    Case t(d,data);
    std::vector<Row> rows;
    for(auto& name:names) {
        auto p=d.prepare(j,t.a,t.b,t.c,name);
        t.verify(p);
        auto stats=p.inspect();
        if(!stats.assembly.empty()) std::ofstream("reports/isa/"+name+".s")<<stats.assembly;
        rows.push_back({p,std::move(stats),{},t.download});
    }
    std::mt19937 random(12345);
    for(u32 i=0;i<samples+4;i++) {
        std::shuffle(rows.begin(),rows.end(),random);
        for(auto& r:rows) {
            double ms=r.plan.time_ms();
            if(i>=4) r.times.push_back(ms);
        }
    }
    for(auto& r:rows) std::sort(r.times.begin(),r.times.end());
    auto median=[&](const Row& r){return r.times[samples/2];};
    std::sort(rows.begin(),rows.end(),[&](const Row& a,const Row& b){return median(a)<median(b);});
    for(auto& r:rows) {
        auto m=median(r);
        auto& s=r.stats;
        std::cout<<(&r==&rows.front()?" * ":"   ")<<std::left<<std::setw(29)<<r.plan.name()<<std::right
                 <<std::fixed<<std::setprecision(4)<<std::setw(9)<<m<<" ms  "<<std::setprecision(2)
                 <<std::setw(8)<<data.rate(m)<<" "<<unit<<"  VGPR "<<s.vgpr<<"\n";
        csv<<std::fixed<<std::setprecision(6)<<std::quoted(d.info().device)<<","<<std::quoted(d.info().driver)<<","
           <<d.info().target<<","<<op<<","<<j.m<<","<<j.n<<","<<j.k<<","<<r.plan.name()<<","
           <<samples<<","<<r.times[samples/10]<<","<<m<<","<<r.times[samples*9/10]<<","<<data.rate(m)
           <<","<<unit<<","<<s.vgpr<<","<<s.sgpr<<","<<s.lds<<","<<t.upload<<","<<r.download<<",PASS\n";
    }
    profile<<"DUNA1 "<<d.info().target<<" "<<std::quoted(d.info().device)<<" "<<std::quoted(d.info().driver)
           <<" "<<op<<" "<<j.m<<" "<<j.n<<" "<<j.k<<" "<<rows.front().plan.name()
           <<" "<<std::fixed<<std::setprecision(8)<<median(rows.front())<<"\n";
    profile.flush();
    csv.flush();
}
int main(int argc,char** argv) try {
    std::cout<<std::unitbuf;
    std::string action=argc>1?argv[1]:"info";
    std::string mode=argc>2?argv[2]:"--quick";
    if((action!="info" && action!="test" && action!="bench") ||
       (mode!="--quick" && mode!="--full")) {
        std::cerr<<"duna [info | test | bench [--quick | --full]]\n"; return 2;
    }
    std::vector<Device> devices;
    devices.emplace_back(Backend::vulkan);
    try { devices.emplace_back(Backend::gcn); }
    catch(const std::exception& e){std::cerr<<"GCN unavailable: "<<e.what()<<"\n";}
    for(auto& d:devices) {
        auto& info=d.info();
        std::cout<<info.device<<" | "<<info.target<<" | "<<info.driver<<" | "<<(info.vram>>20)
                 <<" MiB | wave"<<info.wave<<"\n";
        if(action=="test") test(d);
    }
    if(action=="bench") {
        fs::create_directories("reports/isa");
        std::ofstream profile("reports/"+mode.substr(2)+".profile");
        profile.exceptions(std::ios::failbit|std::ios::badbit);
        std::ofstream csv("reports/"+mode.substr(2)+".csv");
        csv.exceptions(std::ios::failbit|std::ios::badbit);
        csv<<"device,driver,target,op,m,n,k,kernel,samples,p10_ms,median_ms,p90_ms,rate,unit,vgpr,sgpr,lds_bytes,upload_ms,download_ms,check\n";
        auto go=[&](Job j,u32 count){
            Dataset data(j);
            for(auto& d:devices) bench(d,data,count,csv,profile);
        };
        if(mode=="--full") {
            go(Job::axpy(1<<23,1.25f),41);
            go(Job::axpy((1<<24)+3,1.25f),31);
            go(Job::gemm(512,512,512),31); go(Job::gemm(1024,1024,1024),31);
            go(Job::gemm(1024,2048,512),25); go(Job::gemm(2048,2048,2048),17);
            go(Job::gemm(513,1025,257),17);
        } else {
            go(Job::axpy(1<<23,1.25f),15);
            go(Job::gemm(1024,1024,1024),11);
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::cerr<<"FAIL "<<e.what()<<"\n"; return 1;
}
