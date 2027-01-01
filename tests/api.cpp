#include "duna.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
using namespace duna;
using Vec=std::vector<float>;
void expect(bool ok) { if(!ok) throw std::runtime_error("Public API check failed"); }

void sequence(Device& d,std::ostream& csv) {
    constexpr u32 n=32771;
    const auto job=Job::axpy(n,1.f);
    auto a=d.allocate(n), b=d.allocate(n), c=d.allocate(n), temp=d.allocate(n);
    Vec x(n),y(n),out(n);
    for(u32 i=0;i<n;i++) { x[i]=float(i); y[i]=float(int(i%11)-5); }
    a.write(x); b.write(y);
    auto first=d.prepare(job,a,b,c);
    auto next=d.prepare(job,c,b,temp);
    auto last=d.prepare(job,temp,b,c);
    std::vector<Plan> steps{first};
    for(int i=0;i<8;i++) {steps.push_back(next); steps.push_back(last);}
    auto pair=d.sequence(std::array{next,last});
    std::vector<Plan> nested(9,pair);
    nested[0]=first;
    auto batch=d.sequence(nested);
    auto verify=[&]{
        c.read(out);
        for(u32 i=0;i<n;i++) expect(out[i]==x[i]+17*y[i]);
    };
    expect(batch.time_ms()>0);
    verify();
    auto run=[&](bool batched) {
        auto start=std::chrono::steady_clock::now();
        if(batched) batch.run();
        else for(auto& step:steps) step.run();
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    };
    std::vector<double> times[2];
    for(int i=0;i<46;i++) {
        for(int j=0;j<2;j++) {
            int which=(i+j)%2;
            double elapsed=run(which!=0);
            if(i>=5) times[which].push_back(elapsed);
        }
    }
    verify();
    for(auto& t:times) std::sort(t.begin(),t.end());
    csv<<d.info().target<<","<<n<<",17,41,"<<times[0][20]<<","<<times[1][20]<<","<<times[0][20]/times[1][20]<<",PASS\n";
    std::cout<<"PASS sequence "<<d.info().target<<" 17 launches "<<times[0][20]<<" us -> "<<times[1][20]<<" us\n";
}
void custom(Device& d) {
    std::ifstream in("build/vk_axpy_x1_256.spv",std::ios::binary|std::ios::ate);
    expect(bool(in));
    size_t length=size_t(in.tellg());
    std::vector<u32> code(length/4);
    in.seekg(0); in.read(reinterpret_cast<char*>(code.data()),length);
    expect(bool(in));
    auto a=d.allocate(7),b=d.allocate(7),c=d.allocate(7);
    a.write(Vec(7,2)); b.write(Vec(7,-1));
    auto plan=d.spirv(code,a,b,c,1,1,std::array<u32,2>{std::bit_cast<u32>(1.5f),7});
    plan.run();
    Vec out(7);
    c.read(out); expect(out==Vec(7,2));
    std::cout<<"PASS custom SPIR-V\n";
}
void numerical(Device& d) {
    constexpr u32 m=128,n=128,k=128;
    auto j=Job::gemm(m,n,k);
    auto a=d.allocate(m*k),b=d.allocate(k*n),c=d.allocate(m*n);
    Vec x(m*k),y(k*n),out(m*n);
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> dist(-1,1);
    for(auto* v:{&x,&y}) for(float& f:*v) f=dist(rng);
    a.write(x); b.write(y);
    std::vector<double> ref(m*n);
    for(u32 i=0;i<m;i++) for(u32 l=0;l<k;l++) for(u32 h=0;h<n;h++)
        ref[i*n+h]+=double(x[i*k+l])*y[l*n+h];
    double err=0;
    for(auto& name:d.variants(j)) {
        c.write(Vec(m*n,std::numeric_limits<float>::quiet_NaN()));
        d.prepare(j,a,b,c,name).run(); c.read(out);
        for(size_t i=0;i<out.size();i++) {
            auto diff=std::abs(out[i]-ref[i]);
            expect(diff<5.e-5); err=std::max(err,diff);
        }
    }
    std::cout<<"PASS random FP32 vs FP64 "<<d.info().target<<" max abs "<<err<<"\n";
}
void profile(const std::string& path,u32 n) {
    std::ifstream in(path);
    double best=std::numeric_limits<double>::infinity();
    std::string name,line;
    while(std::getline(in,line)) {
        std::string v,t,b,d,op,kernel;
        u32 x,y,z;
        double ms;
        std::istringstream row(line);
        if(row>>v>>t>>std::quoted(b)>>std::quoted(d)>>op>>x>>y>>z>>kernel>>ms)
            if(op=="gemm" && x==n && y==n && z==n && ms<best) {best=ms;name=kernel;}
    }
    expect(!name.empty());
    auto job=Job::gemm(n,n,n);
    auto d=Device::select(job,path);
    auto a=d.allocate(n*n),b=d.allocate(n*n),c=d.allocate(n*n);
    a.write(Vec(n*n,0.5f)); b.write(Vec(n*n,0.25f));
    auto p=d.prepare(job,a,b,c);
    expect(p.name()==name);
    p.run();
    Vec out(n*n);
    c.read(out); expect(out==Vec(n*n,float(n)*0.125f));
    std::cout<<"PASS profile "<<n<<" "<<p.name()<<"\n";
}
int main(int argc,char** argv) try {
    expect(argc==2);
    std::ofstream csv("reports/sequence.csv");
    csv<<"target,elements,steps,samples,separate_wall_us,batch_wall_us,speedup,check\n";
    Device vk; custom(vk); sequence(vk,csv); numerical(vk);
    std::vector<Device> devices;
    try{ devices.emplace_back(Backend::gcn); } catch(const std::runtime_error&){ std::cout<<"SKIP GCN\n"; }
    for(auto& d:devices) { sequence(d,csv); numerical(d); }
    profile(argv[1],1024);
    if(std::string(argv[1])=="reports/full.profile") { profile(argv[1],512); profile(argv[1],2048); }
    return 0;
} catch(const std::exception& e) {std::cerr<<"FAIL "<<e.what()<<"\n"; return 1;}
