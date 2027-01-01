#include "duna.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <vector>
using namespace duna;
int main(int argc,char** argv) try {
    std::ofstream csv(argc==2?argv[1]:"reports/transfer.csv");
    csv<<"target,bytes,samples,upload_ms,download_ms,check\n";
    std::vector<Device> devices;
    devices.emplace_back();
    try { devices.emplace_back(Backend::gcn); } catch(const std::runtime_error&) {}
    for(auto& d:devices) for(u32 n:{262144u,4194304u}) {
        auto b=d.allocate(n);
        std::vector<float> x(n,1.25f),y(n);
        std::vector<double> wr,rd;
        for(int i=0;i<14;i++) {
            x[n-1]=float(i);
            using Clock=std::chrono::steady_clock;
            auto t0=Clock::now(); b.write(x);
            auto t1=Clock::now(); b.read(y);
            auto t2=Clock::now();
            if(x!=y) throw std::runtime_error("Transfer mismatch");
            if(i>=3) {
                wr.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());
                rd.push_back(std::chrono::duration<double,std::milli>(t2-t1).count());
            }
        }
        std::sort(wr.begin(),wr.end()); std::sort(rd.begin(),rd.end());
        csv<<d.info().target<<","<<4*n<<",11,"<<wr[5]<<","<<rd[5]<<",PASS\n";
        std::cout<<"PASS transfer "<<d.info().target<<" "<<4*n<<" bytes, upload "<<wr[5]<<" ms, download "<<rd[5]<<" ms\n";
    }
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
