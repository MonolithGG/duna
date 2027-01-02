#include "internal.hpp"
#include <bit>
#include <cmath>
#include <limits>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <optional>
#include <random>

namespace duna {
using namespace detail;
Device::Device(Backend b,u32 i):engine(b == Backend::vulkan ? vulkan(i) : gcn(i)){}
const Info& Device::info() const { return engine->info; }
Buffer Device::allocate(u32 n) const {
    require(n && n <= 0x3ffffffc, "Buffer size must be 1..1073741820 floats");
    Buffer b;
    b.mem = engine->allocate(n);
    return b;
}
u32 Buffer::size() const { return mem ? mem->count : 0; }
void Buffer::write(std::span<const float> data) const {
    require(mem && data.size()==size(),"Upload size mismatch");
    mem->transfer(const_cast<float*>(data.data()),true);
}
void Buffer::write(std::span<const float> data, u32 offset) const {
    require(mem && uint64_t(offset)+data.size()<=size(),"Upload range out of bounds");
    if(data.empty()) return;
    mem->transfer_range(const_cast<float*>(data.data()),offset,u32(data.size()),true);
}
void Buffer::read(std::span<float> data) const {
    require(mem && data.size()==size(),"Download size mismatch");
    mem->transfer(data.data(),false);
}
void Buffer::read(std::span<float> data, u32 offset) const {
    require(mem && uint64_t(offset)+data.size()<=size(),"Download range out of bounds");
    if(data.empty()) return;
    mem->transfer_range(data.data(),offset,u32(data.size()),false);
}
std::string Plan::name() const { return dispatch ? dispatch->label : ""; }
void Plan::run() const { require(bool(dispatch),"Empty plan"); dispatch->launch(false); }
double Plan::time_ms() const { require(bool(dispatch),"Empty plan"); return dispatch->launch(true); }
Stats Plan::inspect() const { require(bool(dispatch),"Empty plan"); return dispatch->inspect(); }

static bool eligible(const Kernel& v,const Info& info,Job j) {
    if (v.target != info.target || v.op != j.op) return false;
    if (j.op == Op::axpy || !v.align_k) return true;
    return j.m%v.tile_y==0 && j.n%v.tile_x==0 && j.k%v.align_k==0;
}
static void validate(Job j) {
    require((j.op==Op::gemm || (j.op==Op::axpy && j.m==1 && j.k==1)) && j.m && j.n && j.k,
            "Invalid operation or zero dimension");
    for (auto n : {uint64_t(j.m)*j.k,uint64_t(j.k)*j.n,uint64_t(j.m)*j.n})
        require(n<=0x3ffffffc,"Shape exceeds 32-bit byte addressing");
}
std::vector<std::string> Device::variants(Job j) const {
    validate(j);
    std::vector<std::string> out;
    for (auto& v: registry()) if (eligible(v,info(),j)) out.emplace_back(v.name);
    return out;
}
Device Device::select(Job j,const std::string& path) {
    validate(j);
    std::ifstream file(path);
    Device vk;
    std::optional<Device> native;
    bool tried=false;
    Device result=vk;
    double lowest=std::numeric_limits<double>::infinity();
    std::string line;
    while(std::getline(file,line)) {
        std::istringstream in(line);
        std::string version,target,board,driver,name,op;
        u32 m,n,k;
        double ms;
        if(!(in>>version>>target>>std::quoted(board)>>std::quoted(driver)>>op>>m>>n>>k>>name>>ms)) continue;
        if(version!="DUNA1" || !(ms>0 && ms<lowest) || m!=j.m || n!=j.n || k!=j.k ||
           op!=(j.op==Op::gemm?"gemm":"axpy")) continue;
        if(target!="spirv" && !tried) {
            tried=true;
            try { native.emplace(Backend::gcn); } catch(const std::runtime_error&) {}
        }
        if(target!="spirv" && !native) continue;
        const auto& d=target=="spirv"?vk:*native;
        if(d.info().device!=board || d.info().driver!=driver || d.info().target!=target) continue;
        auto names=d.variants(j);
        if(std::find(names.begin(),names.end(),name)==names.end()) continue;
        lowest=ms;
        result=d; result.winner=name; result.profiled=j;
    }
    return result;
}
Plan Device::prepare(Job j,Buffer a,Buffer b,Buffer c,std::string name) const {
    validate(j);
    for(auto& buf:{a,b,c}) require(buf.mem && buf.mem->owner==engine,"Foreign or empty buffer");
    require(a.mem!=c.mem && b.mem!=c.mem,"Output must not alias an input");
    require(a.size()==(j.op==Op::axpy?j.n:j.m*j.k) && b.size()==j.k*j.n && c.size()==j.m*j.n,
            "Shape mismatch");
    if(name.empty() && j.op==profiled.op && j.m==profiled.m && j.n==profiled.n && j.k==profiled.k)
        name=winner;
    if(name.empty() && j.op==Op::gemm && info().target=="spirv") {
        if(j.m<32 || j.n<32) name="vk_safe16";
        else if(j.m%64==0 && j.n%64==0 && j.k%16==0 && j.m*j.n>=512*512)
            name="vk_pipe_16x16_4x4_k16_p4";
    }
    for (auto& v:registry()) if ((name.empty() || name==v.name) && eligible(v,info(),j)) {
        std::array<u32,3> pc{j.m,j.n,j.k};
        if(j.op==Op::axpy) pc={std::bit_cast<u32>(j.alpha),j.n,0};
        Plan p;
        p.dispatch=engine->prepare(v,{a.mem,b.mem,c.mem},divup(j.n,v.tile_x),divup(j.m,v.tile_y),
                                   std::span(pc).first(j.op==Op::axpy ? 2 : 3));
        p.dispatch->label=v.name;
        return p;
    }
    throw std::runtime_error("No compatible kernel for shape/variant on "+info().target);
}
Plan Device::sequence(std::span<const Plan> plans) const {
    require(!plans.empty(),"Empty sequence");
    Steps steps;
    for(auto& p:plans) {
        auto& part=p.dispatch;
        require(part && part->args[0]->owner==engine,"Foreign or empty plan");
        if(part->parts.empty()) steps.push_back(part);
        else steps.insert(steps.end(),part->parts.begin(),part->parts.end());
    }
    Plan out;
    out.dispatch=engine->sequence(std::move(steps));
    out.dispatch->label="sequence";
    return out;
}
Plan Device::spirv(std::span<const u32> code,Buffer a,Buffer b,Buffer c,u32 gx,u32 gy,
                   std::span<const u32> pc) const {
    require(info().target=="spirv" && gx && gy && pc.size()<=32 && code.size()>=5 && code[0]==0x07230203,
            "Invalid Vulkan dispatch");
    for (auto& buf:{a,b,c}) require(buf.mem && buf.mem->owner==engine,"Foreign or empty buffer");
    Kernel v{"custom","spirv",Op::gemm,1,1,0,0,reinterpret_cast<const unsigned char*>(code.data()),code.size_bytes(),nullptr};
    Plan p;
    p.dispatch=engine->prepare(v,{a.mem,b.mem,c.mem},gx,gy,pc);
    p.dispatch->label=v.name;
    return p;
}
Plan Device::tune(Job j,Buffer a,Buffer b,Buffer c,u32 samples,std::span<const float> reference) const {
    require(samples>=3 && samples<=1000,"Expected 3..1000 samples");
    require(reference.empty() || reference.size()==c.size(),"Reference size mismatch");
    struct Candidate { Plan plan; std::vector<double> times; };
    std::vector<Candidate> candidates;
    std::vector<float> result(c.size()),first;
    for(auto& name:variants(j)) {
        auto p=prepare(j,a,b,c,name);
        std::fill(result.begin(),result.end(),std::numeric_limits<float>::quiet_NaN());
        c.write(result);
        p.run(); c.read(result);
        if(reference.empty()) { first=result; reference=first; }
        bool valid=true;
        for(size_t i=0;i<result.size();i++) {
            if(!std::isfinite(result[i]) || !std::isfinite(reference[i]) ||
               std::abs(result[i]-reference[i])>1.e-5f+1.e-4f*std::abs(reference[i])) {
                valid=false;
                break;
            }
        }
        if(valid) candidates.push_back({p,{}});
    }
    require(!candidates.empty(),"No variant passed numerical validation");
    std::mt19937 random(42);
    for(u32 i=0;i<samples+3;i++) {
        std::shuffle(candidates.begin(),candidates.end(),random);
        for(auto& v:candidates) {
            auto ms=v.plan.time_ms();
            if(i>=3) v.times.push_back(ms);
        }
    }
    auto best=candidates.begin();
    for(auto it=candidates.begin();it!=candidates.end();++it) {
        std::sort(it->times.begin(),it->times.end());
        if(it->times[samples/2]<best->times[samples/2]) best=it;
    }
    best->plan.run();
    return best->plan;
}
}
