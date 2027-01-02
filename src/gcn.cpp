#include "internal.hpp"
#include <charconv>
#include <unordered_map>
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace duna::detail {
namespace {
void check(cl_int result,const char* what) {
    if(result!=CL_SUCCESS) throw std::runtime_error(std::string(what)+" (OpenCL "+std::to_string(result)+")");
}
#define CL_FUNCTIONS(X) \
    X(clGetPlatformIDs) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clReleaseContext) \
    X(clCreateCommandQueue) X(clReleaseCommandQueue) X(clCreateBuffer) X(clReleaseMemObject) \
    X(clEnqueueReadBuffer) X(clEnqueueWriteBuffer) X(clCreateProgramWithBinary) X(clBuildProgram) \
    X(clReleaseProgram) X(clCreateKernel) X(clReleaseKernel) X(clSetKernelArg) X(clEnqueueNDRangeKernel) \
    X(clGetEventProfilingInfo) X(clReleaseEvent) X(clFinish)

struct Gcn final : Engine {
#ifdef _WIN32
    HMODULE dll = nullptr;
#else
    void* dll = nullptr;
#endif
#define PROC(name) decltype(&::name) name = nullptr;
    CL_FUNCTIONS(PROC)
#undef PROC
    cl_device_id id{};
    cl_context ctx{};
    cl_command_queue queue{};
    std::unordered_map<const unsigned char*,cl_program> programs;
    ~Gcn() override {
        for(auto& [k,p]:programs) clReleaseProgram(p);
        if(queue) clReleaseCommandQueue(queue);
        if(ctx) clReleaseContext(ctx);
#ifdef _WIN32
        if(dll) FreeLibrary(dll);
#else
        if(dll) dlclose(dll);
#endif
    }
    cl_program getProgram(const Kernel& v) {
        auto it=programs.find(v.binary);
        if(it!=programs.end()) return it->second;
        cl_int err,status; auto binary=v.binary;
        cl_program prog=clCreateProgramWithBinary(ctx,1,&id,&v.bytes,&binary,&status,&err);
        check(err,"Load AMDCL2 binary"); check(status,"Binary status");
        auto built=clBuildProgram(prog,1,&id,nullptr,nullptr,nullptr);
        if(built!=CL_SUCCESS) { clReleaseProgram(prog); check(built,"Finalize AMDCL2 program"); }
        programs.emplace(v.binary,prog);
        return prog;
    }
    std::string str(cl_device_id d,cl_device_info key) {
        char data[1024]{};
        return clGetDeviceInfo(d,key,sizeof(data),data,nullptr)==CL_SUCCESS?data:"";
    }
    void init(u32 index) {
#ifdef _WIN32
        dll=LoadLibraryExW(L"OpenCL.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
#define SYMBOL GetProcAddress
#else
        dll=dlopen("libOpenCL.so.1",RTLD_NOW|RTLD_LOCAL);
#define SYMBOL dlsym
#endif
        require(dll!=nullptr,"Missing OpenCL loader");
        auto kernels=registry();
        require(std::any_of(kernels.begin(),kernels.end(),[](const Kernel& k){
            return std::string_view(k.target)!="spirv";
        }),"No native kernels. Install CLRX and rebuild.");
#define LOAD(name) name=reinterpret_cast<decltype(name)>(SYMBOL(dll,#name)); require(name!=nullptr,#name);
        CL_FUNCTIONS(LOAD)
#undef LOAD
#undef SYMBOL
        cl_uint n=0;
        check(clGetPlatformIDs(0,nullptr,&n),"Platforms");
        std::vector<cl_platform_id> platforms(n);
        check(clGetPlatformIDs(n,platforms.data(),nullptr),"Platforms");
        for(auto platform:platforms) {
            if(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,0,nullptr,&n)!=CL_SUCCESS || !n) continue;
            std::vector<cl_device_id> ids(n);
            check(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,n,ids.data(),nullptr),"Devices");
            for(auto d:ids) {
                cl_uint vendor=0,bits=0;
                clGetDeviceInfo(d,CL_DEVICE_VENDOR_ID,sizeof(vendor),&vendor,nullptr);
                clGetDeviceInfo(d,CL_DEVICE_ADDRESS_BITS,sizeof(bits),&bits,nullptr);
                auto target=str(d,CL_DEVICE_NAME);
                auto driver=str(d,CL_DRIVER_VERSION);
                if(vendor!=0x1002 || bits!=64 || (target!="Ellesmere" && target!="Baffin" && target!="gfx804")
                    || driver.find("HSAIL")==std::string::npos) continue;
                if(index) { --index; continue; }
                id=d;
                info.device=str(d,CL_DEVICE_BOARD_NAME_AMD);
                info.target=target;
                info.driver=driver;
                check(clGetDeviceInfo(d,CL_DEVICE_GLOBAL_MEM_SIZE,sizeof(info.vram),&info.vram,nullptr),"VRAM");
                check(clGetDeviceInfo(d,CL_DEVICE_WAVEFRONT_WIDTH_AMD,sizeof(info.wave),&info.wave,nullptr),"Wave size");
                require(info.wave==64,"Native ISA requires wave64");
                cl_int err;
                ctx=clCreateContext(nullptr,1,&id,nullptr,nullptr,&err);
                check(err,"Create OpenCL context");
                queue=clCreateCommandQueue(ctx,id,CL_QUEUE_PROFILING_ENABLE,&err);
                check(err,"Create profiling queue");
                return;
            }
        }
        throw std::runtime_error("No compatible Polaris PAL/HSAIL OpenCL device");
    }
    std::shared_ptr<Dispatch> sequence(Steps) override;
    std::shared_ptr<Memory> allocate(u32) override;
    std::shared_ptr<Dispatch> prepare(const Kernel&,Args,u32,u32,std::span<const u32>) override;
};
struct GcnMemory final : Memory {
    Gcn& d;
    cl_mem handle{};
    GcnMemory(Gcn& dev,u32 n):Memory(dev.shared_from_this(),n),d(dev) {
        cl_int err;
        handle=d.clCreateBuffer(d.ctx,CL_MEM_READ_WRITE,bytes,nullptr,&err);
        check(err,"Allocate VRAM");
    }
    ~GcnMemory() override { if(handle) d.clReleaseMemObject(handle); }
    void transfer(float* host,bool write) override {
        if(write) check(d.clEnqueueWriteBuffer(d.queue,handle,CL_TRUE,0,count*4ull,host,0,nullptr,nullptr),"Upload");
        else check(d.clEnqueueReadBuffer(d.queue,handle,CL_TRUE,0,count*4ull,host,0,nullptr,nullptr),"Download");
    }
    void transfer_range(float* host,u32 offset,u32 n,bool write) override {
        if(write) check(d.clEnqueueWriteBuffer(d.queue,handle,CL_TRUE,size_t(offset)*4ull,size_t(n)*4ull,host,0,nullptr,nullptr),"Upload");
        else check(d.clEnqueueReadBuffer(d.queue,handle,CL_TRUE,size_t(offset)*4ull,size_t(n)*4ull,host,0,nullptr,nullptr),"Download");
    }
};
struct GcnDispatch final : Dispatch {
    Gcn& d;
    cl_kernel kernel{};
    size_t global[2]{}, local[2]{};
    const char* source{};
    explicit GcnDispatch(Gcn& dev):d(dev){}
    ~GcnDispatch() override {
        if(kernel) d.clReleaseKernel(kernel);
    }
    void init(const Kernel& v,u32 x,u32 y,std::span<const u32> pc) {
        source=v.source;
        cl_int err;
        cl_program program=d.getProgram(v);
        kernel=d.clCreateKernel(program,v.op==Op::axpy?"axpy":"gemm",&err);
        check(err,"Create GCN kernel");
        for(u32 i=0;i<3;i++) {
            auto& buf=static_cast<GcnMemory&>(*args[i]);
            check(d.clSetKernelArg(kernel,i,sizeof(cl_mem),&buf.handle),"Set buffer");
        }
        for(u32 i=0;i<pc.size();i++) check(d.clSetKernelArg(kernel,i+3,4,&pc[i]),"Set argument");
        local[0]=v.group_size;
        local[1]=1;
        global[0]=size_t(x)*local[0]; global[1]=y;
    }
    cl_int enqueue(cl_event* event) {
        return d.clEnqueueNDRangeKernel(d.queue,kernel,2,nullptr,global,local,0,nullptr,event);
    }
    double launch(bool timed) override {
        cl_event first{},last{};
        cl_int status=CL_SUCCESS;
        if(parts.empty()) status=enqueue(timed?&first:nullptr);
        for(size_t i=0;i<parts.size() && status==CL_SUCCESS;i++) {
            auto& p=static_cast<GcnDispatch&>(*parts[i]);
            cl_event* event=i==0?&first:(i+1==parts.size()?&last:nullptr);
            status=p.enqueue(timed?event:nullptr);
        }
        auto endStatus=d.clFinish(d.queue);
        cl_ulong start=0,end=0;
        cl_int a=CL_SUCCESS,b=CL_SUCCESS;
        if(timed && status==CL_SUCCESS && endStatus==CL_SUCCESS) {
            a=d.clGetEventProfilingInfo(first,CL_PROFILING_COMMAND_START,sizeof(start),&start,nullptr);
            b=d.clGetEventProfilingInfo(last?last:first,CL_PROFILING_COMMAND_END,sizeof(end),&end,nullptr);
        }
        if(first) d.clReleaseEvent(first);
        if(last) d.clReleaseEvent(last);
        check(status,"Dispatch"); check(endStatus,"Finish");
        if(!timed) return 0;
        check(a,"Start timestamp"); check(b,"End timestamp");
        require(end>start,"Invalid GCN timestamps");
        return (end-start)*1.e-6;
    }
    Stats inspect() override {
        std::string_view text(source?source:"");
        auto number=[&](std::string_view tag) {
            auto i=text.find(tag);
            u32 value=0;
            if(i!=text.npos) {
                auto first=text.find_first_not_of(" \t",i+tag.size());
                if(first!=text.npos) std::from_chars(text.data()+first,text.data()+text.size(),value);
            }
            return value;
        };
        return {number(".vgprsnum"),number(".sgprsnum"),number(".localsize"),std::string(text)};
    }
};
std::shared_ptr<Dispatch> Gcn::sequence(Steps steps) {
    auto out=std::make_shared<GcnDispatch>(*this);
    out->args=steps.front()->args;
    out->parts=std::move(steps);
    return out;
}
std::shared_ptr<Memory> Gcn::allocate(u32 n) { return std::make_shared<GcnMemory>(*this,n); }
std::shared_ptr<Dispatch> Gcn::prepare(const Kernel& v,Args args,u32 x,u32 y,std::span<const u32> pc) {
    auto out=std::make_shared<GcnDispatch>(*this);
    out->args=std::move(args);
    out->init(v,x,y,pc);
    return out;
}
}
std::shared_ptr<Engine> gcn(u32 index) {
    auto engine=std::make_shared<Gcn>();
    engine->init(index);
    return engine;
}
}

