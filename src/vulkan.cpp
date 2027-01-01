#include "internal.hpp"
#include <vulkan/vulkan_core.h>
#include <cstring>
#include <functional>

namespace duna::detail {
namespace {
void check(VkResult v,const char* where) {
    if(v!=VK_SUCCESS) throw std::runtime_error(std::string(where)+" (Vulkan "+std::to_string(v)+")");
}
#define VK(call) check((call),#call)
struct Storage;
struct Vulkan final : Engine {
    std::shared_ptr<Storage> staging;
    size_t capacity=0;
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkDevice dev{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkFence fence{};
    VkDescriptorSetLayout bindings{};
    VkPipelineLayout layout{};
    VkPipelineCache cache{};
    PFN_vkGetShaderInfoAMD shaderInfo{};
    uint64_t mask{};
    ~Vulkan() override {
        if(dev) {
            vkDeviceWaitIdle(dev);
            staging.reset();
            vkDestroyPipelineCache(dev,cache,nullptr);
            vkDestroyPipelineLayout(dev,layout,nullptr);
            vkDestroyDescriptorSetLayout(dev,bindings,nullptr);
            vkDestroyFence(dev,fence,nullptr);
            vkDestroyCommandPool(dev,pool,nullptr);
            vkDestroyDevice(dev,nullptr);
        }
        if(instance) vkDestroyInstance(instance,nullptr);
    }
    void init(u32 index) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="Duna"; app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo=&app;
        VK(vkCreateInstance(&ci,nullptr,&instance));
        u32 count=0;
        VK(vkEnumeratePhysicalDevices(instance,&count,nullptr));
        require(count>index,"Vulkan GPU index unavailable");
        std::vector<VkPhysicalDevice> gpus(count);
        VK(vkEnumeratePhysicalDevices(instance,&count,gpus.data()));
        gpu=gpus[index];
        vkGetPhysicalDeviceProperties(gpu,&props);
        require(props.apiVersion>=VK_API_VERSION_1_1,"Vulkan 1.1 required");
        VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        if(props.apiVersion>=VK_API_VERSION_1_2) sg.pNext=&drv;
        VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,&sg};
        vkGetPhysicalDeviceProperties2(gpu,&p);
        info.device=props.deviceName;
        info.driver=drv.driverInfo[0]?drv.driverInfo:std::to_string(props.driverVersion);
        info.wave=sg.subgroupSize; info.target="spirv";
        vkGetPhysicalDeviceMemoryProperties(gpu,&mem);
        for(u32 i=0;i<mem.memoryHeapCount;i++)
            if(mem.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) info.vram+=mem.memoryHeaps[i].size;
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,nullptr);
        std::vector<VkQueueFamilyProperties> queues(count);
        vkGetPhysicalDeviceQueueFamilyProperties(gpu,&count,queues.data());
        u32 family=count;
        for (u32 i=0;i<count;i++) if((queues[i].queueFlags&VK_QUEUE_COMPUTE_BIT) && queues[i].timestampValidBits) {
            family=i;
            if(queues[i].queueFlags&VK_QUEUE_GRAPHICS_BIT) break;
        }
        require(family!=count,"Vulkan queue with compute timestamps required");
        mask=UINT64_MAX>>(64-queues[family].timestampValidBits);
        float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
        VK(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&count,nullptr));
        std::vector<VkExtensionProperties> exts(count);
        VK(vkEnumerateDeviceExtensionProperties(gpu,nullptr,&count,exts.data()));
        const char* ext=VK_AMD_SHADER_INFO_EXTENSION_NAME;
        for(auto& e:exts) if(!std::strcmp(e.extensionName,ext)) {
            di.enabledExtensionCount=1; di.ppEnabledExtensionNames=&ext;
        }
        VK(vkCreateDevice(gpu,&di,nullptr,&dev));
        if(di.enabledExtensionCount)
            shaderInfo=reinterpret_cast<PFN_vkGetShaderInfoAMD>(vkGetDeviceProcAddr(dev,"vkGetShaderInfoAMD"));
        vkGetDeviceQueue(dev,family,0,&queue);
        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex=family;
        VK(vkCreateCommandPool(dev,&poolInfo,nullptr,&pool));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(dev,&fi,nullptr,&fence));
        VkDescriptorSetLayoutBinding b[3]{};
        for(u32 i=0;i<3;i++) b[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo bi{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        bi.bindingCount=3; bi.pBindings=b;
        VK(vkCreateDescriptorSetLayout(dev,&bi,nullptr,&bindings));
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,128};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount=1; li.pSetLayouts=&bindings;
        li.pushConstantRangeCount=1; li.pPushConstantRanges=&range;
        VK(vkCreatePipelineLayout(dev,&li,nullptr,&layout));
        VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        VK(vkCreatePipelineCache(dev,&pci,nullptr,&cache));
    }
    VkCommandBuffer begin() {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool=pool; ai.commandBufferCount=1; ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VkCommandBuffer cmd{};
        VK(vkAllocateCommandBuffers(dev,&ai,&cmd));
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VK(vkBeginCommandBuffer(cmd,&bi));
        return cmd;
    }
    void submit(VkCommandBuffer cmd) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount=1; si.pCommandBuffers=&cmd;
        VK(vkResetFences(dev,1,&fence));
        VK(vkQueueSubmit(queue,1,&si,fence));
        VK(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX));
    }
    static void computeBarrier(VkCommandBuffer cmd) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    }
    static void barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    }
    std::shared_ptr<Dispatch> sequence(Steps) override;
    std::shared_ptr<Memory> allocate(u32) override;
    std::shared_ptr<Dispatch> prepare(const Kernel&,Args,u32,u32,std::span<const u32>) override;
};
struct Storage {
    Vulkan& d;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
    explicit Storage(Vulkan& owner):d(owner){}
    ~Storage() {
        if(mapped) vkUnmapMemory(d.dev,memory);
        vkDestroyBuffer(d.dev,buffer,nullptr);
        vkFreeMemory(d.dev,memory,nullptr);
    }
    void init(size_t bytes,bool staging) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        ci.size=bytes; ci.usage=VK_BUFFER_USAGE_TRANSFER_SRC_BIT|VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if(!staging) ci.usage|=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        VK(vkCreateBuffer(d.dev,&ci,nullptr,&buffer));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(d.dev,buffer,&req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize=req.size;
        VkMemoryPropertyFlags wanted=staging? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                                             : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        u32 best=UINT32_MAX;
        for(u32 i=0;i<d.mem.memoryTypeCount;i++) {
            auto flags=d.mem.memoryTypes[i].propertyFlags;
            if((req.memoryTypeBits&(1u<<i)) && (flags&wanted)==wanted) {
                best=i;
                if(staging ? !!(flags&VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : !(flags&VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) break;
            }
        }
        require(best!=UINT32_MAX,"No compatible memory type");
        ai.memoryTypeIndex=best;
        VK(vkAllocateMemory(d.dev,&ai,nullptr,&memory));
        VK(vkBindBufferMemory(d.dev,buffer,memory,0));
        if(staging) VK(vkMapMemory(d.dev,memory,0,bytes,0,&mapped));
    }
};
struct VkMemory final : Memory {
    Vulkan& d;
    Storage data;
    VkMemory(Vulkan& dev,u32 n):Memory(dev.shared_from_this(),n),d(dev),data(dev) {
        require(bytes<=dev.props.limits.maxStorageBufferRange,"Storage buffer too large");
        data.init(bytes,false);
    }
    void transfer(float* host,bool write) override {
        // One synchronous queue per device. All copies can reuse the same mapping.
        // Do not retain very large one-off transfers for the lifetime of the device.
        constexpr size_t budget=128ull<<20;
        std::shared_ptr<Storage> stage=d.staging;
        if(bytes>d.capacity) {
            stage=std::make_shared<Storage>(d);
            stage->init(bytes,true);
            if(bytes<=budget) { d.staging=stage; d.capacity=bytes; }
        }
        auto& temp=*stage;
        if(write) {
            std::memcpy(temp.mapped,host,count*4ull);
            std::memset(static_cast<char*>(temp.mapped)+count*4ull,0,bytes-count*4ull);
        }
        auto cmd=d.begin();
        VkBufferCopy copy{0,0,bytes};
        d.barrier(cmd);
        vkCmdCopyBuffer(cmd,write?temp.buffer:data.buffer,write?data.buffer:temp.buffer,1,&copy);
        if(!write) {
            VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        }
        VK(vkEndCommandBuffer(cmd));
        d.submit(cmd);
        vkFreeCommandBuffers(d.dev,d.pool,1,&cmd);
        if(!write) std::memcpy(host,temp.mapped,count*4ull);
    }
};
struct VkDispatch final : Dispatch {
    Vulkan& d;
    VkPipeline pipe{};
    VkDescriptorSet set{};
    std::vector<u32> constants;
    u32 gx{},gy{};
    VkDescriptorPool descriptors{};
    VkQueryPool queries{};
    VkCommandBuffer cmds[2]{};
    explicit VkDispatch(Vulkan& owner):d(owner){}
    ~VkDispatch() override {
        for(auto cmd:cmds) if(cmd) vkFreeCommandBuffers(d.dev,d.pool,1,&cmd);
        vkDestroyQueryPool(d.dev,queries,nullptr);
        vkDestroyDescriptorPool(d.dev,descriptors,nullptr);
        vkDestroyPipeline(d.dev,pipe,nullptr);
    }
    void init(const Kernel& v,u32 x,u32 y,std::span<const u32> pc) {
        require(x<=d.props.limits.maxComputeWorkGroupCount[0] && y<=d.props.limits.maxComputeWorkGroupCount[1],
                "Dispatch exceeds device limits");
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize=v.bytes; sm.pCode=reinterpret_cast<const u32*>(v.binary);
        VkShaderModule shader{};
        VK(vkCreateShaderModule(d.dev,&sm,nullptr,&shader));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module=shader;
        ci.stage.pName="main"; ci.layout=d.layout;
        auto result=vkCreateComputePipelines(d.dev,d.cache,1,&ci,nullptr,&pipe);
        vkDestroyShaderModule(d.dev,shader,nullptr);
        check(result,"Compute pipeline");
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.maxSets=1; pi.poolSizeCount=1; pi.pPoolSizes=&size;
        VK(vkCreateDescriptorPool(d.dev,&pi,nullptr,&descriptors));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool=descriptors; ai.descriptorSetCount=1; ai.pSetLayouts=&d.bindings;
        gx=x; gy=y; constants.assign(pc.begin(),pc.end());
        VK(vkAllocateDescriptorSets(d.dev,&ai,&set));
        for(u32 i=0;i<3;i++) {
            auto& buf=static_cast<VkMemory&>(*args[i]);
            VkDescriptorBufferInfo bi{buf.data.buffer,0,buf.bytes};
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet=set; w.dstBinding=i; w.descriptorCount=1;
            w.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; w.pBufferInfo=&bi;
            vkUpdateDescriptorSets(d.dev,1,&w,0,nullptr);
        }
        record();
    }
    void append(VkCommandBuffer cmd) {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,d.layout,0,1,&set,0,nullptr);
        if(!constants.empty())
            vkCmdPushConstants(cmd,d.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,u32(constants.size()*4),constants.data());
        vkCmdDispatch(cmd,gx,gy,1);
    }
    void record() {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType=VK_QUERY_TYPE_TIMESTAMP; qi.queryCount=2;
        VK(vkCreateQueryPool(d.dev,&qi,nullptr,&queries));
        for(int timed=0;timed<2;timed++) {
            auto cmd=cmds[timed]=d.begin();
            d.barrier(cmd);
            if(timed) vkCmdResetQueryPool(cmd,queries,0,2);
            if(timed) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);
            if(parts.empty()) append(cmd);
            for(size_t i=0;i<parts.size();i++) {
                if(i) d.computeBarrier(cmd);
                static_cast<VkDispatch&>(*parts[i]).append(cmd);
            }
            if(timed) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,1);
            VK(vkEndCommandBuffer(cmd));
        }
    }
    double launch(bool timed) override {
        d.submit(cmds[timed]);
        if(!timed) return 0;
        uint64_t ts[2]{};
        VK(vkGetQueryPoolResults(d.dev,queries,0,2,sizeof(ts),ts,8,VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT));
        auto ticks=(ts[1]-ts[0])&d.mask;
        require(ticks>0,"Invalid Vulkan timestamps");
        return double(ticks)*d.props.limits.timestampPeriod*1.e-6;
    }
    Stats inspect() override {
        Stats s;
        if(!d.shaderInfo || !pipe) return s;
        auto get=[&](VkShaderInfoTypeAMD type,size_t& bytes,void* dest) {
            return d.shaderInfo(d.dev,pipe,VK_SHADER_STAGE_COMPUTE_BIT,type,&bytes,dest)==VK_SUCCESS;
        };
        VkShaderStatisticsInfoAMD info{};
        size_t n=sizeof(info);
        if(get(VK_SHADER_INFO_TYPE_STATISTICS_AMD,n,&info)) {
            s.vgpr=info.resourceUsage.numUsedVgprs;
            s.sgpr=info.resourceUsage.numUsedSgprs;
            s.lds=u32(info.resourceUsage.ldsUsageSizeInBytes);
        }
        n=0;
        if(get(VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,n,nullptr) && n) {
            s.assembly.resize(n);
            if(!get(VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD,n,s.assembly.data())) s.assembly.clear();
            while(!s.assembly.empty() && !s.assembly.back()) s.assembly.pop_back();
        }
        return s;
    }
};
std::shared_ptr<Dispatch> Vulkan::sequence(Steps steps) {
    auto out=std::make_shared<VkDispatch>(*this);
    out->args=steps.front()->args;
    out->parts=std::move(steps);
    out->record();
    return out;
}
std::shared_ptr<Memory> Vulkan::allocate(u32 n) { return std::make_shared<VkMemory>(*this,n); }
std::shared_ptr<Dispatch> Vulkan::prepare(const Kernel& v,Args args,u32 x,u32 y,std::span<const u32> pc) {
    auto out=std::make_shared<VkDispatch>(*this);
    out->args=std::move(args);
    out->init(v,x,y,pc);
    return out;
}
}
std::shared_ptr<Engine> vulkan(u32 index) {
    auto engine=std::make_shared<Vulkan>();
    engine->init(index);
    return engine;
}
}
