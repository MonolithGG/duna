#include "internal.hpp"
#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>

namespace duna::detail {
namespace {
void check(VkResult v,const char* where) {
    if(v!=VK_SUCCESS) throw std::runtime_error(std::string(where)+" (Vulkan "+std::to_string(v)+")");
}
#define VK(call) check((call),#call)
struct Storage;
struct TripleKey {
    VkBuffer a,b,c;
    bool operator==(const TripleKey& o) const { return a==o.a && b==o.b && c==o.c; }
};
struct TripleHash {
    size_t operator()(const TripleKey& k) const noexcept {
        auto h1=std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.a));
        auto h2=std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.b));
        auto h3=std::hash<uint64_t>{}(reinterpret_cast<uint64_t>(k.c));
        return h1^(h2*0x9e3779b97f4a7c15ull)^(h3*0xbf58476d1ce4e5b9ull);
    }
};
struct Vulkan final : Engine {
    std::shared_ptr<Storage> staging[2];
    size_t capacity[2]{0,0};
    VkInstance instance{};
    VkPhysicalDevice gpu{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkDevice dev{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer transferCmd[2]{};
    VkFence fence{};
    VkFence transferFence[2]{};
    bool transferPending[2]{false,false};
    VkDescriptorSetLayout bindings{};
    VkPipelineLayout layout{};
    VkPipelineCache cache{};
    std::unordered_map<std::string,VkPipeline> pipelines;
    std::vector<VkDescriptorPool> descPools;
    u32 descRemaining=0;
    std::unordered_map<TripleKey,VkDescriptorSet,TripleHash> descSets;
    PFN_vkGetShaderInfoAMD shaderInfo{};
    uint64_t mask{};
    ~Vulkan() override {
        if(dev) {
            vkDeviceWaitIdle(dev);
            for(int i=0;i<2;i++) staging[i].reset();
            for(auto& [k,p]:pipelines) vkDestroyPipeline(dev,p,nullptr);
            for(auto dp:descPools) vkDestroyDescriptorPool(dev,dp,nullptr);
            vkDestroyPipelineCache(dev,cache,nullptr);
            vkDestroyPipelineLayout(dev,layout,nullptr);
            vkDestroyDescriptorSetLayout(dev,bindings,nullptr);
            vkDestroyFence(dev,fence,nullptr);
            for(int i=0;i<2;i++) if(transferFence[i]) vkDestroyFence(dev,transferFence[i],nullptr);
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
        poolInfo.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VK(vkCreateCommandPool(dev,&poolInfo,nullptr,&pool));
        VkCommandBufferAllocateInfo tai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        tai.commandPool=pool; tai.commandBufferCount=2; tai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VK(vkAllocateCommandBuffers(dev,&tai,transferCmd));
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        VK(vkCreateFence(dev,&fi,nullptr,&fence));
        for(int i=0;i<2;i++) VK(vkCreateFence(dev,&fi,nullptr,&transferFence[i]));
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
    VkPipeline getPipeline(const Kernel& v) {
        std::string key(reinterpret_cast<const char*>(v.binary),v.bytes);
        auto it=pipelines.find(key);
        if(it!=pipelines.end()) return it->second;
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize=v.bytes; sm.pCode=reinterpret_cast<const u32*>(v.binary);
        VkShaderModule shader{};
        VK(vkCreateShaderModule(dev,&sm,nullptr,&shader));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module=shader;
        ci.stage.pName="main"; ci.layout=layout;
        VkPipeline pipe{};
        auto result=vkCreateComputePipelines(dev,cache,1,&ci,nullptr,&pipe);
        vkDestroyShaderModule(dev,shader,nullptr);
        check(result,"Compute pipeline");
        pipelines.emplace(std::move(key),pipe);
        return pipe;
    }
    VkDescriptorSet getDescriptorSet(VkBuffer a,size_t ab,VkBuffer b,size_t bb,VkBuffer c,size_t cb) {
        TripleKey key{a,b,c};
        auto it=descSets.find(key);
        if(it!=descSets.end()) return it->second;
        if(descRemaining==0) {
            constexpr u32 chunk=256;
            VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,chunk*3};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            pi.maxSets=chunk; pi.poolSizeCount=1; pi.pPoolSizes=&size;
            VkDescriptorPool dp{};
            VK(vkCreateDescriptorPool(dev,&pi,nullptr,&dp));
            descPools.push_back(dp);
            descRemaining=chunk;
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool=descPools.back(); ai.descriptorSetCount=1; ai.pSetLayouts=&bindings;
        VkDescriptorSet set{};
        VK(vkAllocateDescriptorSets(dev,&ai,&set));
        --descRemaining;
        VkDescriptorBufferInfo infos[3]={{a,0,ab},{b,0,bb},{c,0,cb}};
        VkWriteDescriptorSet writes[3]{};
        for(u32 i=0;i<3;i++) {
            writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet=set; writes[i].dstBinding=i; writes[i].descriptorCount=1;
            writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo=&infos[i];
        }
        vkUpdateDescriptorSets(dev,3,writes,0,nullptr);
        descSets.emplace(key,set);
        return set;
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
        else if(buffer) std::erase_if(d.descSets,[&](const auto& kv){
            return kv.first.a==buffer || kv.first.b==buffer || kv.first.c==buffer;
        });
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
        // Stream large transfers in 64 MiB chunks through two reusable staging buffers.
        // Uploads overlap the next host copy with the previous device copy.
        constexpr size_t chunkBudget=64ull<<20;
        size_t validBytes=size_t(count)*4ull;
        char* hostPtr=reinterpret_cast<char*>(host);
        auto waitSlot=[&](int s) {
            if(d.transferPending[s]) {
                VK(vkWaitForFences(d.dev,1,&d.transferFence[s],VK_TRUE,UINT64_MAX));
                d.transferPending[s]=false;
            }
        };
        auto ensureSlot=[&](int s,size_t len) {
            if(len>d.capacity[s]) {
                auto next=std::make_shared<Storage>(d);
                next->init(len,true);
                d.staging[s]=std::move(next);
                d.capacity[s]=len;
            }
        };
        size_t slotIndex=0;
        for(size_t off=0;off<bytes;off+=chunkBudget,slotIndex++) {
            size_t len=std::min(chunkBudget,bytes-off);
            int s=int(slotIndex&1);
            waitSlot(s);
            ensureSlot(s,len);
            auto& temp=*d.staging[s];
            if(write) {
                size_t copyLen=(off<validBytes)?std::min(len,validBytes-off):0;
                if(copyLen) std::memcpy(temp.mapped,hostPtr+off,copyLen);
                if(copyLen<len) std::memset(static_cast<char*>(temp.mapped)+copyLen,0,len-copyLen);
            }
            auto cmd=d.transferCmd[s];
            VK(vkResetCommandBuffer(cmd,0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK(vkBeginCommandBuffer(cmd,&bi));
            if(off==0) d.barrier(cmd);
            VkBufferCopy copy{write?0:off,write?off:0,len};
            vkCmdCopyBuffer(cmd,write?temp.buffer:data.buffer,write?data.buffer:temp.buffer,1,&copy);
            if(!write) {
                VkMemoryBarrier b{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
            }
            VK(vkEndCommandBuffer(cmd));
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount=1; si.pCommandBuffers=&cmd;
            VK(vkResetFences(d.dev,1,&d.transferFence[s]));
            VK(vkQueueSubmit(d.queue,1,&si,d.transferFence[s]));
            d.transferPending[s]=true;
            if(!write) {
                waitSlot(s);
                size_t copyLen=(off<validBytes)?std::min(len,validBytes-off):0;
                if(copyLen) std::memcpy(hostPtr+off,temp.mapped,copyLen);
            }
        }
        waitSlot(0); waitSlot(1);
    }
};
struct VkDispatch final : Dispatch {
    Vulkan& d;
    VkPipeline pipe{};
    VkDescriptorSet set{};
    std::vector<u32> constants;
    u32 gx{},gy{};
    VkQueryPool queries{};
    VkCommandBuffer cmds[2]{};
    explicit VkDispatch(Vulkan& owner):d(owner){}
    ~VkDispatch() override {
        for(auto cmd:cmds) if(cmd) vkFreeCommandBuffers(d.dev,d.pool,1,&cmd);
        if(queries) vkDestroyQueryPool(d.dev,queries,nullptr);
    }
    void init(const Kernel& v,u32 x,u32 y,std::span<const u32> pc) {
        require(x<=d.props.limits.maxComputeWorkGroupCount[0] && y<=d.props.limits.maxComputeWorkGroupCount[1],
                "Dispatch exceeds device limits");
        pipe=d.getPipeline(v);
        auto& ba=static_cast<VkMemory&>(*args[0]);
        auto& bb=static_cast<VkMemory&>(*args[1]);
        auto& bc=static_cast<VkMemory&>(*args[2]);
        set=d.getDescriptorSet(ba.data.buffer,ba.bytes,bb.data.buffer,bb.bytes,bc.data.buffer,bc.bytes);
        gx=x; gy=y; constants.assign(pc.begin(),pc.end());
    }
    void append(VkCommandBuffer cmd,VkPipeline& lastPipe,VkDescriptorSet& lastSet,std::vector<u32>& lastConst) const {
        if(pipe!=lastPipe) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe);
            lastPipe=pipe;
        }
        if(set!=lastSet) {
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,d.layout,0,1,&set,0,nullptr);
            lastSet=set;
        }
        if(!constants.empty() && constants!=lastConst) {
            vkCmdPushConstants(cmd,d.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,u32(constants.size()*4),constants.data());
            lastConst=constants;
        }
        vkCmdDispatch(cmd,gx,gy,1);
    }
    void ensureRecorded(bool timed) {
        int idx=timed?1:0;
        if(cmds[idx]) return;
        if(timed && !queries) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType=VK_QUERY_TYPE_TIMESTAMP; qi.queryCount=2;
            VK(vkCreateQueryPool(d.dev,&qi,nullptr,&queries));
        }
        auto cmd=cmds[idx]=d.begin();
        d.barrier(cmd);
        if(timed) {
            vkCmdResetQueryPool(cmd,queries,0,2);
            vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,queries,0);
        }
        VkPipeline lastPipe=VK_NULL_HANDLE;
        VkDescriptorSet lastSet=VK_NULL_HANDLE;
        std::vector<u32> lastConst;
        if(parts.empty()) append(cmd,lastPipe,lastSet,lastConst);
        for(size_t i=0;i<parts.size();i++) {
            if(i) d.computeBarrier(cmd);
            static_cast<VkDispatch&>(*parts[i]).append(cmd,lastPipe,lastSet,lastConst);
        }
        if(timed) vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,queries,1);
        VK(vkEndCommandBuffer(cmd));
    }
    double launch(bool timed) override {
        ensureRecorded(timed);
        d.submit(cmds[timed?1:0]);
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
