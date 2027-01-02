from pathlib import Path
import subprocess as sp
import hashlib, os, re, shutil, sys, urllib.request, zipfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
build = Path("build")
build.mkdir(exist_ok=True)
out = Path("out")
out.mkdir(exist_ok=True)

def fetch(name,folder,url,digest):
    path = build / folder
    archive = build / (name + ".zip")
    if not archive.exists():
        print("Downloading",name,flush=True)
        urllib.request.urlretrieve(url, archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest.lower():
        raise RuntimeError("Invalid SHA-256: "+str(archive))
    if not path.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(build)
    return path.resolve()

windows = os.name == "nt"
vk = fetch("vk","Vulkan-Headers-1.3.290",
    "https://codeload.github.com/KhronosGroup/Vulkan-Headers/zip/refs/tags/v1.3.290",
    "918A8BB31B8312FD649FD1D1826443DA870F33F3187C16C4528AA94927409BAB") / "include"
cl = fetch("cl","OpenCL-Headers-2024.10.24",
    "https://codeload.github.com/KhronosGroup/OpenCL-Headers/zip/refs/tags/v2024.10.24",
    "D6A6462588B913CBCD91E4DDC5CD85C53DCF59099E9A2962624FCF345896EA9B")
clrx = fetch("clrx","CLRadeonExtender-0.1.9-Windows-x64",
    "https://github.com/CLRX/CLRX-mirror/releases/download/0.1.9/CLRadeonExtender-0.1.9-Windows-x64.zip",
    "781E294959561C1BC60407E7918D62FC91FB543E3743E9FF3FC367087051C965") / "bin" if windows else None
glsl = shutil.which("glslangValidator") or next((p.resolve() for p in [
    build/"glslangValidator.exe", Path(os.getenv("VULKAN_SDK","."))/"Bin"/"glslangValidator.exe"
] if windows and p.is_file()),None)
if not glsl:
    sys.exit("Install glslangValidator and add it to PATH.")
def run(*args,**kw):
    sp.run(args,check=True,**kw)

data, rows = [], []
def embed(name,target,op,x,y,k,path,asm="",group=0):
    label = "blob"+str(len(rows))
    blob = path.read_bytes()
    data.append(f'alignas(4) static const unsigned char {label}[]={{'+",".join(map(str,blob))+"};")
    src = '\n'.join('R"ISA('+asm[i:i+12000]+')ISA"' for i in range(0,len(asm),12000)) if asm else "nullptr"
    rows.append(f'{{"{name}","{target}",Op::{op},{x},{y},{k},{group},{label},sizeof({label}),{src}}},')

def spirv(name,shader,op,x,y,k,**defines):
    path=build/(name+".spv")
    src=Path("kernels")/(shader+".comp")
    options=[f"-D{key}={v}" for key,v in defines.items()]
    key=hashlib.sha256(src.read_bytes()+str(options).encode()).hexdigest()
    stamp=path.with_suffix(".key")
    if not path.exists() or not stamp.exists() or stamp.read_text()!=key:
        run(glsl,"-V","--target-env","vulkan1.1","--quiet",*options,src,"-o",path)
        stamp.write_text(key)
    embed(name,"spirv",op,x,y,k,path)

for lanes in (1,4):
    for wg in (256,128,64):
        spirv(f"vk_axpy_x{lanes}_{wg}","axpy","axpy",wg*lanes,1,0,WG=wg,LANES=lanes)
for wx,wy,rm,rn,bk,pad in [
    (16,16,4,4,16,4),(16,16,4,8,16,4),(16,16,8,8,16,4)]:
    assert (wy*rm*bk)%(4*wx*wy)==0 and (wx*rn*bk)%(4*wx*wy)==0
    spirv(f"vk_pipe_{wx}x{wy}_{rm}x{rn}_k{bk}_p{pad}","tile","gemm",wx*rn,wy*rm,bk,
          WX=wx,WY=wy,RM=rm,RN=rn,BK=bk,PAD=pad,PIPE=1)
for wx,wy,rm,rn,bk,pad in [
    (16,16,4,4,16,0),(16,16,4,4,32,0),(16,16,8,8,8,0),(16,16,8,8,16,0),
    (16,16,8,4,16,0),(16,16,4,8,16,0),(16,16,4,4,16,4),(16,16,8,8,16,4),
    (8,16,8,4,16,0),(8,8,8,8,8,0),(16,8,8,4,16,0),(16,8,8,8,8,0)]:
    assert (wy*rm*bk)%(4*wx*wy)==0 and (wx*rn*bk)%(4*wx*wy)==0
    spirv(f"vk_load_{wx}x{wy}_{rm}x{rn}_k{bk}_p{pad}","tile","gemm",wx*rn,wy*rm,bk,
          WX=wx,WY=wy,RM=rm,RN=rn,BK=bk,PAD=pad,STATIC_LOAD=1)
for wx,wy,rm,rn,bk,pad in [
    (16,16,8,8,8,0),(16,16,4,4,16,0),(16,16,8,4,16,0),(16,16,4,8,16,0),
    (16,16,8,8,16,0),(16,16,8,8,8,4),(16,8,8,8,8,0),(8,8,8,8,8,0),
    (16,8,8,4,8,0),(8,8,4,4,8,0),(16,16,4,4,8,0),(8,16,8,8,8,0)]:
    spirv(f"vk_tile_{wx}x{wy}_{rm}x{rn}_k{bk}_p{pad}","tile","gemm",wx*rn,wy*rm,bk,
          WX=wx,WY=wy,RM=rm,RN=rn,BK=bk,PAD=pad)
spirv("vk_edge64","edge","gemm",64,64,0)
spirv("vk_safe16","gemm","gemm",16,16,0)
spirv("vk_scalar","gemm","gemm",16,16,0,SIMPLE=1)

def native(name,target,op,x,y,k,source,options=(),group=256):
    base=build/(target+"_"+name)
    path=base.with_suffix(".bin")
    src=base.with_suffix(".s")
    src.write_text(source.replace(".gpu Ellesmere",".gpu "+target).replace("203603","258000" if target=="gfx804" else "203603"))
    run(clrx/"clrxasm.exe" if windows else "clrxasm",*options,src,"-o",path)
    isa=sp.check_output([clrx/"clrxdisasm.exe" if windows else "clrxdisasm","--config",path],text=True)
    isa=re.sub(r'/\*.*?\*/ *','',isa)
    isa=re.sub(r' +',' ',isa)
    embed(name,target,op,x,y,k,path,isa,group)
native_enabled = windows or (shutil.which("clrxasm") and shutil.which("clrxdisasm"))
if not native_enabled:
    print("CLRX tools not found. Building Vulkan kernels only.")
for target in (("Ellesmere","Baffin","gfx804") if native_enabled else ()):
    for bk,db in [(16,0),(16,1),(8,1),(8,0)]:
        native("gcn_tile_128"+("_k16" if bk==16 else "")+("_db" if db else ""),target,"gemm",128,128,bk,
               Path("kernels/gemm.s").read_text(),["-D",f"DB={db}","-D",f"BK={bk}"])
    native("gcn_tile_64_k16",target,"gemm",64,64,16,
           Path("kernels/gemm64_4w.s").read_text(),["-D","DB=0"],256)
    native("gcn_tile_64x128_k16",target,"gemm",128,64,16,
           Path("kernels/gemm64x128.s").read_text(),["-D","DB=0"],256)
    for lanes in (1,4):
        for log in (8,7,6):
            native(f"gcn_axpy_x{lanes}_{1<<log}",target,"axpy",lanes<<log,1,0,
                   Path("kernels/axpy.s").read_text(),["-D",f"WG_LOG={log}","-D",f"LANES={lanes}"],1<<log)

generated = ['#include "internal.hpp"','namespace duna::detail {',*data,
             'static const Kernel kernels[] = {',*rows,'};',
             'std::span<const Kernel> registry(){return kernels;}','}']
(build/"registry.cpp").write_text("\n".join(generated))
units=["src/duna.cpp","src/vulkan.cpp","src/gcn.cpp","build/registry.cpp"]
if windows:
    imports=sorted(set(re.findall(r'\b(vk[A-Z]\w+)\(',Path("src/vulkan.cpp").read_text())))
    (build/"vulkan.def").write_text("LIBRARY vulkan-1.dll\nEXPORTS\n"+"\n".join(imports)+"\n")
    run("lib","/nologo","/machine:x64","/def:build/vulkan.def","/out:build/vulkan.lib")
    flags=["/nologo","/std:c++20","/EHsc","/O2","/MD","/W4","/utf-8","/Iinclude","/Isrc","/I"+str(vk),"/I"+str(cl)]
    run("cl",*flags,"/MP","/c","/Fobuild/",*units)
    run("lib","/nologo","/out:out/duna.lib",*["build/"+Path(f).stem+".obj" for f in units],"build/vulkan.lib")
    run("cl",*flags,"/Fobuild/cli.obj","src/cli.cpp","out/duna.lib","/Feout/duna.exe")
    run("cl",*flags,"/LD","/Fobuild/bridge.obj","src/bridge.cpp","out/duna.lib","/Feout/duna_torch.dll","/link","/IMPLIB:build/bridge.lib")
else:
    cxx = os.getenv("CXX", "c++")
    flags = ["-std=c++20", "-O3", "-fPIC", "-Iinclude", "-Isrc", "-I"+str(vk), "-I"+str(cl)]
    libs = ["out/libduna.a", "-lvulkan", "-ldl", "-pthread"]
    objects = []
    for unit in units:
        obj = build / (Path(unit).stem + ".o")
        run(cxx, *flags, "-c", unit, "-o", obj)
        objects.append(obj)
    run(os.getenv("AR", "ar"), "rcs", "out/libduna.a", *objects)
    run(cxx, *flags, "src/cli.cpp", *libs, "-o", "out/duna")
    run(cxx, *flags, "-shared", "src/bridge.cpp", *libs, "-o", "out/libduna_torch.so")
shutil.copyfile("include/duna.hpp","out/duna.hpp")
# Linked builds can run on CI hosts that have no Vulkan device.
if sys.argv[1:] == ["--compile-only"]:
    sys.exit(0)
cli = out / ("duna.exe" if windows else "duna")
run(cli, "test")
run(cli, "bench", *sys.argv[1:])

def test(name, source, *args):
    exe = build / (name + (".exe" if windows else ""))
    if windows:
        run("cl", *flags, f"/Fobuild/{name}.obj", source, "out/duna.lib", "/Fe"+str(exe))
    else:
        run(cxx, *flags, source, *libs, "-o", exe)
    run(exe, *args)

test("api","tests/api.cpp","reports/full.profile" if "--full" in sys.argv else "reports/quick.profile")
test("transfer","tests/transfer.cpp")
test("example","examples/gemm.cpp")
venv = Path(".venv/Scripts/python.exe" if windows else ".venv/bin/python")
if venv.exists() and sp.call([venv, "-c", "import importlib.util,sys;sys.exit(importlib.util.find_spec('torch') is None)"]) == 0:
    run(venv, "tests/torch_ops.py")
