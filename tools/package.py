"""Package and smoke-test a Windows build in a clean directory."""
from pathlib import Path
import csv, hashlib, os, subprocess, tempfile, zipfile

root = Path(__file__).resolve().parents[1]
os.chdir(root)
archive = Path("out/Duna-0.2-Aria-win64.zip")
files = [Path(n) for n in ("README.md","RESULTADOS.md","AGENTS.md","build.py","benchmark.py",
                         "out/duna_torch.dll","out/duna.exe","out/duna.lib","out/duna.hpp","reports/full.csv",
                         "reports/full.profile","reports/transfer.csv","reports/sequence.csv",".gitignore")]
files.extend(Path("reports").glob("aria-*.csv"))
files.append(Path("reports/torch.csv"))
aria = root.parent / "aria"
aria_files = [p for pattern in ("*.py","*.txt","README.md","engine/**/*.cpp","engine/**/*.hpp",
    "models_spec/**/*.py","models_spec/**/*.hpp","models_spec/**/*.glsl","shaders/**/*.glsl","tools/*.py","tests/*.py",
    "bin/aria.exe","bin/**/*.spv") for p in aria.glob(pattern)]
if not (aria/"bin/aria.exe").exists():
    raise SystemExit("Build the neighboring Aria checkout before packaging.")
for folder in ("bindings","reports/v02","src","include","tests","kernels","examples","tools","reports/reference","reports/history","reports/isa"):
    files.extend(f for f in Path(folder).iterdir() if f.is_file())
with open("reports/v02/full.csv",newline="") as f:
    rows = list(csv.DictReader(f))
    assert rows and all(r["check"]=="PASS" and float(r["p10_ms"])<=float(r["median_ms"])<=float(r["p90_ms"]) for r in rows)
    print(len(rows),"validated benchmark records")
assert Path("out/duna.hpp").read_bytes()==Path("include/duna.hpp").read_bytes()
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for f in sorted(files):
        z.write(f,"duna/"+f.as_posix())
    for f in sorted(aria_files):
        z.write(f,"aria/"+f.relative_to(aria).as_posix())
with tempfile.TemporaryDirectory(dir="build") as tmp:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    check=Path(tmp).resolve()/"duna"
    for f in files:
        assert (check/f).read_bytes()==f.read_bytes(),f
    assert not any(p.suffix in (".safetensors",".aria") for p in files)
    exe=check/"out/duna.exe"
    for args in (["test"],["bench","--quick"]):
        subprocess.run([exe,*args],check=True,cwd=check)
    models=list((aria/"cache").glob("*r-mixed.aria"))
    if models:
        run=subprocess.run([check.parent/"aria/bin/aria.exe",models[0].resolve(),"32","64","32","64","16","8","8","1","32768"],
            cwd=check.parent/"aria",input="17 0 - 2 818 5279 529 7001 563\nEXIT\n",capture_output=True,text=True,check=True)
        assert "TOK 9079" in run.stdout and "DONE 6 17" in run.stdout
        print("PASS standalone Aria",run.stdout.splitlines()[-1])
print(archive,archive.stat().st_size,"bytes",hashlib.sha256(archive.read_bytes()).hexdigest())
