"""Recompute local analyses and regenerate figures from supplied outputs; no training."""
from pathlib import Path
import os, shutil, time, json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"output/reproduction"
OUT.mkdir(parents=True,exist_ok=True)
for folder in ["stage","analysis","analysis2","remote_outputs"]:
    shutil.copytree(ROOT/folder,OUT/folder,dirs_exist_ok=True)
shutil.copy2(ROOT/"rev_load.py",OUT/"rev_load.py")
os.environ.setdefault("MPLBACKEND","Agg")
os.chdir(OUT)
scope={"__name__":"__main__"}
timings={}
for name in ["rev_load.py","rev_local.py","rev_res2.py","make_figs2.py"]:
    print("Running",name,flush=True)
    start=time.monotonic()
    exec(compile((ROOT/name).read_text(encoding="utf-8"),str(ROOT/name),"exec"),scope)
    timings[name]=time.monotonic()-start
    print("Completed",name,round(timings[name],2),"seconds",flush=True)
(OUT/"run_timings.json").write_text(json.dumps(timings,indent=2),encoding="utf-8")
print("Figures:",OUT/"figs2",flush=True)
