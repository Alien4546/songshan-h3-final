#!/usr/bin/env python3
"""Independent NineToothed BM128/N16 experiment against the validated BM128.

Keep h3_finals_d128_bm64_v1.py beside this entry. Uses its reviewed compiler
adaptations and test harness, specializing the query/key tile settings and test labels.
No official script, installed library, model precision or generation work changes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Barrier
import traceback
import uuid

SUPPORT="h3_finals_d128_bm64_v1.py"
REFERENCE_RUN="d128-bm128-20261128_081308-f956e6d5"
CHILD_WORK="_H3_BM128_BN16_EXPERIMENT_WORK"
KERNEL="h3_nt_mha_bf16_d128_bm128_bn16_round8"


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def reference_library(root,support,before):
    directory=root.parent/"experiments"/REFERENCE_RUN
    report=json.loads((directory/"bm128_report.json").read_text(encoding="utf-8"))
    if not report.get("all_operator_checks_passed") or report.get("runtime_fingerprints_after")!=before:
        raise RuntimeError("Validated BM128 reference or installed runtime changed.")
    library=Path(report["candidate_library"]).resolve(strict=True)
    if not library.is_relative_to(directory.resolve()) or support.digest(library)!=report["candidate_sha256"]:
        raise RuntimeError("BM128 reference checksum/path mismatch.")
    manifest=json.loads((library.parent/"manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("head_dim"),manifest.get("block_size_m"),manifest.get("block_size_n"))!=(128,128,32):
        raise RuntimeError("Expected the validated BM128/N32 D128 reference.")
    return library


def specialize_sources(builder,checker):
    replacements=[("block_size_m=64, block_size_n=32","block_size_m=128, block_size_n=16"),
                  ('"block_size_m": 64, "block_size_n": 32','"block_size_m": 128, "block_size_n": 16')]
    for old,new in replacements:
        if builder.count(old)!=1:
            raise RuntimeError("Reviewed builder no longer has the expected single tile setting.")
        builder=builder.replace(old,new,1)
    builder=builder.replace("bm64","bm128_bn16").replace("BM64","BM128_BN16")
    if '"bm32"' not in checker or '"bm64"' not in checker:
        raise RuntimeError("Reviewed benchmark labels changed.")
    checker=checker.replace('"bm32"','"bm128_reference"').replace('"bm64"','"bm128_bn16_candidate"')
    return builder,checker


def assess(report,n):
    rows=report["latency_rows"]+report["concurrent_rows"]
    real=[row for row in report["latency_rows"] if row["tokens"]==n]
    passed=len(report["latency_rows"])==8 and len(real)==2 and len(report["concurrent_rows"])==32 and all(row["checks_passed"] for row in rows)
    eligible=passed and all(row["speedup"]>1.03 for row in real)
    return passed,eligible,real


def child_main(work):
    support=load_module(work/"experiment_support.py","bm128_bn16_support")
    root,handoff,sources,libraries,before,evidence,n,heads=support.runtime()
    baseline=reference_library(root,support,before)
    prepared=json.loads((work/"experiment.json").read_text(encoding="utf-8"))
    if support.digest(work/"experiment_support.py")!=prepared["support_sha256"] or support.digest(baseline)!=prepared["reference_sha256"]:
        raise RuntimeError("Prepared experiment sources/reference changed.")
    import torch
    count=torch.cuda.device_count()
    arch=[torch.cuda.get_device_properties(rank).gcnArchName.split(":",1)[0] for rank in range(min(count,8))]
    if arch!=["gfx936"]*8:
        raise RuntimeError(f"Eight gfx936 DCUs required: {arch}")
    builder,checker=specialize_sources(inspect.getsource(support._build_candidate),inspect.getsource(support.check_case))
    (work/"specialized_builder.py").write_text(builder,encoding="utf-8")
    (work/"specialized_benchmark.py").write_text(checker,encoding="utf-8")
    support.KERNEL=KERNEL
    exec(compile(builder,"<bm128_bn16_builder>","exec"),vars(support))
    exec(compile(checker,"<bm128_bn16_benchmark>","exec"),vars(support))
    report={"status":"building","reference_kind":"validated team BM128 AOT; not the original BM32 or official Baseline",
            "scope":"synthetic-input D128 operator comparison; model/video performance and quality not yet tested",
            "real_sequence_length":n,"heads_per_rank":heads,"reference_library":str(baseline),
            "reference_config":{"block_m":128,"block_n":32,"warps":4,"stages":1},
            "candidate_config":{"block_m":128,"block_n":16,"warps":4,"stages":1},
            "reference_sha256":support.digest(baseline),"runtime_fingerprints_before":before,
            "torch_version":torch.__version__,"hip_version":torch.version.hip,
            "started_at_utc":datetime.now(timezone.utc).isoformat(),"latency_rows":[],"concurrent_rows":[],
            "installed_libraries_replaced":False,"production_promotion":False}
    support.write_json(work/"bm128_bn16_report.json",report)
    candidate=support.build_candidate(work,sources["dtk_root"])
    holders=[support.load_launch(path) for path in (baseline,candidate)]
    functions={name:value[1] for name,value in zip(("bm128_reference","bm128_bn16_candidate"),holders)}
    report.update(status="benchmarking",candidate_library=str(candidate),candidate_sha256=support.digest(candidate))
    for tokens in sorted(set((2048,8208,n,n+1))):
        for layout in ("BHSD_contiguous","BSHD_storage"):
            row=support.check_case(torch,functions,0,tokens,heads,layout,True)
            report["latency_rows"].append(row)
            support.write_json(work/"bm128_bn16_report.json",report)
            print("H3_D128_BM128_BN16_AB",json.dumps(row),flush=True)
    if all(row["checks_passed"] for row in report["latency_rows"]):
        barrier=Barrier(8)
        def worker(rank):
            try:
                return [support.check_case(torch,functions,rank,tokens,heads,layout,False,barrier)
                        for tokens in (n,n+1) for layout in ("BHSD_contiguous","BSHD_storage")]
            except BaseException:
                barrier.abort()
                raise
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures=[pool.submit(worker,rank) for rank in range(8)]
            for future in futures:
                for row in future.result():
                    report["concurrent_rows"].append(row)
                    support.write_json(work/"bm128_bn16_report.json",report)
                    print("H3_D128_BM128_BN16_CONCURRENT",json.dumps(row),flush=True)
    _,_,_,_,after,_,_,_=support.runtime()
    if before!=after or support.digest(baseline)!=prepared["reference_sha256"]:
        raise RuntimeError("Working runtime or BM128 reference changed.")
    passed,eligible,real=assess(report,n)
    report.update(status="experiment_completed",all_operator_checks_passed=passed,
                  eligible_for_model_replay=eligible,runtime_fingerprints_after=after,
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    support.write_json(work/"bm128_bn16_report.json",report)
    print("H3_D128_BM128_BN16_EXPERIMENT_DONE",json.dumps({
        "report":str(work/"bm128_bn16_report.json"),"checks_passed":passed,"eligible_for_model_replay":eligible,
        "speedups_vs_BM128_at_real_length":[row["speedup"] for row in real],"installed_libraries_replaced":False}),flush=True)


def main():
    os.umask(0o007)
    if os.environ.get(CHILD_WORK):
        work=Path(os.environ[CHILD_WORK]).resolve(strict=True)
        try:
            child_main(work)
        except BaseException as error:
            (work/"failure.json").write_text(json.dumps({"type":type(error).__name__,"message":str(error),
              "traceback":traceback.format_exc()},ensure_ascii=False,indent=2),encoding="utf-8")
            raise
        return 0
    if sys.argv[1:] or sys.platform!="linux":
        raise RuntimeError("Run without arguments on the Linux competition platform.")
    path=Path(__file__).with_name(SUPPORT)
    if not path.is_file():
        raise RuntimeError(f"Keep the previous BM64 script beside this entry: {path}")
    support=load_module(path,"bm128_bn16_parent_support")
    root,handoff,sources,libraries,before,evidence,n,heads=support.runtime()
    baseline=reference_library(root,support,before)
    work=root.parent/"experiments"/f"d128-bm128_bn16-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}"
    work.mkdir(mode=0o770)
    shutil.copyfile(path,work/"experiment_support.py")
    shutil.copyfile(Path(__file__),work/"experiment_entry.py")
    support.write_json(work/"experiment.json",{"reference":str(baseline),"reference_sha256":support.digest(baseline),
       "support_sha256":support.digest(work/"experiment_support.py"),"runtime_fingerprints":before})
    env=handoff.runtime_env(root)
    if os.environ.get("PYTHONPATH"):env["PYTHONPATH"]+=os.pathsep+os.environ["PYTHONPATH"]
    env["LD_LIBRARY_PATH"]=os.pathsep.join([str(root/"build/install/lib"),"/opt/dtk/lib","/opt/dtk/cuda/cuda/lib64",
        "/opt/dtk-26.04/dcc/gcvm/lib","/opt/dtk-26.04/hip/lib","/opt/dtk-26.04/dcc/lib","/opt/hyhal/lib",env.get("LD_LIBRARY_PATH","")])
    env.update({CHILD_WORK:str(work),"PYTHONUNBUFFERED":"1","PYTHONDONTWRITEBYTECODE":"1"})
    env.pop("H3_STAGE_TRACE_DIR",None)
    print("H3_D128_BM128_BN16_WORK",work,flush=True)
    with (work/"run.log").open("x",encoding="utf-8") as log:
        with subprocess.Popen([sys.executable,str(Path(__file__).resolve())],env=env,stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT,text=True,errors="replace",bufsize=1) as process:
            for line in process.stdout:
                print(line,end="",flush=True);log.write(line);log.flush()
            status=process.wait()
    if status:
        print("H3_D128_BM128_BN16_FAILED",status,work/"run.log",flush=True)
        return 1
    result=json.loads((work/"bm128_bn16_report.json").read_text(encoding="utf-8"))
    if result.get("status")!="experiment_completed":raise RuntimeError("Missing completed experiment record.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
