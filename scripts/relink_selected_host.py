#!/usr/bin/env python3
"""Optional CPU host rebuild of the supplied selected embedded GPU code objects.

Writes only to a new output directory. Requires the matching platform DTK headers
and g++; does not rebuild Core/LM, generate new GPU code or replace the run assets.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dtk-root',type=Path,default=Path('/opt/dtk'))
    args=parser.parse_args();root=Path(__file__).resolve().parents[1]
    compiler=shutil.which('g++')
    if not compiler:raise RuntimeError('g++ is required for host rebuilding')
    dtk=args.dtk_root.resolve(strict=True)
    if not (dtk/'include/hip/hip_runtime.h').is_file():raise RuntimeError('DTK HIP headers unavailable')
    args.output=args.output.resolve();args.output.mkdir(parents=True,exist_ok=False)
    for dim,name in ((128,'h3_nt_mha_bf16_d128_bm128_bn16_round8'),(64,'h3_nt_mha_bf16_d64_bm128_round1')):
        source=root/f'runtime/build/aot/attention{dim}'
        dest=args.output/f'attention{dim}';dest.mkdir()
        for filename in (name+'.cpp',name+'.generic_i64.cpp',name+'.h','ninetoothed.h'):
            shutil.copy2(source/filename,dest/filename)
        command=[compiler,'-std=c++17','-O2','-shared','-fPIC','-pthread','-D__HIP_PLATFORM_AMD__',
            f'-I{dtk/"include"}',f'-I{dest}',str(dest/(name+'.cpp')),str(dest/(name+'.generic_i64.cpp')),
            f'-L{dtk/"lib"}','-Wl,-rpath,$ORIGIN','-lamdhip64','-o',str(dest/(name+'.so'))]
        print('HOST_REBUILD',json.dumps(command),flush=True);subprocess.run(command,check=True)
    print('HOST_WRAPPER_REBUILD_COMPLETE; delivered runtime unchanged',flush=True)


if __name__=='__main__':main()
