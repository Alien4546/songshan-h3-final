#!/usr/bin/env python3
"""Single entry for the selected eight-gfx936-DCU official FL2VA workload."""
from __future__ import annotations
import argparse
import ctypes as C
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parent
RUNTIME=ROOT/'runtime'
BUILD=RUNTIME/'build'
CONFIG=json.loads((ROOT/'runtime_config.json').read_text(encoding='utf-8'))
SPEC={'width':768,'height':928,'steps':50,'num_frames':124,'seed':42,'fps':24}
CHILD='_H3_FINAL_PUBLIC_CHILD'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def load_helper():
    path=RUNTIME/'InfiniLM-offline/examples/songshan_h3/run_fl2va.py'
    spec=importlib.util.spec_from_file_location('h3_final_official_wrapper',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def integrity(full=False):
    name='runtime_files.json' if full else 'integrity.json'
    records=json.loads((ROOT/name).read_text(encoding='utf-8'))['files']
    for relative,expected in records.items():
        path=(ROOT/relative).resolve(strict=True)
        if not path.is_relative_to(ROOT):raise RuntimeError(f'Integrity path escapes project: {relative}')
        if sha(path)!=expected:raise RuntimeError(f'File checksum mismatch: {relative}')
    if CONFIG['official_spec']!=SPEC:raise RuntimeError('Official generation configuration changed')
    entry=RUNTIME/'InfiniLM-offline/examples/minimax_h3.py'
    normalized=hashlib.sha256(entry.read_text(encoding='utf-8').encode()).hexdigest()
    if normalized!=CONFIG['official_entry_sha256']:raise RuntimeError('Official input script changed')
    if sha(RUNTIME/'Golde33443.jpg')!=CONFIG['first_frame_sha256']:raise RuntimeError('Official first frame changed')
    print('H3_PUBLIC_INTEGRITY_PASS',json.dumps({'files':len(records),'official_spec':SPEC}),flush=True)


def runtime_env():
    env=os.environ.copy()
    dependencies=[RUNTIME/relative for relative in CONFIG['dependency_directories']]
    for path in dependencies:
        if not path.is_dir():raise RuntimeError(f'Missing runtime dependency directory: {path}')
    python_dirs=[*dependencies,RUNTIME/'InfiniCore-omp/python',RUNTIME/'InfiniLM-offline/python']
    # Retain platform-owned Python bindings, never personal experiment paths.
    for value in [*sys.path,*env.get('PYTHONPATH','').split(os.pathsep)]:
        if value.startswith('/opt/') and value not in map(str,python_dirs):python_dirs.append(Path(value))
    dtk=Path(env.get('H3_DTK_ROOT','/opt/dtk')).resolve()
    library_dirs=[BUILD/'install/lib',BUILD/'aot/attention128',BUILD/'aot/attention64',
        BUILD/'aot/attention72',BUILD/'aot/cast',dtk/'lib',dtk/'hip/lib',dtk/'dcc/lib',
        dtk/'dcc/gcvm/lib',dtk/'cuda/cuda/lib64',Path('/opt/hyhal/lib')]
    torch_spec=importlib.util.find_spec('torch')
    if torch_spec and torch_spec.submodule_search_locations:
        library_dirs.extend(Path(p)/'lib' for p in torch_spec.submodule_search_locations)
    for value in env.get('LD_LIBRARY_PATH','').split(os.pathsep):
        if value.startswith(('/opt/','/usr/','/lib/')) and value not in map(str,library_dirs):library_dirs.append(Path(value))
    manifest=json.loads((BUILD/'manifest.json').read_text(encoding='utf-8'))
    env.update(PYTHONPATH=os.pathsep.join(map(str,python_dirs)),
        LD_LIBRARY_PATH=os.pathsep.join(map(str,library_dirs)),
        INFINI_ROOT=str(BUILD/'install'),PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        PYTHONUNBUFFERED='1',PYTHONFAULTHANDLER='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
        SONGSHAN_NT_CAST_LIBRARY=str(BUILD/manifest['libraries']['cast']['path']),
        SONGSHAN_NT_MHA_D72_LIBRARY=str(BUILD/manifest['libraries']['d72']['path']),
        SONGSHAN_NT_MHA_D128_LIBRARY=str(BUILD/manifest['libraries']['d128']['path']))
    env.pop('H3_STAGE_TRACE_DIR',None)
    return env


def probe(gpu=False):
    expected=CONFIG['system_runtime_required']
    if tuple(sys.version_info[:2])!=tuple(expected['python'][:2]):
        raise RuntimeError(f"Python{expected['python'][:2]} required, got{list(sys.version_info[:2])}")
    if sys.platform!='linux' or platform.machine()!=expected['machine']:
        raise RuntimeError('The prebuilt runtime requires Linux x86_64')
    import torch
    actual={'python':list(sys.version_info[:3]),'machine':platform.machine(),
        'torch':str(torch.__version__),'torch_distribution':importlib.metadata.version('torch'),
        'hip':torch.version.hip,'cxx11_abi':int(torch._C._GLIBCXX_USE_CXX11_ABI)}
    for key in ('torch','torch_distribution','hip','cxx11_abi'):
        if actual[key]!=expected[key]:raise RuntimeError(f'{key} mismatch: expected{expected[key]!r}, got{actual[key]!r}')
    import numpy,accelerate,torchvision,av,imageio,imageio_ffmpeg
    from transformers import Qwen3VLForConditionalGeneration,Qwen3VLProcessor
    from diffusers import MiniMaxH3Transformer3DModel,ModularPipeline
    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3
    helper=load_helper()
    _,libraries=helper.read_build_manifest(BUILD)
    for name in ('infinirt','infiniccl','infiniop','infinicore_cpp_api'):
        C.CDLL(str(BUILD/'install/lib'/f'lib{name}.so'),mode=C.RTLD_GLOBAL)
    C.CDLL(str(BUILD/'aot/attention128/libh3_bm128_model_adapter.so'),mode=C.RTLD_GLOBAL)
    import infinicore,infinilm
    actual['core_module']=infinicore.__file__;actual['lm_module']=infinilm.__file__
    for module in (numpy,accelerate,torchvision,av,imageio,imageio_ffmpeg):
        actual[module.__name__]=getattr(module,'__version__',None)
    if gpu:
        count=torch.cuda.device_count()
        arches=[torch.cuda.get_device_properties(i).gcnArchName.split(':',1)[0] for i in range(min(count,8))]
        if count<8 or arches!=['gfx936']*8:raise RuntimeError(f'Eight gfx936 DCUs required: {count}, {arches}')
        actual['devices']=arches
    print('H3_PUBLIC_ENVIRONMENT_PASS',json.dumps(actual),flush=True)
    return torch,helper,libraries


def smoke():
    torch,helper,libraries=probe(gpu=True)
    import infinicore as core
    from types import SimpleNamespace
    registrar=C.CDLL(str(libraries['mha']),mode=C.RTLD_GLOBAL)
    register=registrar.songshan_register_nt_mha_backend
    register.argtypes=[];register.restype=C.c_int
    error=registrar.songshan_nt_mha_last_error;error.argtypes=[];error.restype=C.c_char_p
    if register():raise RuntimeError((error() or b'MHA registration failed').decode(errors='replace'))
    adapter=SimpleNamespace();helper.install_vae_attention(torch,adapter,libraries['d64'])
    for rank in range(8):
        torch.cuda.set_device(rank);core.set_device(core.device('cuda',rank))
        device=f'cuda:{rank}'
        source=torch.linspace(-3,3,257,device=device,dtype=torch.float32)
        middle=torch.empty_like(source,dtype=torch.bfloat16);restored=torch.empty_like(source)
        torch.cuda.synchronize(rank)
        core.cast(core.from_torch(source),out=core.from_torch(middle));core.sync_device()
        core.cast(core.from_torch(middle),out=core.from_torch(restored));core.sync_device()
        torch.cuda.synchronize(rank)
        if not torch.equal(middle,source.bfloat16()) or not torch.equal(restored,source.bfloat16().float()):
            raise RuntimeError(f'CAST mismatch: GPU{rank}')
        for dim,heads in ((72,16),(128,7),(64,32)):
            generator=torch.Generator(device=device).manual_seed(42+rank)
            q,k,v=[torch.randn((1,63,heads,dim),device=device,dtype=torch.bfloat16,generator=generator) for _ in range(3)]
            torch.cuda.synchronize(rank)
            if dim==64:output=adapter.dispatch_attention_fn(q,k,v)
            else:
                output=torch.empty_like(q)
                core.mha(*(core.from_torch(t) for t in (q,k,v)),scale=dim**-.5,is_causal=False,out=core.from_torch(output))
                core.sync_device()
            torch.cuda.synchronize(rank)
            a,b,c=[t.transpose(1,2).float() for t in (q,k,v)]
            reference=(((a@b.transpose(-2,-1))*(dim**-.5)).softmax(-1)@c).transpose(1,2)
            torch.testing.assert_close(output.float(),reference,atol=.015,rtol=.025,equal_nan=False)
        print('H3_PUBLIC_GPU_SMOKE_ROW_PASS',rank,flush=True)
    print('H3_PUBLIC_GPU_SMOKE_PASS devices=8; no model weights loaded',flush=True)


def generate(args):
    # The declared runtime is checked again in this fresh child process.
    probe(gpu=True)
    helper=load_helper()
    output=Path(args.output).resolve() if args.output else ROOT/'outputs'/f"fl2va-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}.mp4"
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise RuntimeError(f'Output already exists: {output}')
    entry=RUNTIME/'InfiniLM-offline/examples/minimax_h3.py'
    forwarded=['--model-path',str(Path(args.model_path).resolve()),'--first-frame',str(RUNTIME/'Golde33443.jpg'),
        '--text',CONFIG['official_prompt'],'--gpus','0,1,2,3,4,5,6,7','--output',str(output)]
    forwarded,audit=helper.enforce_official_generation(entry,forwarded)
    _,libraries=helper.read_build_manifest(BUILD)
    profile=Path(str(output)+'.profile.json')
    audit.update(generation_status='running',official_spec=SPEC,
        aot_libraries={k:{'path':str(v),'sha256':sha(v)} for k,v in libraries.items()},
        selected_target={'path':CONFIG['d128_target'],'sha256':CONFIG['d128_target_sha256']})
    try:
        helper.generate(entry,forwarded,libraries,profile,audit)
        audit['generation_status']='completed'
    except BaseException:
        audit['generation_status']='failed';raise
    finally:
        helper.write_run_record(profile,audit)
    import av
    with av.open(str(output)) as media:
        stream=media.streams.video[0]
        summary={'width':stream.width,'height':stream.height,'fps':float(stream.average_rate),
            'video_codec':stream.codec_context.name,'pixel_format':stream.codec_context.format.name,
            'audio':bool(media.streams.audio)}
        if media.streams.audio:
            audio=media.streams.audio[0].codec_context
            summary.update(audio_codec=audio.name,audio_sample_rate=audio.sample_rate,
                audio_channels=len(audio.layout.channels))
        frames=sum(1 for _ in media.decode(video=0));summary['frames']=frames
    if (summary['width'],summary['height'],frames,summary['fps'])!=(768,928,124,24.0) or not summary['audio']:
        raise RuntimeError(f'Unexpected output media: {summary}')
    if (summary['video_codec'],summary['pixel_format'],summary.get('audio_codec'),
        summary.get('audio_sample_rate'),summary.get('audio_channels'))!=('h264','yuv420p','aac',32000,2):
        raise RuntimeError(f'Unexpected output codecs/audio format: {summary}')
    if len(audit.get('steps',[]))!=49:raise RuntimeError('Expected49 native forwards for50 configured steps')
    summary['sha256']=sha(output)
    Path(str(output)+'.media.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print('H3_PUBLIC_FULL_VIDEO_PASS',output,json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only',action='store_true',help='Check pinned assets and official arguments without native imports')
    mode.add_argument('--check',action='store_true',help='Check target Python/dependencies and native library loading without GPU queries')
    mode.add_argument('--gpu-smoke',action='store_true',help='Check all eight GPUs and selected CAST/MHA operations')
    parser.add_argument('--verify-all',action='store_true',help='Additionally hash every runtime file')
    parser.add_argument('--model-path',default=os.environ.get('H3_MODEL_DIR','/public/home/aclsylqidf/shared/MiniMax-H3/diffusers'))
    parser.add_argument('--output',help='New output filename; parent is created automatically')
    args=parser.parse_args()
    integrity(args.verify_all)
    if args.validate_only:
        print('H3_PUBLIC_STATIC_VALIDATION_PASS; no native import or GPU query',flush=True);return
    if not os.environ.get(CHILD):
        if sys.platform!='linux':raise RuntimeError('Use the official-compatible Linux environment')
        env=runtime_env();env[CHILD]='1'
        # A fresh interpreter receives the complete loader paths at startup.
        raise SystemExit(subprocess.call([sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env=env))
    if args.check:probe(False)
    elif args.gpu_smoke:smoke()
    else:generate(args)


if __name__=='__main__':main()
