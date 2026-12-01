#!/usr/bin/env python3
"""Build a separate NineToothed BM64 candidate and compare it with installed BM32.

This is an operator experiment, not video generation or official performance
measurement. No installed library, official input script, or model is replaced.
Upload beside the previous diagnostic entry; run with python3 and eight DCUs.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from datetime import datetime, timezone
import errno
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from threading import Barrier
import traceback
import uuid


TARGET = "gfx936"
KERNEL = "h3_nt_mha_bf16_d128_bm64_round1"
DIAGNOSTIC_RUN = "official-round1-20261128_061434-551c78dd"
CHILD_WORK = "_H3_BM64_EXPERIMENT_WORK"
SAMPLES = 5
REPEATS = 3


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path = Path(path)
    pending = path.with_name(path.name + ".pending-" + uuid.uuid4().hex[:8])
    with pending.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(pending, path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime():
    afs = os.environ.get("IFAB_AFS_HOME")
    if not afs:
        raise RuntimeError("IFAB_AFS_HOME is missing.")
    root = (Path(afs) / "h3-finals-recovery/h3-runtime").resolve(strict=True)
    handoff = load_module(root / "h3_runtime_handoff.py", "bm64_handoff")
    entry_hash, image_hash = handoff.verify_official_inputs(root)
    helper = load_module(root / "InfiniLM-offline/examples/songshan_h3/run_fl2va.py", "bm64_helper")
    sources, libraries = helper.read_build_manifest(root / "build")
    evidence = root.parent / "experiments" / DIAGNOSTIC_RUN / "diagnostic_report.json"
    report = json.loads(evidence.read_text(encoding="utf-8"))
    if report.get("status") != "diagnostic_completed":
        raise RuntimeError("The real-shape diagnostic did not complete.")
    if not report.get("stable_in_this_three_replay_sample"):
        raise RuntimeError("The diagnostic baseline has unresolved replay differences.")
    fingerprints = {
        "official_entry_sha256": entry_hash, "first_frame_sha256": image_hash,
        "library_hashes": {key: digest(path) for key, path in libraries.items()},
    }
    if report.get("fingerprints_after") != fingerprints:
        raise RuntimeError("The runtime differs from the completed diagnostic baseline.")
    n = int(report["packed_sequence_length"])
    if n < 1:
        raise RuntimeError("Invalid sequence length in the diagnostic report.")
    config = dict(report.get("model_attention_configuration", {}))
    if config.get("num_attention_heads") is None or config.get("attention_head_dim") is None:
        model = Path(os.environ.get("H3_MODEL_DIR", "/public/home/aclsylqidf/shared/MiniMax-H3/diffusers"))
        checkpoint = json.loads((model / "transformer/config.json").read_text(encoding="utf-8"))
        for key in ("num_attention_heads", "attention_head_dim"):
            if config.get(key) is None:
                config[key] = checkpoint.get(key)
    heads = config.get("num_attention_heads")
    if not isinstance(heads, int) or heads <= 0 or heads % 8:
        raise RuntimeError(f"Cannot derive the TP8 attention heads: {config}")
    if config.get("attention_head_dim") != 128:
        raise RuntimeError(f"This experiment only supports D128, received {config}")
    return root, handoff, sources, libraries, fingerprints, evidence, n, heads // 8


def replace_once(source, old, new, component):
    if source.count(old) != 1:
        raise RuntimeError(f"Unexpected {component}; expected exactly one {old!r}")
    return source.replace(old, new, 1)


def private_cache_put(cache, data, filename, binary=True):
    destination = cache._make_path(filename)
    temporary = Path(cache._make_path(".pending_" + uuid.uuid4().hex))
    try:
        if isinstance(data, bytes):
            temporary.write_bytes(data)
        else:
            temporary.write_text(str(data), encoding="utf-8")
        try:
            os.replace(temporary, destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copyfile(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def configure_toolchain(scratch, output):
    # Reuses the reviewed offline compiler adaptations, not a handwritten kernel.
    (scratch / "tmp").mkdir()
    os.environ["TMPDIR"] = str(scratch / "tmp")
    tempfile.tempdir = str(scratch / "tmp")
    os.environ["TRITON_CACHE_DIR"] = str(scratch / "triton-cache")
    os.environ["NINETOOTHED_CACHE_DIR"] = str(scratch / "ninetoothed-cache")
    os.environ["NINETOOTHED_AOT_SKIP_LIBRARY"] = "1"
    import ninetoothed as nt
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.amd.driver import ty_to_cpp
    from triton.runtime.cache import FileCacheManager

    generation = importlib.import_module("ninetoothed.generation")
    aot = importlib.import_module("ninetoothed.aot")
    tool = importlib.import_module("triton.tools.compile")
    FileCacheManager.put = private_cache_put

    def offline_init(generator):
        ast.NodeTransformer.__init__(generator)
        generator._min_num_elements = 1
        generator._max_num_elements = 32768

    generation.CodeGenerator.__init__ = offline_init
    generation.CACHE_DIR = Path(os.environ["NINETOOTHED_CACHE_DIR"])
    generation.CACHE_DIR.mkdir()
    aot.calculate_default_configs = lambda: (4, 1)
    original_amdgcn = HIPBackend.make_amdgcn
    gep = re.compile(r"\bgetelementptr((?:\s+(?:inbounds|nuw|nusw))+)")

    def compatible_amdgcn(source, metadata, options):
        (output / "original.llir").write_text(source, encoding="utf-8")
        fixed = gep.sub(lambda m: "getelementptr" + "".join(
            " " + flag for flag in m[1].split() if flag not in ("nuw", "nusw")
        ), source)
        (output / "compatible.llir").write_text(fixed, encoding="utf-8")
        return original_amdgcn(fixed, metadata, options)

    HIPBackend.make_amdgcn = staticmethod(compatible_amdgcn)
    source = replace_once(inspect.getsource(tool.compile_kernel),
                          "triton.runtime.driver.active.map_python_to_cpp_type",
                          "_hip_type_map", "Triton host type mapper")
    namespace = dict(vars(tool), _hip_type_map=ty_to_cpp)
    exec(compile(source, "<offline_triton_aot>", "exec"), namespace)
    compile_kernel = namespace["compile_kernel"]
    compiled = scratch / "compiled"
    compiled.mkdir()

    class ExplicitTarget:
        def split(self, separator):
            return "hip", TARGET, 64

    def offline_compile(path, name, signature, grid, num_warps, num_stages):
        booleans = {"False": "0", "True": "1"}
        signature = ", ".join(booleans.get(t.strip(), t.strip()) for t in signature.split(","))
        args = tool.CompileArgs(
            path=str(path), kernel_name=name, signature=signature, grid=grid,
            target=ExplicitTarget(), num_warps=num_warps, num_stages=num_stages,
            out_path=compiled / name,
        )
        _, files = compile_kernel(args)
        if not files:
            raise RuntimeError("No host launcher was generated.")
        result = {}
        for file in files:
            key = file.with_suffix(".c").name if file.suffix == ".cpp" else file.name
            result[key] = re.sub(r"\bwarpSize\b", "64", file.read_text(encoding="utf-8"))
        return files[0].name.split(".")[1], result

    aot._compile = offline_compile
    aot._enumerate_variant_specs = lambda *_: [("generic_i64", (), (), nt.int64, nt.int64)]
    source = replace_once(inspect.getsource(aot._build_variant),
                          'param_types.append(f"{stride_type}:16")',
                          "param_types.append(stride_type)", "NineToothed stride specialization")
    exec(compile(source, "<unhinted_nt_aot>", "exec"), vars(aot))
    return nt, aot


def _build_candidate(work, dtk):
    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ is unavailable; the installed working runtime is untouched.")
    header = dtk / "include/hip/hip_runtime.h"
    with header.open("rb") as stream:
        stream.read(1)
    hip_lib = next((dtk / name for name in ("lib", "lib64")
                    if (dtk / name / "libamdhip64.so").is_file()), None)
    if hip_lib is None:
        raise RuntimeError("Cannot find the Hygon HIP link library.")
    output = work / "candidate"
    output.mkdir(mode=0o770)
    # Build caches are isolated and removed after a successful build or exception.
    with tempfile.TemporaryDirectory(prefix="bm64-cache-", dir=work) as directory:
        scratch = Path(directory)
        nt, aot = configure_toolchain(scratch, output)
        from ntops.kernels.scaled_dot_product_attention import premake
        import triton
        aot._HEADER_PATH = output / "ninetoothed.h"
        arrange, application, tensors = premake(
            False, emb_dim=128, is_causal=False, with_attn_mask=False,
            causal_variant=1, dtype=nt.bfloat16, block_size_m=64, block_size_n=32,
        )
        source = replace_once(inspect.getsource(application),
                              "1.4426950408889634 * scale * query[i]",
                              "1.4426950408889634 * ntl.cast(scale, ntl.float32) * query[i]",
                              "ntops attention FP32 scale expression")
        dsl_path = output / "attention_fp32math_dsl.py"
        dsl_path.write_text("import ninetoothed.language as ntl\n\n" + source, encoding="utf-8")
        module = load_module(dsl_path, "bm64_attention_dsl")
        nt.make(arrange, getattr(module, application.__name__), tensors,
                caller="cuda", kernel_name=KERNEL, output_dir=output, num_warps=4, num_stages=1)
        host_header = output / (KERNEL + ".h")
        text = host_header.read_text(encoding="utf-8")
        signature = re.search(rf"NineToothedResult launch_{KERNEL}\((.*?)\);", text, re.S)
        if signature is None:
            raise RuntimeError("The generated host launcher has an unexpected signature.")
        params = signature[1]
        arguments = ", ".join(param.strip().split()[-1] for param in params.split(","))
        dispatcher = output / (KERNEL + ".cpp")
        dispatcher.write_text(
            f'#include "{KERNEL}.h"\n'
            f'extern "C" NineToothedResult launch_{KERNEL}_generic_i64({params});\n'
            f'extern "C" NineToothedResult launch_{KERNEL}({params}) {{\n'
            f'    return launch_{KERNEL}_generic_i64({arguments});\n}}\n', encoding="utf-8")
        variant = output / (KERNEL + ".generic_i64.cpp")
        variant_text = variant.read_text(encoding="utf-8")
        for before, after in (
            ("ThreadSafeUnorderedMap<unsigned long long,", "ThreadSafeUnorderedMap<std::string,"),
            ("unsigned long long ctx_id = 0;", "std::string ctx_id;"),
            ("ctx_id = (unsigned long long)(uintptr_t)ctx;",
             "int device_id=-1; auto status=hipGetDevice(&device_id); "
             "if(status!=hipSuccess) return static_cast<int>(status); "
             'ctx_id=std::to_string(device_id)+":"+std::to_string((uintptr_t)ctx);'),
        ):
            variant_text = replace_once(variant_text, before, after, "device/context module cache")
        absolute_include = f'#include "{aot._HEADER_PATH}"'
        host_header.write_text(text.replace(absolute_include, '#include "ninetoothed.h"'), encoding="utf-8")
        variant.write_text("#include <string>\n" + variant_text.replace(
            absolute_include, '#include "ninetoothed.h"'), encoding="utf-8")
        library = output / (KERNEL + ".so")
        command = [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread",
                   "-Werror=return-type", "-D__HIP_PLATFORM_AMD__",
                   f"-I{dtk / 'include'}", f"-I{output}", str(dispatcher), str(variant),
                   f"-L{hip_lib}", f"-Wl,-rpath,{hip_lib}", "-lamdhip64", "-o", str(library)]
        print("BM64_HOST_LINK", json.dumps(command), flush=True)
        subprocess.run(command, check=True)
        manifest = {
            "kernel": KERNEL, "library": str(library), "sha256": digest(library),
            "head_dim": 128, "block_size_m": 64, "block_size_n": 32,
            "dtype": "BF16", "internal_scale_math": "FP32", "host_scale_abi": "FP64",
            "target": TARGET, "wave_size": 64, "num_warps": 4, "num_stages": 1,
            "module_cache": "device_id_and_context", "triton_version": triton.__version__,
            "ninetoothed_source_sha256": digest(Path(inspect.getfile(nt))),
            "ntops_attention_source_sha256": digest(Path(inspect.getfile(premake))),
            "scope": "separate NineToothed AOT candidate; not installed or integrated",
        }
        write_json(output / "manifest.json", manifest)
    print("H3_D128_BM64_BUILD_PASS", library, flush=True)
    return library


def build_candidate(work, dtk):
    keys = ("TMPDIR", "TRITON_CACHE_DIR", "NINETOOTHED_CACHE_DIR", "NINETOOTHED_AOT_SKIP_LIBRARY")
    previous_env = {key: os.environ.get(key) for key in keys}
    previous_tempdir = tempfile.tempdir
    try:
        return _build_candidate(work, dtk)
    finally:
        # The benchmark continues in this process after temporary build caches end.
        tempfile.tempdir = previous_tempdir
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


class TensorArg(C.Structure):
    _fields_ = [("data", C.c_void_p), ("shape", C.POINTER(C.c_uint64)),
                ("strides", C.POINTER(C.c_int64))]

    @classmethod
    def tensor(cls, tensor):
        shape = (C.c_uint64 * tensor.ndim)(*tensor.shape)
        strides = (C.c_int64 * tensor.ndim)(*tensor.stride())
        result = cls(tensor.data_ptr(), shape, strides)
        result._keep = (tensor, shape, strides)
        return result

    @classmethod
    def scalar(cls, value, kind):
        cell = kind(value)
        result = cls(C.addressof(cell), None, None)
        result._keep = cell
        return result


def load_launch(path):
    handle = C.CDLL(str(path))
    function = getattr(handle, "launch_" + path.stem)
    function.argtypes = [C.c_void_p] + [TensorArg] * 9
    function.restype = C.c_int
    return handle, function


def make_call(launch, q, k, v, output, stream):
    args = [TensorArg.tensor(t) for t in (q, k, v, q)]
    args.extend((TensorArg.scalar(0, C.c_int64), TensorArg.scalar(128 ** -0.5, C.c_double),
                 TensorArg.tensor(output), TensorArg.scalar(0, C.c_int64), TensorArg.scalar(1, C.c_int64)))
    def submit():
        status = launch(C.c_void_p(stream.cuda_stream), *args)
        if status:
            raise RuntimeError(f"AOT launcher returned error {status}")
    return submit


def check_case(torch, functions, rank, tokens, heads, layout, measure, barrier=None):
    with torch.cuda.device(rank), torch.inference_mode():
        stream = torch.cuda.Stream(device=rank)
        with torch.cuda.stream(stream):
            generator = torch.Generator(device=f"cuda:{rank}").manual_seed(42 + rank)
            q, k, v = [torch.randn((1, tokens, heads, 128), device=f"cuda:{rank}",
                                    dtype=torch.bfloat16, generator=generator).transpose(1, 2)
                       for _ in range(3)]
            if layout == "BHSD_contiguous":
                q, k, v = (t.contiguous() for t in (q, k, v))
            outputs = {name: torch.empty_like(q) for name in functions}
            calls = {name: make_call(launch, q, k, v, outputs[name], stream)
                     for name, launch in functions.items()}
            stream.synchronize()
            if barrier is not None:
                barrier.wait()
            first = {}
            changed = {}
            for name, submit in calls.items():
                changed[name] = []
                for repeat in range(REPEATS):
                    outputs[name].fill_(float("nan"))
                    submit()
                    stream.synchronize()
                    if not bool(torch.isfinite(outputs[name]).all()):
                        raise RuntimeError(f"Nonfinite output: GPU {rank}, {name}, N={tokens}")
                    if repeat == 0:
                        first[name] = outputs[name].clone()
                    elif not torch.equal(outputs[name], first[name]):
                        changed[name].append(repeat)
            exact = bool(torch.equal(first["bm32"], first["bm64"]))
            delta = (first["bm64"].float() - first["bm32"].float()).abs()
            row = {
                "device": rank, "tokens": tokens, "heads": heads, "head_dim": 128,
                "layout": layout, "nondefault_stream": True, "runs_per_backend": REPEATS,
                "changed_repeats": changed, "candidate_exact_equal_baseline": exact,
                "candidate_baseline_max_abs": delta.max().item(),
                "candidate_baseline_mean_abs": delta.mean().item(),
                "finite": True,
            }
            if measure:
                times = {name: [] for name in calls}
                for sample in range(SAMPLES):
                    order = ("bm32", "bm64") if sample % 2 == 0 else ("bm64", "bm32")
                    for name in order:
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record(stream)
                        calls[name]()
                        end.record(stream)
                        end.synchronize()
                        times[name].append(start.elapsed_time(end))
                row["event_samples_ms"] = times
                row["median_ms"] = {name: median(values) for name, values in times.items()}
                row["speedup"] = row["median_ms"]["bm32"] / row["median_ms"]["bm64"]
                # The reference is test-only, never used by the inference path.
                indices = sorted(set((0, min(31, tokens-1), min(32, tokens-1),
                                      min(63, tokens-1), min(64, tokens-1), tokens//2, tokens-2, tokens-1)))
                selected = torch.tensor(indices, device=q.device)
                reference = ((q[:, :, selected].float() @ k.float().transpose(-1, -2))
                             * (128 ** -0.5)).softmax(-1) @ v.float()
                reference_checks = {}
                for name in functions:
                    actual = first[name][:, :, selected].float()
                    error = (actual - reference).abs()
                    reference_checks[name] = {
                        "sampled_query_rows": indices, "max_abs": error.max().item(),
                        "mean_abs": error.mean().item(),
                        "passed": bool(torch.allclose(actual, reference, atol=0.01, rtol=0.02)),
                    }
                row["sampled_fp32_reference"] = reference_checks
            row["checks_passed"] = exact and all(not v for v in changed.values())
            if measure:
                row["checks_passed"] &= all(v["passed"] for v in row["sampled_fp32_reference"].values())
            return row


def assess_results(report, real_length):
    rows = report["latency_rows"] + report["concurrent_rows"]
    real_rows = [row for row in report["latency_rows"] if row["tokens"] == real_length]
    passed = (bool(rows) and all(row["checks_passed"] for row in rows)
              and len(report["concurrent_rows"]) == 32 and len(real_rows) == 2)
    eligible = passed and all(row["speedup"] > 1.03 for row in real_rows)
    return passed, eligible, real_rows


def child_main(work):
    root, handoff, sources, libraries, before, evidence, n, heads = runtime()
    import torch
    if torch.cuda.device_count() < 8:
        raise RuntimeError("Allocate eight gfx936 DCUs for this experiment.")
    architectures = [torch.cuda.get_device_properties(rank).gcnArchName.split(":", 1)[0] for rank in range(8)]
    if architectures != [TARGET] * 8:
        raise RuntimeError(f"Unexpected devices: {architectures}")
    report = {
        "status": "building", "scope": "synthetic-input operator experiment at the observed real sequence length; not a model/video quality or official speedup claim",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "real_sequence_length": n, "per_rank_heads": heads,
        "diagnostic_evidence": str(evidence), "fingerprints_before": before,
        "torch_version": torch.__version__, "hip_version": torch.version.hip,
        "latency_rows": [], "concurrent_rows": [], "installed_libraries_replaced": False,
    }
    write_json(work / "bm64_report.json", report)
    candidate = build_candidate(work, sources["dtk_root"])
    baseline = libraries["d128"]
    holders = [load_launch(path) for path in (baseline, candidate)]
    functions = {name: item[1] for name, item in zip(("bm32", "bm64"), holders)}
    report["candidate_library"] = str(candidate)
    report["candidate_sha256"] = digest(candidate)
    report["baseline_library"] = str(baseline)
    report["status"] = "benchmarking"
    for tokens in sorted(set((2048, 8208, n, n+1))):
        for layout in ("BHSD_contiguous", "BSHD_storage"):
            row = check_case(torch, functions, 0, tokens, heads, layout, True)
            report["latency_rows"].append(row)
            write_json(work / "bm64_report.json", report)
            print("H3_D128_BM64_AB", json.dumps(row), flush=True)
    if all(row["checks_passed"] for row in report["latency_rows"]):
        print("H3_D128_BM64_STAGE eight-device concurrent checks", flush=True)
        barrier = Barrier(8)
        def worker(rank):
            try:
                rows = []
                for tokens in (n, n+1):
                    for layout in ("BHSD_contiguous", "BSHD_storage"):
                        rows.append(check_case(torch, functions, rank, tokens, heads, layout, False, barrier))
                return rows
            except BaseException:
                barrier.abort()
                raise
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, rank) for rank in range(8)]
            for future in futures:
                for row in future.result():
                    report["concurrent_rows"].append(row)
                    write_json(work / "bm64_report.json", report)
                    print("H3_D128_BM64_CONCURRENT", json.dumps(row), flush=True)
    _, _, _, _, after, _, _, _ = runtime()
    if before != after:
        raise RuntimeError("Protected runtime fingerprints changed.")
    report["fingerprints_after"] = after
    passed, eligible, real_rows = assess_results(report, n)
    report["all_operator_checks_passed"] = passed
    report["eligible_for_model_replay"] = eligible
    report["production_promotion"] = False
    report["status"] = "experiment_completed"
    report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(work / "bm64_report.json", report)
    print("H3_D128_BM64_EXPERIMENT_DONE", json.dumps({
        "report": str(work / "bm64_report.json"), "checks_passed": passed,
        "eligible_for_model_replay": report["eligible_for_model_replay"],
        "real_length_speedups": [row["speedup"] for row in real_rows],
        "installed_libraries_replaced": False,
    }), flush=True)


def main():
    os.umask(0o007)
    if os.environ.get(CHILD_WORK):
        work = Path(os.environ[CHILD_WORK]).resolve(strict=True)
        try:
            child_main(work)
        except BaseException as error:
            write_json(work / "failure.json", {
                "type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc(),
            })
            raise
        return 0
    if sys.argv[1:] or sys.platform != "linux":
        raise RuntimeError("Run this entry without arguments on the Linux competition platform.")
    root, handoff, sources, libraries, fingerprints, evidence, n, heads = runtime()
    work = root.parent / "experiments" / f"d128-bm64-{datetime.now():%Y%m%d_%H%M%S}-{uuid.uuid4().hex[:8]}"
    work.mkdir(mode=0o770)
    shutil.copyfile(Path(__file__), work / "experiment_entry.py")
    print("H3_D128_BM64_WORK", work, flush=True)
    print(f"Operator test only: N={n}, heads per rank={heads}; no video or installed-library replacement.", flush=True)
    env = handoff.runtime_env(root)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] += os.pathsep + os.environ["PYTHONPATH"]
    env["LD_LIBRARY_PATH"] = os.pathsep.join([
        str(root / "build/install/lib"), "/opt/dtk/lib", "/opt/dtk/cuda/cuda/lib64",
        "/opt/dtk-26.04/dcc/gcvm/lib", "/opt/dtk-26.04/hip/lib", "/opt/dtk-26.04/dcc/lib",
        "/opt/hyhal/lib", env.get("LD_LIBRARY_PATH", ""),
    ])
    env.update({CHILD_WORK: str(work), "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    env.pop("H3_STAGE_TRACE_DIR", None)
    with (work / "run.log").open("x", encoding="utf-8") as log:
        with subprocess.Popen([sys.executable, str(Path(__file__).resolve())], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as child:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            status = child.wait()
    if status:
        print("H3_D128_BM64_FAILED", status, work / "run.log", flush=True)
        return 1
    report = json.loads((work / "bm64_report.json").read_text(encoding="utf-8"))
    if report.get("status") != "experiment_completed":
        raise RuntimeError("No completed experiment record was produced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
