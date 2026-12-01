# zskzwz — MiniMax-H3 finals

This repository is the single entry for the selected eight-DCU FL2VA implementation.
It contains the tested userspace runtime and its Python dependencies as ordinary
files, plus the selected NineToothed kernels, generated sources, checksums and
component source revision links. No personal AFS directory, historical experiment
folder, private cache, or manual assembly of three checkouts is required to run.

## Target environment

Use the competition's compatible Linux x86_64 environment:

- Python **3.11**, glibc **2.35** or compatible.
- Platform PyTorch distribution **2.9.0+das.opt1.dtk2604**, reporting Torch **2.9.0**,
  HIP **6.3.26093**, and C++11 ABI **1**.
- Eight **gfx936** Hygon DCUs and the platform's working DTK/HIP/RCCL installation.
- Official MiniMax-H3 model weights. Weights, system Torch and device drivers are
  supplied by the platform and are not redistributed in this repository.

All additional inference Python packages are included under `runtime/deps/`,
including the support and HTTP/2 packages added during finals recovery.
The program sets its dependency and library paths in a fresh child interpreter;
no pip installation, GPU compilation, or full InfiniCore/InfiniLM rebuild is
needed for the supplied prebuilt implementation. Triton is not imported to run
the precompiled NineToothed AOT kernels.

## Reproduce

Clone this repository at the exact commit listed in the submitted report. From
that checkout, use the platform's GPU-enabled Python command:

```bash
git clone https://github.com/Alien4546/songshan-h3-final.git
cd songshan-h3-final
# The report specifies the exact final commit to check out.
python3 run.py --validate-only --verify-all
python3 run.py --check
python3 run.py --gpu-smoke
set -o pipefail
PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 python3 run.py \
    --model-path /public/home/aclsylqidf/shared/MiniMax-H3/diffusers \
    --output outputs/dog_falls_asleep.mp4 2>&1 | tee generation.log
```

If the platform mounts weights elsewhere, change only `--model-path` to that
official directory. If it exposes a named Python executable, use that command
instead of `python3`. `H3_DTK_ROOT` can identify the platform DTK directory
(default `/opt/dtk`). `bash run.sh` is an equivalent convenience entry.

The required full workload remains **width768, height928,50 configured steps,
124 frames,seed42,FPS24**, prompt **A dog falls asleep** and the unmodified
official first-frame image. The original `examples/minimax_h3.py` is retained,
and its normalized source SHA256 and the first-frame SHA256 are verified before
running. No reduced-step or reduced-resolution generation mode is exposed by
this entry.49 native transformer forwards for50 configured steps is normal for
this pipeline.

Successful generation prints `H3_PUBLIC_FULL_VIDEO_PASS`, with a 768x928,
124-frame H264/yuv420p video,24FPS and AAC32000Hz stereo audio. It also writes
`.profile.json` and `.media.json` beside the output. Existing output files are
not overwritten.

`--validate-only` verifies static assets without importing native extensions or
querying GPUs. `--check` validates target versions, Python imports and native
loading without GPU queries. `--gpu-smoke` checks the selected operators on all
eight cards without loading model weights. Full generation is the default.

## Selected implementation and sources

- H3 attention: BF16 D128, query tile128, key tile16,4 warps,1 stage.
- Video-VAE attention: BF16 D64, query tile128, key tile32,4 warps,1 stage.
- Condition-encoder D72 attention, FP32/BF16 CAST, producer synchronization and
  TP8 completion handling are retained from the working implementation.
- SwiGLU, affine RMSNorm and32-bit-index candidates were not adopted.

`source_versions.json` pins public InfiniCore, InfiniLM and NineToothed component
repositories. `patches/` records integration changes. The selected AOT directories
under `runtime/build/aot/attention128/` and `attention64/` retain the actual
NineToothed DSL, generated C++ launchers with embedded GPU code objects, headers,
and compile metadata. The selected numerical kernel binaries retain their exact
successful-run SHA256 values. Only the small host symbol adapter's historical
RUNPATH was changed to `$ORIGIN`; its executable segments are unchanged and the
change is recorded in `evidence/adapter_relocation.json`.

`sources/provenance/` and `evidence/historical_*.json` preserve development records.
Their historical file paths describe evidence; the runtime does not load or
require those historical locations.

## Results and validation scope

The selected historical official-workload run completed in **483.284s**,
including H3 denoising **398.141s** and video-VAE decode **23.530s**. This is a
single historical team run, not an official baseline comparison or official
quality score. N16 is numerically different from the preceding N32 variant.

Public-checkout full-generation validation and the official FL2VA comparison
must be recorded before final submission; see `validation_status.json` for the
current factual status. Do not interpret static checks or archived historical
results as a new full-generation pass.

After the native output has completed, run the retained official FL2VA comparator:

```bash
python3 compare.py --native-video outputs/dog_falls_asleep.mp4 \
    --model-path /public/home/aclsylqidf/shared/MiniMax-H3/diffusers
```

It invokes the byte-identical `examples/minimax_h3_compare.py` from upstream
commit `65deb91f840ebaef752d028fad2f3217ce0950f4`, with `--tasks fl2va`.
The reference backend uses eight allocated cards split into four condition-encoder
and four transformer devices. If the organizer supplies a compatible reference
video, add `--reference-video /official/path/reference.mp4` to skip generating it.
Comparison-only SciPy/scikit-image dependencies are retained separately in
`runtime/deps/compare_v1`; their public wheel URLs and SHA256 values are recorded
in `sources/comparison_dependencies.json`. They are not added to the native
inference Python path.

The actual standard comparison log is saved as `official_compare.log` in the
printed comparison output directory. Because this command supplies an existing
native video, the comparator does not generate a new native timing measurement.
Keep the `.profile.json` from the matching native generation separately, and
report that distinction without inventing missing timing or similarity values.

For optional CPU relinking of the two supplied generated host wrappers (not a
Core/LM rebuild and not a new GPU compilation), the complete source is provided:

```bash
python3 scripts/relink_selected_host.py --output /new/writable/relinked-host
```

This writes a separate directory and does not replace the pinned run assets.
Full regeneration of the NineToothed device code additionally requires the
recorded matching vendor compiler/toolchain. The delivered prebuilt inference
route is the primary reproduction entry.

Retained third-party license and package metadata files remain alongside their
corresponding runtime packages. Source and binary dependencies retain their
upstream licenses.
