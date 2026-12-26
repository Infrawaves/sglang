"""Rebuild FlashInfer's TRT-LLM MoE routing modules with the K3.1 DynBlock header.

patch_flashinfer.py raises DynBlockKernelMaxNumExperts to 1024, but the prebuilt
flashinfer-jit-cache modules were compiled with 512. This rebuilds every jit-cache copy of
the modules below from the patched header, for its provider's architecture, and replaces
it in place, so launches need no runtime switch and no on-site compile. Next to each module
it writes MARKER (see verify_image.py), recording what it was built from.

Each (module, architecture) builds in its own process, all in parallel: FlashInfer fixes
the target architectures from FLASHINFER_CUDA_ARCH_LIST when it is imported.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

MODULES = {
    "fused_moe_trtllm_sm100": "gen_trtllm_gen_fused_moe_sm100_module",
    "fused_moe_trtllm_sm107": "gen_trtllm_gen_fused_moe_sm100_module",
    "trtllm_gen_routing": "gen_trtllm_gen_routing_module",
}
MARKER = "k31-dynblock.json"
PATCHED_HEADER_SHA256 = (
    "7c86eef94b0aae016c07d5dd366a6e06661d92fede722e3ea7fae59544368b2b"
)
HEADER = (
    Path(sysconfig.get_paths()["purelib"])
    / "flashinfer/data/include/flashinfer/trtllm/fused_moe/RoutingCustomPolicy.cuh"
)

_BUILD_ONE = """
import shutil, sys
from flashinfer.jit import fused_moe
kwargs = {"enable_rubin": True} if sys.argv[3] == "fused_moe_trtllm_sm107" else {}
spec = getattr(fused_moe, sys.argv[1])(**kwargs)
if spec.name != sys.argv[3]:
    sys.exit(f"unexpected generated module: {spec.name}")
spec.build(verbose=False)
shutil.copyfile(spec.jit_library_path, sys.argv[2])
"""


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def arch_of(provider_id: str) -> str:
    # FLASHINFER_CUDA_ARCH_LIST spelling: "sm103a" -> "10.3a"
    major, minor, suffix = re.fullmatch(r"sm(\d+)(\d)([af]?)", provider_id).groups()
    return f"{major}.{minor}{suffix}"


def installed_modules():
    import flashinfer_jit_cache

    shim = metadata.version("flashinfer-jit-cache")
    if shim != "0.7.7+cu134" or flashinfer_jit_cache.__version__ != shim:
        raise SystemExit(f"unexpected FlashInfer jit-cache version: {shim}")
    jobs = []
    for provider in flashinfer_jit_cache.get_jit_cache_providers():
        if provider.version != shim or metadata.version(provider.distribution) != shim:
            raise SystemExit(f"incompatible FlashInfer provider: {provider}")
        for name in MODULES.keys() & provider.modules:
            target = Path(provider.jit_cache_dir) / name / f"{name}.so"
            if not target.is_file():
                raise SystemExit(f"missing provider module: {target}")
            jobs.append((target, arch_of(provider.provider_id)))
    site = Path(sysconfig.get_paths()["purelib"])
    copies = {p for name in MODULES for p in site.glob(f"flashinfer*/**/{name}.so")}
    targets = {target for target, _ in jobs}
    if targets != copies or len(jobs) != len(targets):
        raise SystemExit(f"untracked or duplicate routing modules: {copies ^ targets}")
    # v0.7.7 ci/cuda-versions.json ships these providers on both Linux architectures.
    required = {
        (arch, name)
        for arch in ("10.0a", "10.3a", "10.7a")
        for name in (
            "trtllm_gen_routing",
            "fused_moe_trtllm_sm107" if arch == "10.7a" else "fused_moe_trtllm_sm100",
        )
    }
    if missing := required - {(arch, target.stem) for target, arch in jobs}:
        raise SystemExit(f"missing FlashInfer jit-cache modules: {missing}")
    return jobs


def receipt(target: Path, arch: str) -> dict:
    return {
        "DynBlockKernelMaxNumExperts": 1024,
        "flashinfer": metadata.version("flashinfer-python"),
        "header_sha256": sha256(HEADER),
        "module_sha256": sha256(target),
        "arch": arch,
    }


def main() -> None:
    if sha256(HEADER) != PATCHED_HEADER_SHA256:
        sys.exit(f"{HEADER} is not patched; run patch_flashinfer.py first")
    jobs = installed_modules()
    # Each build is dominated by a few large translation units, so they run side by side,
    # sharing the cores between them.
    jobs_per_build = str(max(1, (os.cpu_count() or 1) // len(jobs)))

    def build(job):
        target, arch = job
        generator = MODULES[target.stem]
        with tempfile.TemporaryDirectory() as workspace:
            env = dict(
                os.environ,
                FLASHINFER_CUDA_ARCH_LIST=arch,
                FLASHINFER_WORKSPACE_BASE=workspace,
                MAX_JOBS=jobs_per_build,
            )
            built = Path(workspace) / target.name
            subprocess.run(
                [sys.executable, "-c", _BUILD_ONE, generator, str(built), target.stem],
                env=env,
                check=True,
            )
            shutil.copyfile(built, target)
        (target.parent / MARKER).write_text(json.dumps(receipt(target, arch), indent=1))
        return f"rebuilt {target} for {arch}"

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        for line in pool.map(build, jobs):
            print(line)


if __name__ == "__main__":
    main()
