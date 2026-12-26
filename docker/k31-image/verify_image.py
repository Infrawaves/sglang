"""Verify K31 image artifacts and CPU import contracts without CUDA launches."""

import inspect
import json
import os
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import build_deepgemm
import build_dynamo
import build_flashinfer_dynblock as dynblock
import overlay_flashinfer_prims_ts as prims_ts
from packaging.requirements import Requirement

SGLANG = Path("/sgl-workspace/sglang")


def check_packages() -> None:
    project = tomllib.loads((SGLANG / "python/pyproject.toml").read_text())["project"]
    requirements = (
        project["dependencies"] + project["optional-dependencies"]["cache-accounting"]
    )
    required = {
        "torch",
        "sglang-kernel",
        "sgl-deep-gemm",
        "sgl-flash-mla",
        "flashinfer-python",
        "xgrammar",
        "redis",
        "av",
        "pillow",
        "pillow-heif",
        "jsonschema",
        "jsonschema-rs",
        "jsonschema-specifications",
    }
    for requirement in map(Requirement, requirements):
        name = requirement.name.replace("_", "-").lower()
        if name in required:
            installed = version(name)
            if installed not in requirement.specifier:
                raise SystemExit(f"{name} {installed} violates {requirement}")
            print(name, installed)
            required.remove(name)
    if required:
        raise SystemExit(f"missing pyproject requirements: {required}")
    if version("flashinfer-cubin") != version("flashinfer-python"):
        raise SystemExit("FlashInfer cubin and Python versions differ")
    import torch

    if torch.version.cuda != "13.4":
        raise SystemExit(f"unexpected PyTorch CUDA version: {torch.version.cuda}")


def check_flash_mla() -> None:
    import flash_mla
    from flash_mla import fused_norm_rope_attn_rope_cast as mega
    from sglang.kernels.ops.attention import flash_mla_interface as mla
    from sglang.kernels.ops.attention.dsa import flashmla_token_pack as pack

    if not mla.supports_native_heads() or not pack.flashmla_token_pack_available():
        raise SystemExit("FlashMLA native heads and token packing are required")
    for op in (
        flash_mla.sparse_decode_num_sm_parts,
        flash_mla.get_mla_metadata,
        flash_mla.get_mla_decoding_metadata,
        flash_mla.flash_mla_with_kvcache,
        flash_mla.flash_mla_sparse_fwd,
        flash_mla.flash_mla_sparse_fwd_small_heads,
        mega.prefill,
        mega.decode,
        pack.flashmla_token_pack_prepare,
        pack.flashmla_kv_token_packed,
    ):
        if not callable(op):
            raise SystemExit(f"missing FlashMLA operation: {op}")
    inspect.signature(flash_mla.flash_mla_with_kvcache).bind_partial(
        use_legacy=True, heads_per_group=1
    )
    header = SGLANG / "python/sglang/kernels/jit/csrc/dsa/flashmla_token_pack.cuh"
    if "void flashmla_token_pack_prepare(" not in header.read_text():
        raise SystemExit(f"missing token pack JIT implementation in {header}")
    print("verified sgl-flash-mla and JIT sources", flash_mla.__file__)


def check_dynblock() -> None:
    if dynblock.sha256(dynblock.HEADER) != dynblock.PATCHED_HEADER_SHA256:
        raise SystemExit("DynBlock patch missing")
    for target, arch in dynblock.installed_modules():
        marker = json.loads((target.parent / dynblock.MARKER).read_text())
        if marker != dynblock.receipt(target, arch):
            raise SystemExit(f"stale DynBlock module or header for {target}")
        print("verified DynBlock", target, arch)


def check_deepgemm() -> None:
    if json.loads(build_deepgemm.MARKER.read_text()) != build_deepgemm.receipt():
        raise SystemExit("DeepGEMM build receipt does not match the installed module")
    import deep_gemm

    if (
        Path(deep_gemm.__file__).resolve().parent
        != build_deepgemm.MARKER.parent.resolve()
    ):
        raise SystemExit(f"unexpected DeepGEMM import: {deep_gemm.__file__}")
    for op in (
        deep_gemm.fp8_fp4_mega_moe,
        deep_gemm.destroy_localizer,
        deep_gemm.transform_weights_for_mega_moe,
        deep_gemm.transform_sf_into_required_layout,
    ):
        if not callable(op):
            raise SystemExit(f"missing DeepGEMM operation: {op}")


def check_dynamo() -> None:
    for name in ("ai-dynamo", "ai-dynamo-runtime"):
        if version(name) != build_dynamo.DYNAMO_VERSION:
            raise SystemExit(f"unexpected {name} {version(name)}")
    expected = {
        "key": build_dynamo.recipe_key(),
        "commit": build_dynamo.DYNAMO_COMMIT,
        "core_sha256": build_dynamo.sha256(build_dynamo.CORE),
    }
    if json.loads(build_dynamo.MARKER.read_text()) != expected:
        raise SystemExit(
            "Dynamo runtime, patches or staging hook differ from the build"
        )
    for name, marker in (
        ("_compat.py", 'KimiK31ForConditionalGeneration"} & set('),
        ("args.py", "# K3.1 DSA DCP decode edit"),
        ("register.py", "# K3.1 model card edit"),
        ("register.py", build_dynamo.STAGE_HOOK_MARKER),
    ):
        path = build_dynamo.DYNAMO_SGLANG / name
        if marker not in path.read_text():
            raise SystemExit(f"{path} lacks {marker!r}")
        compile(path.read_bytes(), str(path), "exec")


def main() -> None:
    commit = (SGLANG / ".k31-source-commit").read_text().strip()
    if not commit or commit != os.environ["SGLANG_BUILD_COMMIT"]:
        raise SystemExit("K31 source revision does not match the image")
    check_packages()
    import sglang
    from sglang.srt.function_call.kimi_k3_tool_schema import check_walle_installed

    if Path(sglang.__file__).resolve().parent != SGLANG / "python/sglang":
        raise SystemExit(f"unexpected SGLang import: {sglang.__file__}")
    check_walle_installed()
    check_flash_mla()
    prims_ts.verify()
    check_dynblock()
    check_deepgemm()
    check_dynamo()
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from sglang.srt.mem_cache.rust_tree_core import extension",
        ],
        cwd="/tmp",
        check=True,
        timeout=600,
    )
    print("verified K31 image", commit)


if __name__ == "__main__":
    main()
