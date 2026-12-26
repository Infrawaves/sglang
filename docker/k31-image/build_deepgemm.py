"""Rebuild the pinned sgl-deep-gemm wheel with its native MegaMoE decode heuristic.

The host heuristic is compiled into _C.so. Preserve the build receipt so a
later wheel replacement cannot silently drop it. v0.3.0 includes #130.
"""

import hashlib
import json
import subprocess
import sys
import sysconfig
import tempfile
from importlib.metadata import version
from pathlib import Path

DEEPGEMM_REPO = "https://github.com/sgl-project/DeepGEMM"
DEEPGEMM_VERSION = "0.3.0"
DEEPGEMM_COMMIT = "9e63a8d8dca9e320836a635119a34c232eec3788"
# deep_jit includes elfutils/libdwfl.h, which the build needs.
APT_PACKAGES = ["libdw-dev"]

SITE = Path(sysconfig.get_paths()["purelib"])
MARKER = SITE / "deep_gemm/k31-deepgemm.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt() -> dict:
    installed = version("sgl-deep-gemm")
    if installed != DEEPGEMM_VERSION:
        raise SystemExit(f"sgl-deep-gemm {installed}, expected {DEEPGEMM_VERSION}")
    return {
        "key": sha256(Path(__file__)),
        "commit": DEEPGEMM_COMMIT,
        "module_sha256": sha256(SITE / "deep_gemm/_C.so"),
    }


def run(*cmd: str, cwd: Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> None:
    expected = receipt()
    if MARKER.exists() and json.loads(MARKER.read_text()) == expected:
        print("DeepGEMM already rebuilt from", DEEPGEMM_COMMIT)
        return

    run("apt-get", "update", "-qq", cwd=Path("/"))
    run(
        "apt-get",
        "install",
        "-y",
        "-qq",
        "--no-install-recommends",
        *APT_PACKAGES,
        cwd=Path("/"),
    )
    run("bash", "-c", "rm -rf /var/lib/apt/lists/*", cwd=Path("/"))

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "DeepGEMM"
        run("git", "clone", "--quiet", DEEPGEMM_REPO, str(src), cwd=Path(tmp))
        run("git", "checkout", "--quiet", DEEPGEMM_COMMIT, cwd=src)
        run("git", "submodule", "update", "--init", "--recursive", "--quiet", cwd=src)
        source_version = (src / "sgl_deep_gemm/VERSION").read_text().strip()
        heuristic = src / "csrc/jit_kernels/heuristics/mega_moe.hpp"
        if source_version != DEEPGEMM_VERSION or (
            "int block_m = num_expected_tokens <= 2 ? 16 : 64;"
            not in heuristic.read_text()
        ):
            raise SystemExit("unexpected DeepGEMM version or MegaMoE decode heuristic")
        run("bash", "build_sgl_deep_gemm.sh", cwd=src)
        wheels = sorted((src / "dist").glob("*.whl"))
        if len(wheels) != 1:
            raise SystemExit(f"expected one sgl-deep-gemm wheel, got {wheels}")
        run(
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--force-reinstall",
            str(wheels[0]),
            cwd=src,
        )

    MARKER.write_text(json.dumps(receipt()))
    print("installed sgl-deep-gemm", DEEPGEMM_COMMIT)


if __name__ == "__main__":
    main()
