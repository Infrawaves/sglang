import argparse

from sglang.cli.utils import get_git_commit_hash
from sglang.version import __version__


def version(args, extra_argv):
    print(f"sglang version: {__version__}")
    print(f"git revision: {get_git_commit_hash()[:7]}")


def _load_serve(argv):
    # For a dedicated CUDA launch with fixed device visibility, overlap
    # driver enumeration with Python imports before the engine spawns workers.
    import os

    if os.environ.get("SGLANG_K31_CUDA_INIT_OVERLAP") != "1":
        from sglang.cli.serve import serve

        return serve

    def has(option, value):
        return f"{option}={value}" in argv or any(
            argv[i : i + 2] == [option, value] for i in range(len(argv) - 1)
        )

    seed_reader = (
        os.environ.get("SGLANG_K31_SEED_PP2") == "1"
        and has("--load-format", "remote_instance")
        and has("--remote-instance-weight-loader-backend", "transfer_engine")
        and has("--disaggregation-mode", "prefill")
        and has("--pp-size", "2")
        and has("--nnodes", "2")
        and has("--tp-size", "8")
    )
    if (
        not os.environ.get("CUDA_VISIBLE_DEVICES")
        or not has("--model-type", "llm")
        or "--help" in argv
        or "-h" in argv
        or not (has("--load-format", "dummy") or seed_reader)
    ):
        from sglang.cli.serve import serve

        return serve

    import ctypes
    import time
    from concurrent.futures import ThreadPoolExecutor

    def initialize():
        started = time.perf_counter()
        driver = ctypes.CDLL("libcuda.so.1")
        rc = driver.cuInit(0)
        if rc != 0:
            raise RuntimeError(f"CUDA driver initialization failed: {rc}")
        print(
            f"[startup-timing] cuInit elapsed={time.perf_counter() - started:.3f}s",
            flush=True,
        )
        return driver

    with ThreadPoolExecutor(1, thread_name_prefix="cuda-init") as worker:
        initialized = worker.submit(initialize)
        from sglang.cli.serve import serve

        initialized.result()
    return serve


COOKBOOK_URL = "https://docs.sglang.io/cookbook"
COOKBOOK_EPILOG = (
    f"Deploying a specific model? Its cookbook page at {COOKBOOK_URL} carries the "
    "recommended command for it: GPU count, parallelism, quantization and the "
    "flags that matter for that model."
)


def main():
    parser = argparse.ArgumentParser(
        epilog=COOKBOOK_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # complex sub commands
    subparsers = parser.add_subparsers(dest="subcommand", required=True)
    subparsers.add_parser(
        "serve",
        help="Launch an SGLang server.",
        add_help=False,
    )
    subparsers.add_parser(
        "generate",
        help="Run inference on a multimodal model.",
        add_help=False,
    )

    # simple commands
    version_parser = subparsers.add_parser(
        "version",
        help="Show the version information.",
    )
    version_parser.set_defaults(func=version)

    args, extra_argv = parser.parse_known_args()

    if args.subcommand == "serve":
        _load_serve(extra_argv)(args, extra_argv)
    elif args.subcommand == "generate":
        from sglang.cli.generate import generate

        generate(args, extra_argv)
    elif args.subcommand == "version":
        version(args, extra_argv)
