import argparse
import logging

from sglang.cli.utils import get_git_commit_hash
from sglang.srt.environ import envs
from sglang.version import __version__


def version(args, extra_argv):
    print(f"sglang version: {__version__}")
    print(f"git revision: {get_git_commit_hash()[:7]}")


def _should_overlap_cuda_init(argv):
    # For a dedicated CUDA launch with fixed device visibility, overlap
    # driver enumeration with Python imports before the engine spawns workers.
    import os

    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if (
        not envs.SGLANG_K31_CUDA_INIT_OVERLAP.get()
        or mask.split(",", 1)[0].strip() in ("", "-1")
        or "--help" in argv
        or "-h" in argv
    ):
        return False

    # Parse only launch selectors, leaving validation to the actual backend.
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    for name in (
        "model-type",
        "device",
        "load-format",
        "disaggregation-mode",
        "nnodes",
        "remote-instance-weight-loader-backend",
        "remote-instance-weight-loader-seed-instance-ip",
        "config",
    ):
        parser.add_argument(f"--{name}")
    parser.add_argument("--pp-size", "--pipeline-parallel-size")
    parser.add_argument("--tp-size", "--tensor-parallel-size")
    parser.add_argument("--enable-memory-saver", action="store_true")
    parser.add_argument(
        "--remote-instance-weight-loader-seed-instance-service-port", type=int
    )
    try:
        options, extras = parser.parse_known_args(argv)
    except argparse.ArgumentError:
        return False

    # The full server parser accepts unambiguous abbreviations. An ignored
    # prefix may override a selector; leave device setup to the backend then.
    for arg in extras:
        option = arg.partition("=")[0]
        if option.startswith("--") and any(
            name.startswith(option) for name in parser._option_string_actions
        ):
            return False

    port = options.remote_instance_weight_loader_seed_instance_service_port
    seed_reader = (
        options.load_format == "remote_instance"
        and options.remote_instance_weight_loader_backend == "transfer_engine"
        and not options.enable_memory_saver
        and bool((options.remote_instance_weight_loader_seed_instance_ip or "").strip())
        and port is not None
        and 0 < port <= 65535
        and options.disaggregation_mode == "prefill"
        and options.nnodes == "2"
        and options.tp_size == "8"
        # GB300 uses a single pipeline stage across two four-GPU nodes.
        # Keep the PP2 seed protocol exclusive to the two-stage reader.
        and options.pp_size == ("2" if envs.SGLANG_K31_SEED_PP2.get() else "1")
    )
    if seed_reader:
        # Check the installed backend without importing its native extension
        # before the launcher's device selection.
        from importlib.machinery import PathFinder

        package = PathFinder.find_spec("mooncake")
        if (
            not package
            or not package.submodule_search_locations
            or not PathFinder.find_spec(
                "mooncake.engine", package.submodule_search_locations
            )
        ):
            return False
    return (
        options.config is None
        and options.device in (None, "cuda")
        and options.model_type == "llm"
        and (options.load_format == "dummy" or seed_reader)
    )


def _load_serve(argv):
    if not _should_overlap_cuda_init(argv):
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

        try:
            initialized.result()
        except (OSError, RuntimeError) as exc:
            logging.getLogger(__name__).warning(
                "Skipping early CUDA initialization; using normal device startup: %s",
                exc,
            )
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
