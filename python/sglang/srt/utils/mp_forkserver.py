"""Opt-in multiprocessing forkserver that preloads heavy modules for children.

Enabled by SGLANG_FORKSERVER_PRELOAD_MODULES. Children fork from a server that
imported those modules once, instead of re-importing them as under "spawn".
"""

import functools
import multiprocessing
import multiprocessing.context
import multiprocessing.forkserver
import os

from sglang.srt.environ import envs


def _run_with_parent_env(env: dict, target, *args, **kwargs):
    # A forkserver child inherits the server's environment, which may predate
    # changes the parent made later; restore the parent's, as spawn would.
    os.environ.clear()
    os.environ.update(env)
    return target(*args, **kwargs)


class _EnvForwardingForkServerProcess(multiprocessing.context.ForkServerProcess):
    @staticmethod
    def _Popen(process_obj):
        if process_obj._target is not None:
            process_obj._target = functools.partial(
                _run_with_parent_env, dict(os.environ), process_obj._target
            )
        return multiprocessing.context.ForkServerProcess._Popen(process_obj)


class _EnvForwardingForkServerContext(multiprocessing.context.ForkServerContext):
    Process = _EnvForwardingForkServerProcess


def install_forkserver(modules: tuple[str, ...]) -> None:
    """Make the env-forwarding forkserver the default start method; idempotent."""
    default = multiprocessing.context._default_context
    if isinstance(default._actual_context, _EnvForwardingForkServerContext):
        return
    ctx = _EnvForwardingForkServerContext()
    ctx.set_forkserver_preload(list(modules))
    # Private attribute: set_start_method only accepts the stock context names.
    default._actual_context = ctx


def start_forkserver_early() -> None:
    """Start the preloading forkserver now, so its imports overlap the caller's."""
    modules = envs.SGLANG_FORKSERVER_PRELOAD_MODULES.get()
    if not modules:
        return
    install_forkserver(modules)
    multiprocessing.forkserver.ensure_running()
