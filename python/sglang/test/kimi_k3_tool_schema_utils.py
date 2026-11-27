"""Test support for Kimi K3 tool and response schemas validated by Walle workers."""

import asyncio
import functools
import importlib.util
from unittest.mock import patch


def walle_installed() -> bool:
    """An installed wheel must exercise the worker, including native load failures."""
    return importlib.util.find_spec("walle") is not None


class _PassthroughWallePool:
    """Echoes each schema unchanged when Walle is not installed in a test env."""

    async def canonical(self, schema_text: str):
        from sglang.srt.function_call.kimi_k3_tool_schema import WalleReply

        return WalleReply(canonical=schema_text)


def patch_passthrough_walle_if_uninstalled():
    """Return a patch context that stubs the Walle resolver when the walle wheel
    is not installed, or a no-op patch when it is installed."""
    from contextlib import nullcontext

    if walle_installed():
        return nullcontext()

    from sglang.srt.function_call import kimi_k3_tool_schema
    from sglang.srt.function_call.kimi_k3_tool_schema import (
        _WalleSchemaResolver,
        _WalleVerdictCache,
    )

    def make_resolver():
        return _WalleSchemaResolver(
            pool=_PassthroughWallePool(),
            cache=_WalleVerdictCache(1 << 20),
        )

    return patch.object(
        kimi_k3_tool_schema,
        "_process_walle_resolver",
        side_effect=make_resolver,
    )


@functools.cache
def _tool_schema_loop() -> asyncio.AbstractEventLoop:
    # One loop per process, as walle workers belong to the loop that started
    # them; made on first use, after imports have set the event loop policy.
    return asyncio.new_event_loop()


def run_on_tool_schema_loop(coroutine):
    """Run ``coroutine`` to completion on the process's shared test loop."""
    return _tool_schema_loop().run_until_complete(coroutine)
