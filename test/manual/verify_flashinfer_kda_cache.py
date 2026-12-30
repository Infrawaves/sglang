"""Standalone check of original JIT and cached CuTe entries on synthetic B200 inputs."""

import os

import torch
from flashinfer.kda import recurrent_kda
from flashinfer.kda_kernels import kda_chunked_bt16 as kda


@torch.inference_mode()
def check(enabled):
    os.environ["FLASHINFER_KDA_SGLANG_CACHE"] = str(int(enabled))
    kda.compile.cache_clear()
    results = []
    torch.manual_seed(1423)
    device = "cuda:0"
    heads = 12
    cases = 0
    for checkpoint in (False, True):
        for sizes in (
            (2048,),
            (768,),
            (256, 512),
            (256, 512, 768, 1024, 1280, 1536, 1792, 2048),
        ):
            n = len(sizes)
            shape = (1, sum(sizes), heads, 128)

            def rnd(*dims, dtype=torch.bfloat16):
                return torch.randn(*dims, dtype=dtype, device=device)

            inputs = dict(
                q=rnd(*shape),
                k=rnd(*shape),
                v=rnd(*shape),
                g=rnd(*shape),
                beta=rnd(*shape[:-1]),
                A_log=rnd(heads, dtype=torch.float32),
                dt_bias=rnd(heads * 128, dtype=torch.float32),
                lower_bound=-5.0,
                use_gate_in_kernel=True,
                beta_is_logit=True,
                cu_seqlens=torch.tensor(
                    [0, *sizes], device=device, dtype=torch.int64
                ).cumsum(0),
                ssm_state_indices=torch.arange(
                    n, device=device, dtype=torch.int32
                ).flip(0),
                backend="cute-dsl",
            )
            initial = rnd(n, heads, 128, 128, dtype=torch.float32)
            count = sum(x // 256 for x in sizes)
            if checkpoint:
                inputs.update(
                    checkpoint_every_n_tokens=256,
                    checkpoint_cu_starts=torch.tensor(
                        [0, *[x // 256 for x in sizes]],
                        device=device,
                        dtype=torch.int64,
                    ).cumsum(0),
                    checkpoint_state_indices=torch.arange(
                        count, device=device, dtype=torch.int32
                    ),
                )

            state = initial.clone()
            extra = {}
            if checkpoint:
                extra["state_checkpoints"] = torch.zeros(
                    (count, heads, 128, 128), device=device, dtype=torch.float32
                )
            values = recurrent_kda(**inputs, initial_state=state, **extra)
            torch.cuda.synchronize()
            assert kda.compile.cache_info().currsize, "unexpected fallback backend"
            assert not torch.equal(state, initial)
            results.append([values[0].clone(), state, *extra.values()])

            if enabled:
                for a, b in zip(original[cases], results[cases], strict=True):
                    assert torch.isfinite(a).all() and torch.equal(a, b)
                print(
                    "KDA_EQUAL",
                    checkpoint,
                    n,
                    sum(sizes),
                    len(results[cases]),
                    flush=True,
                )
            cases += 1
    return results


if __name__ == "__main__":
    import argparse
    import logging
    from unittest.mock import patch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prime",
        action="store_true",
        help="Populate the two variants in a trusted, image-specific cache before verification",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    original = check(False)
    if args.prime:
        check(True)
    # A miss must fail this check instead of comparing JIT output to itself.
    with patch.object(
        kda.cute, "compile", side_effect=AssertionError("unexpected KDA cache miss")
    ):
        optimized = check(True)
    print("KDA_DONE", len(optimized), flush=True)
