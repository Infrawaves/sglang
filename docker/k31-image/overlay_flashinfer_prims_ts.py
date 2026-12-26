"""Check the native FlashInfer Prims-TS tree. Keep the old image entry point."""

import hashlib
import inspect
from importlib.metadata import version
from pathlib import Path

# v0.7.7, 7ac8e6a88583dbb9ca027ba25e1787a8305cfd08. Hash each relative
# POSIX path, NUL and unmodified .py contents in lexicographic path order.
TREE_SHA256 = "be97b4b936dc6e46130d488c535802ba19f1d2fd8977fbf85cc2f833175b2af5"


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for name in sorted(p.relative_to(root).as_posix() for p in root.rglob("*.py")):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes())
    return digest.hexdigest()


def verify() -> None:
    if version("flashinfer-python") != "0.7.7":
        raise SystemExit("expected FlashInfer 0.7.7 for native Prims-TS")

    import torch
    from flashinfer.attention import prims_ts

    root = Path(prims_ts.__file__).resolve().parent
    if tree_sha256(root) != TREE_SHA256:
        raise SystemExit(f"unexpected Prims-TS Python sources in {root}")
    # The workspace helper resolves a real CUDA device even without compilation.
    # Bind both plan shapes here. SGLang checks device support at server startup.
    wrapper = prims_ts.BatchSparseMLADecodePagedTSWrapper
    for packed in (False, True):
        args = (torch.device("cuda"), 1, 64)
        kwargs = dict(
            max_topk=2048,
            max_q_len=2048 if packed else 1,
            packed_query=packed,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format="native",
            return_lse=True,
        )
        inspect.signature(wrapper.plan).bind(None, *args, **kwargs)
        inspect.signature(prims_ts.get_prims_ts_sparse_mla_decode_workspace_size).bind(
            *args, **kwargs
        )
    inspect.signature(wrapper.run).bind(
        None,
        None,
        None,
        None,
        None,
        qo_indptr=None,
        out=None,
        lse=None,
        softmax_scale=1.0,
        output_scale=1.0,
        validate=False,
    )
    print("verified native FlashInfer 0.7.7 Prims-TS", root)


if __name__ == "__main__":
    verify()
