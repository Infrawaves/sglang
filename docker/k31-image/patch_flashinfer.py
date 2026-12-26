"""Let FlashInfer's TRT-LLM MoE routing use the DynBlock kernel for K3.1's 896 experts.

Raises DynBlockKernelMaxNumExperts from 512 to 1024 in the installed flashinfer headers;
a no-op when already applied. Only builds read this header: build_flashinfer_dynblock.py
then recompiles the prebuilt jit-cache modules that include it.
"""

from build_flashinfer_dynblock import HEADER, PATCHED_HEADER_SHA256, sha256

# flashinfer-ai/flashinfer v0.7.7, before the single constant change.
ORIGINAL_HEADER_SHA256 = (
    "41c6a6e68340c56d570a29602a4347676e036ec6356845620d767c168dcfb3aa"
)
OLD = "static constexpr int DynBlockKernelMaxNumExperts = 512;"
NEW = "static constexpr int DynBlockKernelMaxNumExperts = 1024;  // K3.1 (896 experts)"


def main() -> None:
    digest = sha256(HEADER)
    if digest == PATCHED_HEADER_SHA256:
        print(f"{HEADER}: already patched")
        return
    text = HEADER.read_text()
    if digest != ORIGINAL_HEADER_SHA256 or text.count(OLD) != 1:
        raise SystemExit(f"{HEADER}: expected FlashInfer 0.7.7 routing header")
    HEADER.write_text(text.replace(OLD, NEW))
    if sha256(HEADER) != PATCHED_HEADER_SHA256:
        raise SystemExit(f"{HEADER}: unexpected patched header")
    print(f"{HEADER}: patched")


if __name__ == "__main__":
    main()
