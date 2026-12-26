# syntax=docker/dockerfile:1.7
# From a clean standalone checkout with tags and a native Walle wheel directory:
# docker buildx build -f docker/k31.Dockerfile --build-context walle_wheels=/path/to/wheels \
#   --build-arg SGLANG_BUILD_COMMIT="$(git rev-parse HEAD)" -t k31:local --load .
# BASE_IMAGE can also be the immutable digest reference for this release.
ARG BASE_IMAGE=lmsysorg/sglang:v1.0.1
FROM ${BASE_IMAGE}
WORKDIR /sgl-workspace
# The release framework image installs its tagged checkout editable. Check it before replacement.
RUN test "$(git -C sglang rev-parse HEAD)" = 48602b700b00aab999a28a1925c8012bec4c604a

COPY docker/k31-image/ /opt/k31-image/
# Finish dependency installations before touching FlashInfer's installed files.
RUN python3 /opt/k31-image/build_dynamo.py
RUN --mount=type=bind,from=walle_wheels,target=/wheels \
    arch="$(uname -m)" && case "$arch" in \
        aarch64) digest=b3d515a3ec1072ebd95df6e2dd87c4655653c3cf70382ca791b25f7623541f3a ;; \
        x86_64) digest=15e7628d631611b1b47cc3d897a672230fde21c47c55c36104785f4cef10c47b ;; \
        *) exit 1 ;; esac \
    && wheel="/wheels/walle-0.1.19-py3-none-linux_${arch}.whl" \
    && echo "$digest  $wheel" | sha256sum -c - \
    && uv pip install --reinstall --no-deps "$wheel" \
    && uv pip install "redis>=6.4" av==16.1.0 "pillow<13" pillow-heif \
         "jsonschema>=4.23.0" jsonschema-rs==0.58.3 "jsonschema-specifications>=2023.03.6"

# The independent sgl-flash-mla wheel and SGLang JIT supply FlashMLA. DeepGEMM
# v0.3.0 already has the decode heuristic. Rebuild it at the audited commit.
RUN python3 /opt/k31-image/build_deepgemm.py
RUN python3 /opt/k31-image/overlay_flashinfer_prims_ts.py \
    && python3 /opt/k31-image/patch_flashinfer.py \
    && python3 /opt/k31-image/build_flashinfer_dynblock.py

ARG SGLANG_BUILD_COMMIT
ARG SGLANG_IMAGE_TAG=k31:local
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT} SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG} SGLANG_BUILD_URL=""
LABEL org.opencontainers.image.source="https://github.com/Infrawaves/sglang" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" ai.sglang.image.tag="${SGLANG_IMAGE_TAG}" \
      ai.sglang.build.url="" org.opencontainers.image.url=""
# Use the checkout for setuptools-scm without baking the local Git database into an image layer.
RUN --mount=type=bind,target=/src \
    --mount=type=cache,target=/root/.cache/uv \
    --mount=type=cache,target=/root/.cargo/registry \
    --mount=type=cache,target=/root/.cargo/git \
    test -d /src/.git \
    && rm -rf /sgl-workspace/sglang \
    && cp -a /src /sgl-workspace/sglang \
    && cd /sgl-workspace/sglang \
    && git config --global --add safe.directory /sgl-workspace/sglang \
    && git rev-parse HEAD > .k31-source-commit \
    && test "$(cat .k31-source-commit)" = "$SGLANG_BUILD_COMMIT" \
    && git diff --quiet HEAD -- \
    && python3 scripts/release/get_version_tag.py \
    && uv pip install --reinstall-package sglang --no-deps -e python \
    && rm -rf .git
WORKDIR /sgl-workspace/sglang
RUN python3 /opt/k31-image/verify_image.py \
    && python3 -m sglang.launch_server --help >/dev/null
