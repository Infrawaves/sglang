# Kimi K3.1 B200 PP2 prefill

Build the multicast library from the repository root with a CUDA toolkit
supporting SM100. Include the output next to dcp72.py in the runtime image.

```sh
nvcc -O3 -arch=sm_100a -shared -Xcompiler -fPIC \
  examples/kimi_k31/b200_prefill/dcp72.cu \
  -o python/sglang/srt/models/libdcp72.so.1
```

flags.json lists the base prefill environment for the 48/45 split.
For the PP layout fix, additionally set SGLANG_PP_PREFILL_VALIDATE=1
on both stages. Replace both stages together because the prefill control
message format changes. A residual layout mismatch stops the scheduler
before the gather. Monitor scheduler errors as well as CUDA errors.

processor-prewarm.patch is optional and targets the external deployment
template prefill.yaml.tmpl. It primes the local processor cache before TP
workers start.
