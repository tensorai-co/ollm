# Roadmap

1. `POST /v1/responses`, and `/metrics` for Prometheus
2. Tools, and answers that follow a JSON schema. `llm` has to support them first
3. Faster answers for a single user without cuBLASLt, with better kernels in `nn`
4. A container image and `ollm rm`
5. AMD GPUs, when `nn` supports them. Then prebuilt versions for macOS and Windows

## Before a release

GitHub has no free machines with NVIDIA GPUs, so test these by hand on one:

1. Build the archive: `sh scripts/package.sh dist` in `quay.io/pypa/manylinux_2_28_x86_64`.
2. Install it with `docs/install.sh` and `OLLM_DOWNLOAD_URL=file:///…/dist`.
3. Try `ollm info`, `ollm run`, `ollm serve` and `ollm bench` with a small model.

Then change the version in `Cargo.toml`, and push a tag such as `v0.1.0`.

## Add a model

Models are added in [`llm`](https://github.com/tensorai-co/llm). Afterwards:

```sh
cargo update -p tensorai-llm
python scripts/models.py ../llm
```
