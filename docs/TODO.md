# Roadmap

1. `/metrics` for Prometheus
2. A container image
3. Pictures from addresses, only for domains that you allow
4. AMD GPUs, when `nn` supports them. Then prebuilt versions for macOS and Windows

## Before a release

GitHub has no free machines with NVIDIA GPUs, so test these by hand on one:

1. Build the archive: `sh scripts/package.sh dist` in `quay.io/pypa/manylinux_2_28_x86_64`.
2. Install it with `docs/install.sh` and `OLLM_DOWNLOAD_URL=file:///…/dist`.
3. Try `ollm info`, `ollm add`, `ollm run`, `ollm serve`, `ollm bench` and `ollm rm` with a small
   model, also with a picture (`--image`), and Codex as in the README.
4. Start `ollm serve` without a model, and switch between two models through the API. All of the
   GPU's memory has to come back.

Then change the version in `Cargo.toml`, and push a tag such as `v0.1.0`.

## Add a model

The list of models is in [`llm`](https://github.com/tensorai-co/llm), and so is the code for them.
Its [plan](https://github.com/tensorai-co/llm/blob/main/docs/TODO.md#adding-a-model) says how to add
one. Afterwards, `cargo update -p tensorai-llm` brings it here.

`ollm list` shows **instruct** models, which were trained to follow instructions and to chat.
**Base** models only continue a text. `llm` has a few whose publishers have no instruct model of
them. They run by their name, but the list leaves them out.
