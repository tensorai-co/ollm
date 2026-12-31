<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.png">
    <img src="docs/images/banner-light.png" alt="oLLM. Open Inference Large Language Models. Downloads, runs and serves open models on your own GPU." width="100%">
  </picture>
</p>

**oLLM** is an open inference engine for large language models. It downloads a model, runs it on
your own GPU, and serves it through an API that works with the OpenAI libraries. It is a single
program written in Rust, so there is no Python to set up.

> [!NOTE]
> oLLM is new. Tool calls, answers that follow a schema, and images are not supported yet. The
> [roadmap](docs/TODO.md) shows what comes next.

## Highlights

- **115 models, each in up to three sizes.** Pick one by its name, such as `qwen3.5:4b`. The results of
  each model were compared with Transformers.
- **Two commands.** `ollm add` downloads a model, and `ollm run` starts a chat.
- **An API you know.** `ollm serve` works with the OpenAI libraries, with streaming and reasoning.
- **Many users at once.** Up to 256 requests share the GPU, and new ones join right away.
- **A benchmark for any supported GPU.** `ollm bench` shows the speed, the waiting time and the
  cost of a million tokens.

## Install

```sh
curl -fsSL https://tensorai-co.github.io/ollm/install.sh | sh
```

Then pick a model and chat:

```sh
ollm add
ollm run
```

The script puts one file into `~/.local/bin`. It needs no root and changes nothing else. Run it
again to update, or delete the file to remove oLLM. You can [read it](docs/install.sh) first.

| You need | |
|---|---|
| System | Linux on x86-64 or ARM64, such as Ubuntu 20.04, Debian 10, RHEL 8 or later |
| GPU | NVIDIA, from Turing (RTX 20, T4) on, with driver 580 or later. CUDA is not needed |

To choose the version or the folder, set `OLLM_VERSION` or `OLLM_INSTALL_DIR`:

```sh
curl -fsSL https://tensorai-co.github.io/ollm/install.sh | OLLM_VERSION=0.1.0 sh
```

<details>
<summary>Build it with Rust</summary>

```sh
cargo install --git https://github.com/tensorai-co/ollm --features cuda,fetch
```

Without `--features`, it also builds on a Mac. Models then run on the CPU, which is slow.

</details>

## Models

```sh
ollm list                     # All models
ollm list qwen                # Search
ollm add qwen3.5:4b           # Download one
ollm add qwen3.6:27b@q4_k_m   # A larger one in 4 bits
ollm add                      # Pick from new models that fit your GPU
ollm list --downloaded        # What is on this computer
```

Only `ollm add` downloads. The other commands work without the internet. It shows a progress bar,
and `--no-progress` turns that off, such as for scripts.

A name is `model:size@version`. The version says how small the numbers are:

| Size | Version | |
|---|---|---|
| Original | `bf16`, and sometimes another one | As the publisher has released it |
| 8 bits | `fp8` or `q8_0` | Half the size, and nearly the same answers |
| 4 bits | `q4_0` or `q4_k_m` | About a third of the size, and a bit less exact |

Without a version, you get the original, or the one with 8 bits if the original has more than 24 GB.
Smaller versions come from the publisher too, or from [unsloth](https://huggingface.co/unsloth) if
the publisher has none. `ollm list` marks those.

Every version stands for the same exact files on every computer. `ollm list --json` shows
where they come from.

The list is fixed, and only names from it work. All of them are instruct models from publishers of
open models, which were trained to follow instructions and to chat. New ones are added in
[`llm`](https://github.com/tensorai-co/llm), after a comparison with Transformers.

## Chat

```sh
ollm run qwen3.5:4b                               # Chat
ollm run gemma4:e4b "Why is the sky blue?"        # Ask once
cat main.rs | ollm run gpt-oss:20b "Explain this" # Ask about a file
ollm run smollm3:3b "Write a poem" > poem.txt     # Save the answer
```

In a chat, `Ctrl-C` stops an answer, `/clear` starts again, and `/bye` ends it.

## Serve

```sh
ollm serve gpt-oss:20b
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="gpt-oss:20b",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(reply.choices[0].message.content)
```

| Address | |
|---|---|
| `POST /v1/chat/completions` | Chat, whole or as a stream |
| `GET /v1/models` | The model that runs |
| `GET /health` | `200` when it is ready, or else `503` |

- **Reasoning** comes in `reasoning_content`, apart from the answer.
- **Settings that oLLM does not support** give an error. They are never ignored.
- **Other computers** can connect if you add `--host 0.0.0.0`. Use `--api-key` as well, and a proxy
  with HTTPS if it is on the internet.
- **Each server runs one model.** For more, start another one with a different `--port`.

## Benchmark

```sh
ollm bench qwen3.5:4b --price-per-hour 0.57
```

This takes a minute or two and prints Markdown, so you can share the result. This is `qwen3.5:4b`
on an RTX PRO 4000 with 24 GB, rented for $0.57 an hour. Each request reads 1,024 tokens and
writes 256:

| Requests at once | Output tokens/s | Total tokens/s | Tokens/s for each | First token | 99% within | Whole answer |
| ---------------: | --------------: | -------------: | ----------------: | ----------: | ---------: | -----------: |
|                1 |            35.5 |            178 |              36.2 |      157 ms |     171 ms |        7.2 s |
|                8 |             231 |          1,155 |              33.4 |      770 ms |      1.2 s |        8.8 s |
|               64 |             682 |          3,410 |              14.1 |       5.1 s |     10.0 s |       23.7 s |
|              115 |             748 |          3,740 |               8.7 |       9.5 s |     18.5 s |       38.8 s |

| 1M tokens | Best tokens/s |        Time |    Cost |
| --------: | ------------: | ----------: | ------: |
|     Input |         6,458 |  2 min 34 s | $0.0245 |
|    Output |         1,347 | 12 min 22 s | $0.1176 |

- **The first row** is what a single user gets. The last one is as many requests as fit, up to 256.
- **First token** is the wait until an answer starts. All requests start together, which is the
  hardest case.
- **1M tokens** shows the GPU at its best, when it only reads or only writes.

| Flag | Default | |
|---|---|---|
| `--input-tokens` | `1024` | The length of each prompt |
| `--output-tokens` | `256` | The length of each answer |
| `--concurrency` | `1,8,64,256`, or what fits | How many requests start at once |
| `--price-per-hour` | None | What the GPU costs, to get the price of a million tokens |
| `--json` | | More details, with the usual names TTFT, TPOT, ITL and E2E |

Compare results only if the model and both lengths are the same.

## Settings

| Flag | Variable | Default |
|---|---|---|
| `--device` | `OLLM_DEVICE` | The first GPU, or else `cpu`. Others are `cuda:1` and so on |
| `--memory` | `OLLM_MEMORY` | `0.9`, the share of the GPU's memory to use |
| `--host` | `OLLM_HOST` | `127.0.0.1` |
| `--port` | `OLLM_PORT` | `8000` |
| `--api-key` | `OLLM_API_KEY` | None |
| `--served-model-name` | `OLLM_SERVED_MODEL_NAME` | The name with its version |

`ollm <command> --help` shows all flags, and `ollm info` shows your GPUs and where the models are.

Models come from Hugging Face, and are kept in the cache that its tools share. `HF_HOME` changes the
folder, and `HF_TOKEN` is for models that need a login.

**Faster with prompts:** oLLM uses cuBLASLt 13 if it is installed. The first token can come
sooner then, and writing is about as fast without it. It comes with the CUDA toolkit, and is not
included because it is about 800 MB.

## Libraries

oLLM is the command line and the server. The rest are libraries that you can use on their own:

| | |
|---|---|
| [`llm`](https://github.com/tensorai-co/llm) | Runs the models |
| [`nn`](https://github.com/tensorai-co/nn) | Does the math on GPUs and CPUs |
| [`tokenizer`](https://github.com/tensorai-co/tokenizer) | Turns text into tokens, and back |
| [`safetensors`](https://github.com/tensorai-co/safetensors) | Reads the files of a model |
| [`gguf`](https://github.com/tensorai-co/gguf) | The same for GGUF files |
| [`hf`](https://github.com/tensorai-co/hf) | Downloads the files |

To test a change, run `cargo test`. It uses a tiny model and needs no GPU.

## License

[MIT](LICENSE)
