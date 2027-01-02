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
> oLLM is new, and changes often. The [roadmap](docs/TODO.md) shows what comes next.

## Highlights

- **201 models, each in up to three sizes.** Pick one by its name, such as `qwen3.5:4b`. The results of
  each model were compared with Transformers.
- **Two commands.** `ollm add` downloads a model, and `ollm run` starts a chat.
- **An API you know.** `ollm serve` works with the OpenAI libraries and with Codex, with streaming
  and reasoning.
- **Tools, pictures and schemas.** Models can call your functions, look at pictures, and answer
  with JSON that always follows your schema. No flags are needed.
- **Manage it from anywhere.** Download, load and delete models through the API, over HTTPS, with
  keys that may only do what you allow.
- **Larger than one GPU.** A model that does not fit on one GPU is spread over several by itself.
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
ollm rm qwen3.5:4b            # Delete one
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
the publisher has none. If a publisher's page needs a login, all versions come from an open copy, so
every model works without an account.

Every version stands for the same exact files on every computer. `ollm list --json` shows
where they come from.

The list is fixed, and only names from it work. All of them are instruct models from publishers of
open models, which were trained to follow instructions and to chat. New ones are added in
[`llm`](https://github.com/tensorai-co/llm), after a comparison with Transformers.

### What a model can do

```sh
ollm list --capability tools   # Can call functions
ollm list --capability image   # Can read pictures
ollm info qwen3.5:4b           # All about one model
```

| Name | | Models |
|---|---|---|
| `tools` | Asks your app to call a function, and reads the result | 142 |
| `reasoning` | Thinks before it answers | 107 |
| `structured_outputs` | Answers with JSON that follows a schema | All |
| `image` | Reads pictures | 24 |

If a request needs something that the model cannot do, you get an error that says so, and how to
find a model that can.

## Chat

```sh
ollm run qwen3.5:4b                               # Chat
ollm run gemma4:e4b "Why is the sky blue?"        # Ask once
cat main.rs | ollm run gpt-oss:20b "Explain this" # Ask about a file
ollm run smollm3:3b "Write a poem" > poem.txt     # Save the answer
ollm run ministral3:3b "What is this?" --image cat.jpg
ollm run qwen3.5:4b "Three cities in Italy" --schema cities.json
```

In a chat, `Ctrl-C` stops an answer, `/clear` starts again, and `/bye` ends it.

## Serve

```sh
ollm serve gpt-oss:20b   # Requests can use this model
ollm serve               # Requests can use every model you have downloaded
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
| `POST /v1/responses` | The same in OpenAI's newer form, which Codex needs |
| `GET /v1/models` | The models that requests can use, and what they can do |
| `GET /health` | `200` when it is ready, or else `503` |

- **Reasoning** comes apart from the answer, in `reasoning_content` or as an item of its own.
- **Nothing is stored.** Each request has the whole chat, so `previous_response_id` is an error.
- **Settings that oLLM does not support** give an error. They are never ignored.
- **One model is on the GPU at a time.** Without a name, `ollm serve` loads the one that a request
  names, after the running answers are done. Requests for other models wait in order.
- **Other computers** can connect if you add `--host 0.0.0.0`. Then use [API keys](#api-keys) and
  [HTTPS](#https), too.

### Manage it from anywhere

These paths are oLLM's own. They look like OpenAI's, and any HTTP client can call them:

| Address | Like | Scope |
|---|---|---|
| `POST /v1/models` | `ollm add` | `models:write` |
| `DELETE /v1/models/{model}` | `ollm rm`. It also stops a download | `models:write` |
| `POST /v1/models/{model}/load` | Puts a model on the GPU, instead of the one that is there | `models:write` |
| `POST /v1/models/{model}/unload` | Frees the GPU | `models:write` |
| `GET /v1/models?include_available=true` | `ollm list` | `models:read` |
| `GET /v1/models/{model}` | `ollm info MODEL` | `models:read` |
| `GET /v1/server` | `ollm info` | `server:read` |
| `GET /version` | `ollm --version` | Any key |

```sh
curl http://localhost:8000/v1/models -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5:4b@q4_k_m"}'

curl http://localhost:8000/v1/models/qwen3.5:4b@q4_k_m
```

```json
{
  "id": "qwen3.5:4b@q4_k_m", "object": "model", "owned_by": "Alibaba",
  "status": "downloading", "progress": 42, "error": null,
  "bytes": 3416507232, "downloaded_bytes": 1434933037, "memory_bytes": 4512882387
}
```

The status is `available`, `queued`, `downloading`, `failed`, `downloaded`, `loading` or `loaded`.
Downloads and loading go on if you disconnect. A model on the GPU has to be unloaded before you can
delete it.

### API keys

A key has scopes, which say what it may do:

| Scope | Allows |
|---|---|
| `models:use` | Chat and responses, and seeing the models that requests can use |
| `models:read` | All models of the list, with their status and progress |
| `models:write` | Download, delete, load and unload. Includes `models:read` |
| `server:read` | The version, the GPU and the disk |
| `all` | Everything |

```sh
ollm key add my-app                                     # Can only use models
ollm key add deploy --scopes models:write --expires 90d
ollm key list
ollm key rm my-app                                      # Works at once, without a restart
```

`ollm key add` shows the key once, and only its hash is saved. The key in `OLLM_API_KEY` has all
scopes, so keep it for yourself and give each app its own.

| Server | Use models | Manage |
|---|---|---|
| No key, only for this computer | Open, but not for websites | Open, but not for websites |
| No key, with `--host 0.0.0.0` | Open | Off |
| With a key | `models:use` | The scopes above |

### HTTPS

```sh
ollm serve --host 0.0.0.0 --tls-cert cert.pem --tls-key key.pem
```

New certificates are used within a minute, without a restart. To try it at home,
[`mkcert`](https://github.com/FiloSottile/mkcert) makes a certificate that your own computers
trust. On the internet, a proxy such as [Caddy](https://caddyserver.com) also gets the certificates
for you.

### Tools

Describe a function, and the model says when to call it. Your app runs it:

```python
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
reply = client.chat.completions.create(
    model="gpt-oss:20b",
    messages=[{"role": "user", "content": "What is the weather in Paris?"}],
    tools=tools,
)
print(reply.choices[0].message.tool_calls)
```

`tool_choice` can demand a call, and with `"strict": True` the arguments always follow the schema.

### Answers that follow a schema

```python
from pydantic import BaseModel

class Invoice(BaseModel):
    number: int
    amount: float

reply = client.chat.completions.parse(
    model="gpt-oss:20b",
    messages=[{"role": "user", "content": "Read this invoice. Invoice 4711: 83 euros"}],
    response_format=Invoice,
)
print(reply.choices[0].message.parsed)
```

The model can only write what fits, so the JSON is always valid, unless `max_tokens` cuts it off.
Small models sometimes think for a long time first. If a model allows it, `reasoning_effort="none"`
turns this off.
A schema with something that oLLM does not know is an error.

### Pictures

```python
import base64

picture = base64.b64encode(open("cat.jpg", "rb").read()).decode()
reply = client.chat.completions.create(
    model="qwen3.5:4b",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{picture}"}},
        {"type": "text", "text": "What is this?"},
    ]}],
)
```

JPEG, PNG, WebP and GIF files work, with up to 50 MB. The picture has to be in the request. oLLM
does not fetch other addresses, because a stranger could use that to reach your network.

### Codex

Start a model that can use tools, and put this into `~/.codex/config.toml`:

```toml
model = "qwen3.5:4b"
model_provider = "ollm"
web_search = "disabled"

[model_providers.ollm]
name = "oLLM"
base_url = "http://localhost:8000/v1"
```

Larger models are much better at this. oLLM cannot search the web, so Codex should not offer it.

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
| `--price-per-hour` | None | What all GPUs in use cost together, to get the price of a million tokens |
| `--json` | | More details, with the usual names TTFT, TPOT, ITL and E2E |

Compare results only if the model and both lengths are the same.

## Settings

| Flag | Variable | Default |
|---|---|---|
| `--device` | `OLLM_DEVICE` | The first GPU, and more if a model needs them, or else `cpu`. To choose, use `cuda:1`, or `cuda:0,cuda:1` for several |
| `--memory` | `OLLM_MEMORY` | `0.9`, the share of each GPU's memory to use |
| `--host` | `OLLM_HOST` | `127.0.0.1` |
| `--port` | `OLLM_PORT` | `8000` |
| `--api-key` | `OLLM_API_KEY` | None. It may do everything |
| `--api-key-file` | `OLLM_API_KEY_FILE` | `~/.ollm/keys.json`, the keys of `ollm key` |
| `--tls-cert`, `--tls-key` | `OLLM_TLS_CERT`, `OLLM_TLS_KEY` | None, so it speaks HTTP |
| `--served-model-name` | `OLLM_SERVED_MODEL_NAME` | The name with its version |
| | `OLLM_MODELS` | `~/.ollm/models`, the folder of the models |

`ollm <command> --help` shows all flags, and `ollm info` shows your GPUs and where the models are.

Models come from Hugging Face. If its tools have already downloaded one into their own folder, oLLM
uses it from there, and never deletes it.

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

To test a change, run `cargo test`. It uses tiny models and needs no GPU.

## License

[Apache 2.0](LICENSE)
