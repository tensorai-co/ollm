"""Writes models.json: the size, the memory and the date of every model in `llm::MODELS`.

    python scripts/models.py ../llm

`../llm` is a copy of https://github.com/tensorai-co/llm. Run this after a model was added there.
"""

import json
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SITE = "https://huggingface.co"


def get(path):
    request = urllib.request.Request(SITE + path, headers={"User-Agent": "ollm-models"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def dates(llm):
    """When the page of each model appeared, from the lists of publishers."""
    found = {}
    for file in (llm / "docs/publishers").glob("*.yaml"):
        entries = re.findall(r"^    page: (\S+)$\n^    added: (\S+)$", file.read_text(), re.M)
        found |= {page.lower(): date for page, date in entries}
    return found


def describe(address):
    name, version = re.fullmatch(SITE + r"/([^/]+/[^/]+)/tree/(\w{40})", address).groups()
    tree = get(f"/api/models/{name}/tree/{version}?recursive=true&limit=1000")
    sizes = {file["path"]: file["size"] for file in tree if file["type"] == "file"}
    weights = {"model.safetensors"}
    if not weights <= sizes.keys():
        index = get(f"/{name}/resolve/{version}/model.safetensors.index.json")
        weights = set(index["weight_map"].values())
    download = sum(sizes[file] for file in weights)
    page = get(f"/api/models/{name}/revision/{version}")
    # `llm` calculates in BF16, so weights in F32 need half of their size.
    halved = 2 * page["safetensors"]["parameters"].get("F32", 0)
    date = DATES.get(name.lower()) or page["createdAt"][:10]
    return {"model": address, "download": download, "memory": download - halved, "added": date}


if __name__ == "__main__":
    llm = Path(sys.argv[1])
    DATES = dates(llm)
    code = "".join(file.read_text() for file in sorted(llm.glob("src/models/*/mod.rs")))
    addresses = re.findall(rf'"({SITE}/[^"]+/tree/\w{{40}})"', code)
    with ThreadPoolExecutor(8) as pool:
        models = list(pool.map(describe, addresses))
    models.sort(key=lambda model: (model["added"], model["model"]), reverse=True)
    lines = ",\n".join("  " + json.dumps(model) for model in models)
    (Path(__file__).parent.parent / "models.json").write_text(f"[\n{lines}\n]\n")
    print(len(models), "models")
