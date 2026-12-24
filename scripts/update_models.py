#!/usr/bin/env python3
"""Refresh crates/pi-ai/data/models.json from the published @earendil-works/pi-ai npm package.

Only models served over an API that rusty-pi implements are kept, and only the fields it reads.
"""
import io
import json
import pathlib
import tarfile
import urllib.request

REGISTRY = "https://registry.npmjs.org/@earendil-works/pi-ai/latest"
APIS = {"anthropic-messages", "openai-completions", "openai-responses", "google-generative-ai"}
# These need a login flow or gateway-specific auth that rusty-pi does not have.
SKIPPED_PROVIDERS = {"github-copilot", "cloudflare-ai-gateway", "azure"}
FIELDS = [
    "id", "name", "api", "provider", "baseUrl", "reasoning", "input", "cost",
    "contextWindow", "maxTokens", "thinkingLevelMap", "compat", "headers",
]


def main() -> None:
    meta = json.load(urllib.request.urlopen(REGISTRY))
    archive = urllib.request.urlopen(meta["dist"]["tarball"]).read()
    models = []
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if "/dist/providers/data/" not in member.name or not member.name.endswith(".json"):
                continue
            for api, group in json.load(tar.extractfile(member)).items():
                if api not in APIS:
                    continue
                for model in group.values():
                    if model.get("type") == "chat" and model["provider"] not in SKIPPED_PROVIDERS:
                        models.append({key: model[key] for key in FIELDS if key in model})
    models.sort(key=lambda m: (m["provider"], m["id"]))
    target = pathlib.Path(__file__).parent.parent / "crates/pi-ai/data/models.json"
    lines = ",\n".join(json.dumps(m, separators=(",", ":"), ensure_ascii=False) for m in models)
    target.write_text(f"[\n{lines}\n]\n", encoding="utf-8")
    print(f"{len(models)} models from pi-ai {meta['version']}")


if __name__ == "__main__":
    main()
