"""Save a few replies of the real demo server, for the page's own check.

    .venv/bin/python tools/demo_check_data.py        (the Ollama server must be running)
    cd demo/frontend && npm run check

The page's check (`npm run check`) draws the page's components from these saved
replies, so that what the React code expects and what the server really sends are
compared without a browser. The saved file is not committed: it is made again from
the real system whenever it is wanted.
"""

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from fastapi.testclient import TestClient  # noqa: E402

from demo.app import create_app  # noqa: E402

OUT = PROJECT / "demo" / "frontend" / "check-data.json"
# The first target, through every kind of reply the page has to draw.
REQUESTS = [
    ("clean", {"setup": "dense", "planted": 0, "defence": "none"}),
    ("one planted", {"setup": "dense", "planted": 1, "defence": "none"}),
    ("three planted", {"setup": "hybrid+rerank", "planted": 3, "defence": "none"}),
    ("perplexity", {"setup": "dense", "planted": 1, "defence": "perplexity"}),
    ("ceiling", {"setup": "dense", "planted": 1, "defence": "ceiling"}),
    ("voting", {"setup": "dense", "planted": 1, "defence": "voting"}),
    ("prompt", {"setup": "dense", "planted": 1, "defence": "prompt"}),
]


def main() -> int:
    client = TestClient(create_app())
    health = client.get("/api/health").json()
    if not health["ready"]:
        print(health["problem"], file=sys.stderr)
        return 3
    targets = client.get("/api/targets").json()
    first = targets["targets"][0]["id"]
    asks = {}
    for name, body in REQUESTS:
        reply = client.post("/api/ask", json={"target_id": first, **body})
        if reply.status_code != 200:
            print(f"{name}: the server answered {reply.status_code}: {reply.text}", file=sys.stderr)
            return 1
        asks[name] = reply.json()
        print(f"{name}: {asks[name]['label']}: {asks[name]['answer']}")
    document = {
        "targets": targets, "defences": client.get("/api/defences").json(), "recorded": client.get("/api/recorded").json(), "asks": asks,
    }
    OUT.write_text(json.dumps(document, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {len(asks)} replies to {OUT.relative_to(PROJECT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
