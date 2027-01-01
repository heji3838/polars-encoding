"""Write THIRD_PARTY_LICENSES.txt, the licenses of the Rust code inside the wheels.

Run it again after changing Cargo.lock. With `--check`, only tell whether it is current.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "THIRD_PARTY_LICENSES.txt"

# Where a crate offers a choice, MIT is used
FILES = {
    "encoding_rs": ["COPYRIGHT", "LICENSE-MIT", "LICENSE-WHATWG"],
    "zlib-rs": ["LICENSE"],
}
STD = (
    "Rust standard library",
    "MIT OR Apache-2.0",
    "https://github.com/rust-lang/rust",
)


def linked_crates() -> list[dict]:
    """Return the crates that end up in the wheels, for any platform."""
    command = ["cargo", "metadata", "--format-version", "1", "--locked"]
    out = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    data = json.loads(out.stdout)
    packages = {p["id"]: p for p in data["packages"]}
    nodes = {n["id"]: n for n in data["resolve"]["nodes"]}
    root = data["resolve"]["root"]
    found, todo = set(), [root]
    while todo:
        crate = todo.pop()
        kinds = {k for t in packages[crate]["targets"] for k in t["kind"]}
        if crate in found or "proc-macro" in kinds:  # those run only in the compiler
            continue
        found.add(crate)
        for dep in nodes[crate]["deps"]:
            if any(k["kind"] is None for k in dep["dep_kinds"]):
                todo.append(dep["pkg"])
    return sorted((packages[c] for c in found - {root}), key=lambda p: p["name"])


def text() -> str:
    crates = linked_crates()
    parts = ["The wheels of polars-encoding contain the following software.\n"]
    mit = ""
    for p in crates:
        folder = Path(p["manifest_path"]).parent
        files = FILES.get(p["name"], ["LICENSE-MIT"])
        texts = [(folder / f).read_text("utf-8").strip() for f in files]
        if p["name"] == "once_cell":
            mit = texts[0]
        title = f"{p['name']} {p['version']} ({p['license']})\n{p['repository']}"
        parts.append("\n\n".join([title, *texts]) + "\n")
    permission = mit[mit.index("Permission is hereby granted") :]
    parts.append(
        f"{STD[0]} ({STD[1]})\n{STD[2]}\n\n"
        f"Copyright (c) The Rust Project Contributors\n\n{permission}\n"
    )
    return f"\n{'=' * 80}\n\n".join(parts)


if __name__ == "__main__":
    new = text()
    if "--check" not in sys.argv:
        OUTPUT.write_text(new, "utf-8", newline="\n")
    elif not OUTPUT.exists() or OUTPUT.read_text("utf-8") != new:
        sys.exit(f"{OUTPUT.name} is out of date: run tools/third_party_licenses.py")
