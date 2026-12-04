"""The one helper every *_patch.py uses: exact text replacements in a COPY of Chandana's files (build context).
Every replacement must match exactly once, or the build stops - if her code changes, nothing is applied silently."""
import sys


def patch(path, edits):
    """Apply [(old, new), ...] to the file at path, in order; each old must occur exactly once when its turn comes
    (or exactly `count` times for an edit given as (old, new, count))."""
    text = path.read_text(encoding="utf-8")
    for old, new, *count in edits:
        n, want = text.count(old), (count[0] if count else 1)
        if n != want:
            sys.exit(f"PATCH FAILED {path.name}: expected {want} match(es), found {n}:\n{old}")
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")
    print(f"patched {path} ({len(edits)} edits)")
