"""The same versions everywhere: every requirement and the embedding model are pinned. Reads files only, so it needs no torch."""

import os, re
from conftest import ROOT

read = lambda f: open(os.path.join(ROOT, f), encoding="utf-8").read()
name = lambda s: re.sub(r"[-_.]+", "-", re.match(r"[A-Za-z0-9_.-]+", s).group()).lower()
lines = lambda f: [x.strip() for x in read(f).splitlines() if x.strip() and not x.startswith(("#", "-r"))]


def test_every_requirement_has_one_exact_version_in_the_lock_file():
    lock = lines("requirements.lock")
    assert all(re.match(r"[A-Za-z0-9_.-]+==[^ ]+( ; .+)?$", x) for x in lock)
    pinned = [name(x) for x in lock]
    assert len(pinned) == len(set(pinned))
    assert "-r requirements-test.txt" in read("requirements.txt")
    wanted = {
        name(x)
        for f in ("requirements.txt", "requirements-test.txt", os.path.join("real_data", "requirements.txt"))
        for x in lines(f)
    }
    assert wanted <= set(pinned) and {"torch", "sentence-transformers"}.isdisjoint(
        map(name, lines("requirements-test.txt"))
    )


def test_embedding_model_is_pinned_to_a_commit():
    s = read(os.path.join("src", "core", "embed.py"))
    assert re.search(r'^REVISION = "[0-9a-f]{40}"', s, re.M) and "SentenceTransformer(MODEL, revision=REVISION)" in s
