"""Fetch the pinned WikiText-2 parquet files and build per-article token sequences."""
import hashlib
import random
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

HUB_ENDPOINT = "https://huggingface.co"
DATASET = "Salesforce/wikitext"
REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SPLITS = {
    "train": ("calibration", "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    "validation": ("validation", "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    "test": ("test", "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
}
TITLE = re.compile(r"^=\s+[^=].*?\s+=$")


def fetch(root, endpoint):
    root.mkdir(parents=True, exist_ok=True)
    for split, (_, expected) in SPLITS.items():
        name = f"{split}-00000-of-00001.parquet"
        dest = root / name
        if not dest.exists():
            url = f"{endpoint}/datasets/{DATASET}/resolve/{REVISION}/wikitext-2-raw-v1/{name}"
            with urlopen(url, timeout=90) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != expected:
                raise ValueError(f"Dataset checksum mismatch: {url}")
            with NamedTemporaryFile(dir=root, delete=False) as handle:
                partial = Path(handle.name)
                try:
                    handle.write(body)
                    handle.close()
                    partial.replace(dest)
                finally:
                    partial.unlink(missing_ok=True)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Dataset checksum mismatch: {dest}")
        print(f"Verified {dest}", flush=True)


def articles(root, split):
    from pyarrow.parquet import read_table

    path = root / f"{split}-00000-of-00001.parquet"
    rows = read_table(path, columns=["text"])["text"].to_pylist()
    article = []
    for row in rows:
        if TITLE.fullmatch(row.strip()) and article:
            yield "".join(article)
            article = []
        if article or row.strip():
            article.append(row)
    if article:
        yield "".join(article)


def samples(root, tokenizer, counts, length, seed):
    selected = {}
    seen = set()
    for source, (split, _) in SPLITS.items():
        texts = list(articles(root, source))
        random.Random(f"{seed}/{source}").shuffle(texts)
        rows = []
        for article in texts:
            digest = hashlib.sha256(article.encode()).hexdigest()
            if digest in seen:
                continue
            ids = tokenizer.encode(article, add_special_tokens=False, verbose=False)
            if len(ids) < length:
                continue
            rows.append({"article_sha256": digest, "ids": ids[:length]})
            seen.add(digest)
            if len(rows) == counts[split]:
                break
        if len(rows) != counts[split]:
            raise ValueError(f"{split} has only {len(rows)} eligible articles; reduce its requested count")
        selected[split] = rows
    return selected
