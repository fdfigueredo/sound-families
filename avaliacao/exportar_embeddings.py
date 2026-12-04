"""Export the CLAP embeddings of the app's tracks for avaliar_familias.py.

Opens a temporary COPY of the Chroma store (opening a store can migrate it; the original stays
untouched) and writes ../avaliacao-detalhes/clap.npy + clap_ids.json (outside the repository).
Run with the project environment:  uv run python avaliacao/exportar_embeddings.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from comum import DATA, PRIVATE, load  # noqa: E402


def main():
    import chromadb
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(DATA / "chroma", Path(tmp) / "chroma")
        got = chromadb.PersistentClient(path=str(Path(tmp) / "chroma")).get_collection("tracks").get(
            include=["embeddings"])
        pos = {k: i for i, k in enumerate(got["ids"])}
        ids = [t["id"] for t in load("app/biblioteca.json")["tracks"] if t["id"] in pos]
        X = np.array([got["embeddings"][pos[k]] for k in ids])
    PRIVATE.mkdir(parents=True, exist_ok=True)
    np.save(PRIVATE / "clap.npy", X)
    (PRIVATE / "clap_ids.json").write_text(json.dumps(ids))
    print(f"{len(ids)} embeddings -> {PRIVATE}")


if __name__ == "__main__":
    main()
