"""Step 5: back up master.db and create the "Famílias", "Momentos do Set", "Estilos" and "Sets" folders.

    uv run python escrever_playlists.py            # dry run: shows what would be created
    uv run python escrever_playlists.py --write    # backs up, then writes (rekordbox must be closed)
    uv run python escrever_playlists.py --write --replace   # recreate folders that already exist

Reads clusters.json + names.json produced by `familias.py cluster`. clusters.json already holds
one entry per song (duplicates in the collection were merged there). "Estilos" uses the same styles
as the app (estilos_modelo.py); "Sets" holds the set currently in the app's set builder, in its order.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

from pyrekordbox import Rekordbox6Database
from pyrekordbox.utils import get_rekordbox_pid

from estilos_modelo import styles_of
from ordem import order

ROOT = Path(__file__).parent


def backup(db_dir: Path) -> Path:
    dest = ROOT / "backups" / datetime.now().strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True)
    for name in ("master.db", "master.db-wal", "master.db-shm", "masterPlaylists6.xml"):
        src = db_dir / name
        if src.exists():
            shutil.copy2(src, dest / name)
    if (dest / "master.db").stat().st_size != (db_dir / "master.db").stat().st_size:
        sys.exit(f"Backup size mismatch in {dest}; aborting without writing.")
    return dest


def plan() -> dict[str, dict[str, list[tuple]]]:
    """{folder: {playlist name: [(track, transition cost, cost parts)] in mix order}}"""
    data = json.loads((ROOT / "clusters.json").read_text("utf-8"))
    names = json.loads((ROOT / "names.json").read_text("utf-8"))
    tracks = data["tracks"]

    # Every playlist is ordered so each next track mixes into the previous one (see ordem.py).
    families = {names[str(c)]: order([t for t in tracks if t["cluster"] == c], rising=False)
                for c in sorted({t["cluster"] for t in tracks})}
    moments = {name: order([t for t in tracks if t["phase"] == p], rising=True)
               for p, name in enumerate(data["phases"])}
    style_map = styles_of(tracks)
    taxonomy = json.loads((ROOT / "estilos.json").read_text("utf-8"))["taxonomy"]
    styles = {s: order(members, rising=False) for s in taxonomy
              if (members := [t for t in tracks if s in style_map.get(t["id"], [])])}

    # The app's current set, exactly as built there (no re-ordering).
    state = json.loads((ROOT / "app_state.json").read_text("utf-8"))["data"]
    by_id = {t["id"]: t for t in tracks}
    by_id.update({c: t for t in tracks for c in t.get("copies", [])})
    set_ids = state.get("set") or []
    named = next((v["name"] for v in state.get("setVersions", []) if v["ids"] == set_ids), "Set atual")
    sets = {named.split(" (")[0][:60]: [(by_id[i], None, None) for i in set_ids if i in by_id]}
    return {"Famílias": families, "Momentos do Set": moments, "Estilos": styles, "Sets": sets}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--replace", action="store_true")
    args = ap.parse_args()

    folders = plan()
    for folder, playlists in folders.items():
        print(folder)
        for name, members in playlists.items():
            print(f"  {name:<45} {len(members):>3} tracks")
    if not args.write:
        print("\nDry run. Nothing written. Use --write to apply.")
        return

    if get_rekordbox_pid():
        sys.exit("rekordbox is running. Close it completely and run again.")

    db = Rekordbox6Database()
    existing = [p for p in db.get_playlist()
                if p.Name in folders and p.Attribute == 1 and p.ParentID == "root"]
    if existing and not args.replace:
        sys.exit(f"Folder(s) {[p.Name for p in existing]} already exist. Use --replace to recreate them.")

    dest = backup(Path(db.db_directory))
    print(f"Backup: {dest}")

    # Songs removed from rekordbox since the last analysis are skipped (run atualizar.bat to refresh).
    live = {str(c.ID) for c in db.get_content()}
    gone = {t["id"]: f'{t.get("artist", "")} - {t.get("title", "")}'
            for playlists in folders.values() for members in playlists.values()
            for t, _, _ in members if t["id"] not in live}
    for title in sorted(set(gone.values())):
        print(f"Skipped (no longer in rekordbox): {title}")

    try:
        for p in existing:
            db.delete_playlist(p)
        for folder_name, playlists in folders.items():
            folder = db.create_playlist_folder(folder_name)
            for name, members in playlists.items():
                pl = db.create_playlist(name, parent=folder)
                for t, _, _ in members:
                    if t["id"] not in gone:
                        db.add_to_playlist(pl, t["id"])
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
    print(f"Created {list(folders)}. Open rekordbox to check.")


if __name__ == "__main__":
    main()
