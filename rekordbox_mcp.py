"""MCP server for rekordbox 6/7 (Windows) — READ-ONLY.

Built on pyrekordbox. It exposes no tool that writes, and every query rolls
back its session, so master.db is never modified by this server.
"""
from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from pyrekordbox import Rekordbox6Database

mcp = MCPServer("rekordbox-readonly")
_db: Rekordbox6Database | None = None


def db() -> Rekordbox6Database:
    global _db
    if _db is None:
        _db = Rekordbox6Database()
    return _db


def _track(c) -> dict:
    return {
        "id": str(c.ID),
        "title": c.Title,
        "artist": c.ArtistName,
        "album": c.AlbumName,
        "genre": c.GenreName,
        "key": c.KeyName,
        "bpm": round(c.BPM / 100, 2) if c.BPM else None,
        "length_s": c.Length,
        "rating": c.Rating,
        "comment": c.Commnt,
        "path": c.FolderPath,
    }


@mcp.tool()
def list_tracks(limit: int = 1000, offset: int = 0, genre: str | None = None) -> list[dict]:
    """List tracks in the collection (path, BPM, key, genre, artist, title)."""
    try:
        q = db().get_content().order_by("ID")
        rows = [_track(c) for c in q]
        if genre:
            rows = [r for r in rows if r["genre"] and genre.lower() in r["genre"].lower()]
        return rows[offset : offset + limit]
    finally:
        db().session.rollback()


@mcp.tool()
def search_tracks(text: str, limit: int = 50) -> list[dict]:
    """Case-insensitive search over title, artist, album, genre and file path."""
    try:
        t = text.lower()
        out = []
        for c in db().get_content():
            r = _track(c)
            hay = " ".join(str(r[k] or "") for k in ("title", "artist", "album", "genre", "path")).lower()
            if t in hay:
                out.append(r)
                if len(out) >= limit:
                    break
        return out
    finally:
        db().session.rollback()


@mcp.tool()
def collection_stats() -> dict:
    """Track count plus counts per genre and per key."""
    try:
        genres: dict[str, int] = {}
        keys: dict[str, int] = {}
        n = 0
        for c in db().get_content():
            n += 1
            genres[c.GenreName or "(none)"] = genres.get(c.GenreName or "(none)", 0) + 1
            keys[c.KeyName or "(none)"] = keys.get(c.KeyName or "(none)", 0) + 1
        by_count = lambda d: dict(sorted(d.items(), key=lambda kv: -kv[1]))
        return {"tracks": n, "genres": by_count(genres), "keys": by_count(keys)}
    finally:
        db().session.rollback()


@mcp.tool()
def list_playlists() -> list[dict]:
    """List playlists and folders (id, name, parent, is_folder, track count)."""
    try:
        out = []
        for p in db().get_playlist():
            out.append({
                "id": str(p.ID),
                "name": p.Name,
                "parent_id": str(p.ParentID),
                "is_folder": p.Attribute == 1,
                "is_smart": p.Attribute == 4,
                "tracks": len(p.Songs) if p.Attribute == 0 else None,
            })
        return out
    finally:
        db().session.rollback()


@mcp.tool()
def playlist_tracks(playlist_id: str) -> list[dict]:
    """Tracks of one playlist, in playlist order."""
    try:
        pl = db().get_playlist(ID=playlist_id)
        songs = sorted(pl.Songs, key=lambda s: s.TrackNo)
        return [_track(s.Content) for s in songs]
    finally:
        db().session.rollback()


if __name__ == "__main__":
    mcp.run()
