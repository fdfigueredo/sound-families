"""What the models "hear" in each track, cached in escuta.json (incremental, resumable).

    uv run python escuta.py

Per track:
  styles     top Discogs styles (MAEST, 519 classes) averaged over two 30 s windows
  emb        MAEST embedding (768 numbers): a richer "sound fingerprint" than CLAP, used to learn
             the user's own styles from a few examples
  vocal      share of the signal that is voice, from the Demucs vocal stem (~<0.15 = instrumental)
  lang       language of the separated vocal (Whisper); only kept when confident, else "?"
  lyrics     a short snippet of what Whisper heard, for the user to check
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "escuta.json"
MAEST_ID = "mtg-upf/discogs-maest-30s-pw-129e-519l"
STYLE_WINDOWS = (0.35, 0.65)
VOICE_WINDOWS = (0.35, 0.65)
VOICE_MIN = 0.18      # vocal-stem share above this counts as "has voice"
LANG_MIN = 0.70       # Whisper language confidence needed to trust the language


class Ears:
    def __init__(self):
        import torch
        from demucs.pretrained import get_model
        from faster_whisper import WhisperModel
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.torch = torch
        self.fe = AutoFeatureExtractor.from_pretrained(MAEST_ID, trust_remote_code=True)
        self.maest = AutoModelForAudioClassification.from_pretrained(MAEST_ID, trust_remote_code=True).eval()
        self.labels = self.maest.config.id2label
        self.sep = get_model("htdemucs").eval()
        self.voc = self.sep.sources.index("vocals")
        self.whisper = WhisperModel("small", device="cpu", compute_type="int8")

    def style(self, path: str, length: float):
        probs, embs = [], []
        for pos in STYLE_WINDOWS:
            y, _ = librosa.load(path, sr=16000, mono=True, offset=max(0, length * pos - 15), duration=30)
            x = self.fe(y, sampling_rate=16000, return_tensors="pt")
            with self.torch.no_grad():
                out = self.maest(**x, output_hidden_states=True)
                probs.append(self.torch.sigmoid(out.logits)[0].numpy())
                h = out.hidden_states[-1][0]          # tokens x 768
                embs.append(h[:2].mean(0).numpy())    # CLS + distillation tokens, as AST pools them
        p = np.mean(probs, axis=0)
        top = np.argsort(-p)[:8]
        e = np.mean(embs, axis=0)
        return ([[self.labels[int(i)], round(float(p[i]), 3)] for i in top],
                [round(float(v), 5) for v in e / np.linalg.norm(e)])

    def voice(self, path: str, length: float):
        from demucs.apply import apply_model

        best = (0.0, None)
        for pos in VOICE_WINDOWS:
            y, _ = librosa.load(path, sr=self.sep.samplerate, mono=False, offset=max(0, length * pos - 6), duration=12)
            y = np.atleast_2d(y)
            if y.shape[0] == 1:
                y = np.vstack([y, y])
            mix = self.torch.tensor(y[:2], dtype=self.torch.float32)
            with self.torch.no_grad():
                v = apply_model(self.sep, mix[None], device="cpu", split=True, overlap=0.1, progress=False)[0][self.voc].numpy()
            ratio = float(np.sqrt((v ** 2).mean()) / (np.sqrt((y[:2] ** 2).mean()) + 1e-9))
            if ratio > best[0]:
                best = (ratio, v)
        ratio, v = best
        lang, conf, text = None, 0.0, ""
        if ratio >= VOICE_MIN and v is not None:
            v16 = librosa.resample(v.mean(0), orig_sr=self.sep.samplerate, target_sr=16000)
            segs, info = self.whisper.transcribe(v16, beam_size=1, condition_on_previous_text=False, vad_filter=True)
            text = " ".join(s.text.strip() for s in segs if s.avg_logprob > -1.0)[:100]
            lang, conf = info.language, float(info.language_probability)
        return {
            "vocal": round(ratio, 3),
            "lang": (lang if conf >= LANG_MIN else "?") if ratio >= VOICE_MIN else None,
            "lang_guess": lang, "lang_conf": round(conf, 2), "lyrics": text,
        }


def export_app() -> Path:
    """Compact copy for the web app: the Estilos tab scores the user's styles from this, live."""
    data = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {}
    slim = {
        tid: {
            "d": [[s.split("---")[1], p] for s, p in r["styles"][:6]],
            "v": r["vocal"], "l": r["lang"], "lg": r["lang_guess"], "lc": r["lang_conf"], "ly": r["lyrics"],
            "e": [round(x, 4) for x in r["emb"]],
        }
        for tid, r in data.items()
    }
    path = ROOT / "app" / "escuta.json"
    path.write_text(json.dumps(slim, ensure_ascii=False, separators=(",", ":")), "utf-8")
    return path


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tracks = json.loads((ROOT / "app" / "biblioteca.json").read_text("utf-8"))["tracks"]
    done = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {}
    todo = [t for t in tracks if t["id"] not in done]
    print(f"{len(tracks)} tracks · cached {len(done)} · to analyse {len(todo)}", flush=True)
    if not todo:
        print(f"-> {export_app()}")
        return
    ears = Ears()
    t0 = time.time()
    for n, t in enumerate(todo, 1):
        L = t["length"] or 200
        try:
            styles, emb = ears.style(t["path"], L)
            rec = {"styles": styles, "emb": emb, **ears.voice(t["path"], L)}
        except Exception as e:  # unreadable file: report and keep going
            print(f"  FAIL {t['path']}: {e}", flush=True)
            continue
        done[t["id"]] = rec
        OUT.write_text(json.dumps(done, ensure_ascii=False), "utf-8")  # resumable
        eta = (time.time() - t0) / n * (len(todo) - n) / 60
        voice = f"voz {rec['vocal']:.2f} {rec['lang'] or ''}" if rec["lang"] is not None else "instrumental"
        print(f"  [{n}/{len(todo)}] ~{eta:.0f} min left | {t['artist'][:20]} - {t['title'][:28]} | "
              f"{rec['styles'][0][0].split('---')[1]} | {voice}", flush=True)
    print(f"-> {export_app()}")


if __name__ == "__main__":
    main()
