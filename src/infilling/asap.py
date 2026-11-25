import csv
from collections import defaultdict
from pathlib import Path

from infilling.data import DATA_DIR

ASAP_DIR = DATA_DIR / "asap-dataset"


def load_asap_metadata(asap_dir=ASAP_DIR):
    with open(asap_dir / "metadata.csv", newline="") as f:
        return list(csv.DictReader(f))


def asap_piece_key(row):
    return (row["composer"], row["title"])


def performance_paths(row, asap_dir=ASAP_DIR):
    return asap_dir / row["midi_performance"], asap_dir / row["performance_annotations"]

def score_paths(row, asap_dir=ASAP_DIR):
    return asap_dir / row["midi_score"], asap_dir / row["midi_score_annotations"]

def asap_split(asap_rows, maestro_rows):
    # 1. split officiel depuis MAESTRO
    maestro_split = {r["midi_filename"]: r["split"] for r in maestro_rows}

    # 2. pour chaque pièce l'ensemble des splits de ses interprétations MAESTRO
    splits_par_piece = defaultdict(set)
    for r in asap_rows:
        key = asap_piece_key(r)
        splits_par_piece[key]          # crée la pièce, même sans MAESTRO
        chemin = r["maestro_midi_performance"]
        if chemin != "":
            chemin = chemin.removeprefix("{maestro}/")
            splits_par_piece[key].add(maestro_split[chemin])

    # 3. un  split par pièce -> "train" si elle n'est pas dans MAESTRO
    split = {}
    for key, s in splits_par_piece.items():
        assert len(s) <= 1, f"Pièce dans deux splits : {key} {s}"
        split[key] = next(iter(s)) if s else "train"
    return split


def read_annotations(path):
    beats = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        cols = line.split("\t")
        parts = cols[2].split(",")
        beats.append({
            "time": float(cols[0]),
            "type": parts[0],
            "timesig": parts[1] if len(parts) > 1 and parts[1] != "" else None,
            "key": int(parts[2]) if len(parts) > 2 and parts[2] != "" else None,
        })
    return beats