import csv
import urllib.request
import zipfile
import re
from pathlib import Path

MAESTRO_URL = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip"
MAESTRO_DIR_NAME = "maestro-v3.0.0"

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"


## Dossier des sorties (images, MIDI) : data/sorties/<parties...>, créé au besoin
## ex. output_dir("donnees"), output_dir("gru_l256_c2_s0_t6", "fenetre_031")
def output_dir(*parties):
    d = DATA_DIR.joinpath("sorties", *map(str, parties))
    d.mkdir(parents=True, exist_ok=True)
    return d


def download_maestro(data_dir = "data"):
    data_dir = Path(data_dir)
    maestro_dir = data_dir / MAESTRO_DIR_NAME
    if maestro_dir.exists():
        print(f"Maestro dataset already exists at {maestro_dir}. Skipping download.")
        return maestro_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "maestro-v3.0.0-midi.zip"
    print("Downloading Maestro dataset")
    urllib.request.urlretrieve(MAESTRO_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    zip_path.unlink()  # Remove the zip file after extraction
    print(f"Maestro dataset downloaded and extracted to {maestro_dir}.")
    return maestro_dir

def load_metadata(maestro_dir):
    csv_path = Path(maestro_dir) / "maestro-v3.0.0.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["duration"] = float(r["duration"])
    return rows

def split_rows(rows, split):
    return [r for r in rows if r["split"] == split] 


## Certaines pièce ont le mm nom mais sont écrites différements, comme celle de Haydn
def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

def piece_key(r):
    return (normalize(r["canonical_composer"]), normalize(r["canonical_title"]))

def check_split_overlap(rows):
    pieces = {}
    for split in ("train", "validation", "test"):
        pieces[split] = {piece_key(r)
                         for r in split_rows(rows, split)}
    return {
        "train & validation": pieces["train"] & pieces["validation"],
        "train & test":       pieces["train"] & pieces["test"],  
        "validation & test":  pieces["validation"] & pieces["test"], 
    }


## On retire les pieces qui sont dans plusieurs split
def clean_splits(rows):
    test = split_rows(rows, "test")
    test_keys = {piece_key(r) for r in test}

    validation = [r for r in split_rows(rows, "validation")
                  if piece_key(r) not in test_keys]                      
    val_keys = {piece_key(r) for r in validation}

    train = [r for r in split_rows(rows, "train")
             if piece_key(r) not in test_keys and piece_key(r) not in val_keys]

    return {"train": train, "validation": validation, "test": test}

