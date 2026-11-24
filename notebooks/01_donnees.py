#%%
from pathlib import Path
import pretty_midi
from infilling.data import load_metadata, split_rows, check_split_overlap, DATA_DIR

print ("Actuall folder: ", Path().absolute())
maestro_dir = DATA_DIR / "maestro-v3.0.0"
rows = load_metadata(maestro_dir)
print(len(rows), "rows loaded from metadata")
print(rows[0])


#%% How many rows in each split, and how many hours of music?
for split in ("train", "validation", "test"):
    sub = split_rows(rows, split)
    heures = sum(r["duration"] for r in sub) / 3600
    print(f"{split:<11} {len(sub):>5} interprétations {heures:6.1f} heures")


#%% Pieces that appear in more than one split
for nom, communs in check_split_overlap(rows).items():
    print(nom, ":", len(communs))
    for piece in list(communs)[:3]:
        print("  ", piece)


#%% Open a MIDI file
r = split_rows(rows, "test")[0]
print(r["canonical_composer"], "|", r["canonical_title"])
pm = pretty_midi.PrettyMIDI(str(maestro_dir / r["midi_filename"]))

print("instruments :", len(pm.instruments))
piano = pm.instruments[0]
print("notes       :", len(piano.notes))
print("durée (s)   :", round(pm.get_end_time(), 1))
for n in piano.notes[:5]:
    print(n)
hauteurs = [n.pitch for n in piano.notes]
print("hauteur min / max :", min(hauteurs), max(hauteurs))
print("tempo     :", pm.get_tempo_changes())
print("chiffrage :", pm.time_signature_changes)


# %%  Clean split
from infilling.data import clean_splits

splits = clean_splits(rows)
for name, sub in splits.items():
    heures = sum(r["duration"] for r in sub) / 3600
    print(f"{name:<11} {len(sub):>5} interprétations  {heures:6.1f} h")

propres = [dict(r, split=name) for name, sub in splits.items() for r in sub]
for nom, communs in check_split_overlap(propres).items():
    print(nom, ":", len(communs))

    
# %%
