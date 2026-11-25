# %%
from collections import Counter
from infilling.data import DATA_DIR, load_metadata
from infilling.asap import load_asap_metadata, asap_split, performance_paths, read_annotations

asap_rows = load_asap_metadata()
maestro_rows = load_metadata(DATA_DIR / "maestro-v3.0.0")
split = asap_split(asap_rows, maestro_rows)
print(len(asap_rows), len(split), Counter(split.values()))

# %%
midi_path, ann_path = performance_paths(asap_rows[0])
beats = read_annotations(ann_path)
print(midi_path.name, len(beats), Counter(b["type"] for b in beats))
print(beats[:5])

# %%
total = Counter()
for r in asap_rows:
    total.update(b["type"] for b in read_annotations(performance_paths(r)[1]))
print(total, sum(total.values()))