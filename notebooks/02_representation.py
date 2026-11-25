# %%
from collections import Counter
from infilling.data import DATA_DIR, load_metadata
from infilling.asap import load_asap_metadata, asap_split, performance_paths, read_annotations

import numpy as np
from tqdm import tqdm
from infilling.representation import notes_in_beats, grid_error
import warnings

from collections import defaultdict

from infilling.asap import score_paths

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


# %%

# Vérification sur la fugue : on doit retrouver 0,036 et 92 %
midi_path, ann_path = performance_paths(asap_rows[0])
pitch, start_b, end_b = notes_in_beats(midi_path, read_annotations(ann_path))
err = grid_error(start_b, 4)
print(len(err), round(np.median(err), 3), round(np.mean(err < 0.25), 3))

# %%
# Tout ASAP
toutes, par_fichier = [], []
for r in tqdm(asap_rows):
    midi_path, ann_path = performance_paths(r)
    _, start_b, _ = notes_in_beats(midi_path, read_annotations(ann_path))
    err = grid_error(start_b, 4)
    toutes.append(err)
    par_fichier.append((np.mean(err < 0.25), r["midi_performance"]))

toutes = np.concatenate(toutes)
print(len(toutes), round(np.median(toutes), 3), round(np.mean(toutes < 0.25), 3))

# %%
# Les 10 fichiers les plus mal calés
for part, nom in sorted(par_fichier)[:10]:
    print(round(part, 3), nom)# %%



## On a trop de décallage avec une grille de 4 donc on tente grille de 12 pour les mesure 6/8, 9/8 ...
#%%
def chiffrages(beats):
    return [b["timesig"] for b in beats if b["timesig"] is not None]

# Chiffrage des 10 pires fichiers
for part, nom in sorted(par_fichier)[:10]:
    r = next(r for r in asap_rows if r["midi_performance"] == nom)
    print(round(part, 3), chiffrages(read_annotations(performance_paths(r)[1])), nom)

#%%
# Grille de 4 contre grille de 12, regroupé par premier chiffrage
par_chiffrage = defaultdict(lambda: {4: [], 12: []})
for r in tqdm(asap_rows):
    midi_path, ann_path = performance_paths(r)
    beats = read_annotations(ann_path)
    ch = chiffrages(beats)
    _, start_b, _ = notes_in_beats(midi_path, beats)
    for S in (4, 12):
        par_chiffrage[ch[0] if ch else "?"][S].append(grid_error(start_b, S))

for ch, d in sorted(par_chiffrage.items(), key=lambda kv: -len(kv[1][4])):
    e4, e12 = np.concatenate(d[4]), np.concatenate(d[12])
    print(f"{ch:>6}  fichiers {len(d[4]):4}  notes {len(e4):8}  "
          f"grille 4 : {np.mean(e4 < 0.25):.3f}  grille 12 : {np.mean(e12 < 0.25):.3f}")



## On a tjrs trop d'erreur avec une grille de 12 donc on oublie les interpretations, on utilise les scores midi

#%% Une partition par dossier : plusieurs interprétations partagent la même partition
partitions = {r["midi_score"]: r for r in asap_rows}
print(len(partitions))

SEUIL = 0.05   # une partition doit tomber pile : moins d'un vingtième de case
par_chiffrage_p = defaultdict(lambda: {4: [], 12: []})
for r in tqdm(partitions.values()):
    midi_path, ann_path = score_paths(r)
    beats = read_annotations(ann_path)
    ch = chiffrages(beats)
    _, start_b, _ = notes_in_beats(midi_path, beats)
    for S in (4, 12):
        par_chiffrage_p[ch[0] if ch else "?"][S].append(grid_error(start_b, S))

tout4, tout12 = [], []
for ch, d in sorted(par_chiffrage_p.items(), key=lambda kv: -len(kv[1][4])):
    e4, e12 = np.concatenate(d[4]), np.concatenate(d[12])
    tout4.append(e4); tout12.append(e12)
    print(f"{ch:>6}  partitions {len(d[4]):3}  notes {len(e4):7}  "
          f"grille 4 : {np.mean(e4 < SEUIL):.3f}  grille 12 : {np.mean(e12 < SEUIL):.3f}")
e4, e12 = np.concatenate(tout4), np.concatenate(tout12)
print("TOUT", len(e4), f"{np.mean(e4 < SEUIL):.3f}", f"{np.mean(e12 < SEUIL):.3f}")


# %% Comparaison 12 / 24 / 48
lignes = []
erreurs = {12: [], 24: [], 48: []}
for r in tqdm(partitions.values()):
    midi_path, ann_path = score_paths(r)
    beats = read_annotations(ann_path)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _, start_b, _ = notes_in_beats(midi_path, beats)
    alerte = len(w) > 0
    for S in erreurs:
        erreurs[S].append(grid_error(start_b, S))
    part = {S: np.mean(grid_error(start_b, S) < SEUIL) for S in (12, 24, 48)}
    lignes.append((part[12], part[24], part[48], alerte, chiffrages(beats)[:1], r["midi_score"]))

# Bilan global
for S in erreurs:
    print(S, f"{np.mean(np.concatenate(erreurs[S]) < SEUIL):.3f}")

# Avec et sans alerte
avec = [l[0] for l in lignes if l[3]]
sans = [l[0] for l in lignes if not l[3]]
print("alerte :", len(avec), "fichiers, moyenne grille 12 :", round(np.mean(avec), 3))
print("sans   :", len(sans), "fichiers, moyenne grille 12 :", round(np.mean(sans), 3))



# %%
# Les 15 partitions les plus mal calées sur la grille de 12
for l in sorted(lignes)[:15]:
    print(f"12 : {l[0]:.3f}  24 : {l[1]:.3f}  48 : {l[2]:.3f}  alerte={l[3]}  {l[4]}  {l[5]}")



