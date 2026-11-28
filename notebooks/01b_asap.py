#%%
import csv
from collections import Counter
from infilling.data import DATA_DIR

ASAP_DIR = DATA_DIR / "asap-dataset"

#%% Read metadata.csv
with open(ASAP_DIR / "metadata.csv", newline="") as f:
    rows = list(csv.DictReader(f))

print(len(rows))
print(list(rows[0].keys()))
print(rows[0])

#%% Combien d'interprétations viennent de MAESTRO ?
avec_maestro = [r for r in rows if r["maestro_midi_performance"] != ""]
print(len(avec_maestro), "/", len(rows))
print(avec_maestro[0]["maestro_midi_performance"], avec_maestro[0]["start"], avec_maestro[0]["end"])

#%% Combien de pièces différentes ?
pieces = Counter((r["composer"], r["title"]) for r in rows)
print(len(pieces))
print(pieces.most_common(3))

#%% Les dossiers « sans reprises »
dossiers = {r["folder"] for r in rows}
print(len(dossiers))
print([d for d in dossiers if "no_repeat" in d][:5])



#%% Est-ce que les chemins ASAP (v2) sont dans MAESTRO v3 
from infilling.data import load_metadata

maestro = load_metadata(DATA_DIR / "maestro-v3.0.0")
nom_vers_split = {r["midi_filename"]: r["split"] for r in maestro}

def chemin_v3(r):
    return r["maestro_midi_performance"].replace("{maestro}/", "")

trouves = [r for r in avec_maestro if chemin_v3(r) in nom_vers_split]
manquants = [chemin_v3(r) for r in avec_maestro if chemin_v3(r) not in nom_vers_split]
print(len(trouves), "/", len(avec_maestro))
print(manquants[:3])

# %% Les dossiers _no_repeat ont-ils le même titre que l'original ?
titre_du_dossier = {r["folder"]: r["title"] for r in rows}
for d in sorted(dossiers):
    if d.endswith("_no_repeat"):
        original = d.replace("_no_repeat", "")
        print(d, "|", titre_du_dossier[d], "|", titre_du_dossier.get(original))


#%% Split de chaque pièce ASAP, d'après ses interprétations MAESTRO
from collections import defaultdict

splits_par_piece = defaultdict(set)
for r in trouves:
    piece = (r["composer"], r["title"])
    splits_par_piece[piece].add(nom_vers_split[chemin_v3(r)])

conflits = {p: s for p, s in splits_par_piece.items() if len(s) > 1}
print(len(splits_par_piece), "pièces avec au moins une interprétation MAESTRO")
print(len(conflits), "pièces dans plusieurs splits :", conflits)
print(Counter(next(iter(s)) for s in splits_par_piece.values() if len(s) == 1))

#%% Pièces sans aucune interprétation MAESTRO
sans_maestro = [p for p in pieces if p not in splits_par_piece]
print(len(sans_maestro), "pièces sans MAESTRO,", sum(pieces[p] for p in sans_maestro), "interprétations")
print(sans_maestro[:5])


# %% Lire les annotations d'une interprétation
r = rows[0]
lignes = (ASAP_DIR / r["performance_annotations"]).read_text().strip().split("\n")
annots = []
for ligne in lignes:
    t, _, etiquette = ligne.split("\t")
    annots.append((float(t), etiquette))

print(len(annots))
for a in annots[:10]:
    print(a)

# %% Types d'étiquettes et durée des mesures
types = Counter(e.split(",")[0] for _, e in annots)
print(types)
debuts_mesure = [t for t, e in annots if e.startswith("db")]
print(len(debuts_mesure), "mesures")
print([round(b - a, 2) for a, b in zip(debuts_mesure, debuts_mesure[1:6])])

# %% Les bR dans tout ASAP
nb_bR, nb_temps, fichiers_avec_bR = 0, 0, 0
for r2 in rows:
    texte = (ASAP_DIR / r2["performance_annotations"]).read_text()
    etiquettes = [l.split("\t")[2].split(",")[0] for l in texte.strip().split("\n")]
    nb_temps += len(etiquettes)
    n = etiquettes.count("bR")
    nb_bR += n
    fichiers_avec_bR += n > 0
print(nb_bR, "bR sur", nb_temps, "temps ;", fichiers_avec_bR, "fichiers concernés sur", len(rows))


#%% Placer les notes sur les temps
import numpy as np
import pretty_midi

r = rows[0]
pm = pretty_midi.PrettyMIDI(str(ASAP_DIR / r["midi_performance"]))
print(len(pm.instruments), "piste(s)")
notes = sorted(pm.instruments[0].notes, key=lambda n: n.start)

temps = np.array([t for t, _ in annots])
debuts = np.array([n.start for n in notes])
pos = np.interp(debuts, temps, np.arange(len(temps)))   # position en temps (0 = premier temps annoté)

SUB = 4                                    # 4 cases par temps
cases = np.round(pos * SUB).astype(int)
ecart = np.abs(pos * SUB - cases)          # 0 = pile sur une case, 0,5 = pile entre deux
print(len(notes), "notes")
print("écart médian :", np.median(ecart).round(3))
print("part des notes à moins d'un quart de case :", (ecart < 0.25).mean().round(3))

#%% Les deux premières mesures complètes, à comparer avec la partition
premier_db = next(i for i, (_, e) in enumerate(annots) if e.startswith("db"))
for n, c in zip(notes, cases):
    rel = c - premier_db * SUB             # cases comptées depuis le premier db
    mesure = rel // (4 * SUB)              # 4/4 : 4 temps de 4 cases
    if 0 <= mesure < 2:
        temps_dans_mesure = (rel % (4 * SUB)) / SUB + 1
        print(mesure, temps_dans_mesure, pretty_midi.note_number_to_name(n.pitch))
        

# %% Écrire un MIDI quantifié, lisible dans MuseScore
fins = np.array([n.end for n in notes])
pos_fin = np.interp(fins, temps, np.arange(len(temps)))
cases_fin = np.maximum(np.round(pos_fin * SUB).astype(int), cases + 1)  # au moins 1 case de durée

decalage = premier_db * SUB      # on fait commencer le fichier au premier db
DUREE_CASE = 0.25                # à 60 à la noire : 1 temps = 1 s, donc 1 case = 0,25 s

sortie = pretty_midi.PrettyMIDI(initial_tempo=60)
sortie.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
piano = pretty_midi.Instrument(program=0)
for n, c, cf in zip(notes, cases, cases_fin):
    if c - decalage < 0:
        continue                 # on laisse de côté la mesure incomplète du début
    piano.notes.append(pretty_midi.Note(velocity=80, pitch=n.pitch,
                                        start=(c - decalage) * DUREE_CASE,
                                        end=(cf - decalage) * DUREE_CASE))
sortie.instruments.append(piano)

from infilling.data import output_dir

dossier = output_dir("donnees")
sortie.write(str(dossier / "bwv846_Shi05M_quantifie.mid"))


