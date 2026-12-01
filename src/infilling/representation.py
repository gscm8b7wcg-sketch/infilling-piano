import numpy as np
import pretty_midi



def notes_in_beats(midi_path, beats):
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [n for inst in pm.instruments for n in inst.notes]
    notes.sort(key=lambda n: n.start)

    times = np.array([b["time"] for b in beats])   # instant de chaque temps (s)
    times = np.append(times, 2 * times[-1] - times[-2])   # on ajoute un temps apres le dernier pour garder les notes qui commencent sur le dernier temps 
    idx = np.arange(len(times))                    # numéro de chaque temps : 0, 1, 2…

    pitch = np.array([n.pitch for n in notes])
    start = np.array([n.start for n in notes])
    end = np.array([n.end for n in notes])

    garde = (start >= times[0]) & (start <= times[-1])      
    start_b = np.interp(start[garde], times, idx)
    end_b = np.interp(end[garde], times, idx)
    return pitch[garde], start_b, end_b


## Écart de chaque début de note à la case la plus proche, en cases (0 à 0,5)
def grid_error(start_b, cases_par_temps=4):
    x = start_b * cases_par_temps
    return np.abs(x - np.round(x))


PITCH_MIN, PITCH_MAX = 21, 108            # les 88 touches du piano (la0 à do8)
N_PITCHES = PITCH_MAX - PITCH_MIN + 1


## On ecarte les levées avec l'indice du premier db
def first_downbeat(beats):
    return next(i for i, b in enumerate(beats) if b["type"] == "db")


def quantize_notes(midi_path, beats, cases_par_temps):
    S = cases_par_temps
    d0 = first_downbeat(beats)
    T = (len(beats) - d0) * S

    pitch, start_b, end_b = notes_in_beats(midi_path, beats)
    debut = np.round((start_b - d0) * S).astype(int)
    fin = np.round((end_b - d0) * S).astype(int)
    fin = np.minimum(np.maximum(fin, debut + 1), T)      # au moins une case, pas au-delà de T

    garde = (debut >= 0) & (debut < T) & (pitch >= PITCH_MIN) & (pitch <= PITCH_MAX)
    notes = [(int(p), int(a), int(b)) for p, a, b in zip(pitch[garde], debut[garde], fin[garde])]
    return notes, T


def notes_to_grid(notes, T):
    grid = np.zeros((2, N_PITCHES, T), dtype=np.uint8)
    collisions = 0
    for p, a, b in notes:
        i = p - PITCH_MIN
        if grid[0, i, a]:
            collisions += 1
        grid[0, i, a] = 1
        grid[1, i, a:b] = 1
    return grid, collisions


def grid_to_notes(grid):
    attaques, tenue = grid[0], grid[1]
    T = attaques.shape[1]
    notes = []
    for i in range(attaques.shape[0]):
        debuts = np.flatnonzero(attaques[i])
        for k, a in enumerate(debuts):
            limite = debuts[k + 1] if k + 1 < len(debuts) else T
            b = a + 1
            while b < limite and tenue[i, b]:
                b += 1
            notes.append((i + PITCH_MIN, int(a), int(b)))
    return notes



def timesig_per_beat(beats):
    courant, out = None, []
    for b in beats:
        if b["timesig"] is not None:
            courant = b["timesig"]
        out.append(courant)
    return out


def _lire_chiffrage(timesig):
    num, den = map(int, timesig.split("/"))
    composee = num % 3 == 0 and num > 3          # 6/8, 9/8, 12/8, 6/4, 12/16...
    return num, den, composee


def beats_per_measure(timesig):
    num, den, composee = _lire_chiffrage(timesig)
    return num // 3 if composee else num

## Durée d'un temps, en noires. 4/4 -> 1 ; 6/8 -> 1,5 ; 2/2 -> 2 ; 3/8 -> 0,5.
def beat_length_quarters(timesig):
    num, den, composee = _lire_chiffrage(timesig)
    return 4 / den * (3 if composee else 1)


## Ecris la grille MIDI lisible par un logiciel
def grid_to_midi(grid, beats, cases_par_temps, path, velocity=80, separation=None):
    """separation : hauteur MIDI ; si donnée, deux pistes (main droite >= separation, main gauche en dessous),
    que MuseScore importe comme deux portées."""
    S = cases_par_temps
    d0 = first_downbeat(beats)
    sig = timesig_per_beat(beats)[d0:]
    q = np.array([beat_length_quarters(s) for s in sig])     # durée de chaque temps, en noires
    q_debut = np.concatenate([[0.0], np.cumsum(q)])          # début de chaque temps, en noires

    def colonne_en_secondes(c):
        j = min(c // S, len(q) - 1)
        return q_debut[j] + (c - j * S) / S * q[j]          # noire = 60 : une noire dure 1 s

    pm = pretty_midi.PrettyMIDI(initial_tempo=60)
    if separation is None:
        pistes = [pretty_midi.Instrument(program=0, name="Piano")]
    else:
        pistes = [pretty_midi.Instrument(program=0, name="Main droite"),
                  pretty_midi.Instrument(program=0, name="Main gauche")]
    for p, a, b in grid_to_notes(grid):
        piste = pistes[0] if separation is None or p >= separation else pistes[1]
        piste.notes.append(pretty_midi.Note(velocity=velocity, pitch=p,
                                            start=colonne_en_secondes(a),
                                            end=colonne_en_secondes(b)))
    pm.instruments.extend(pistes)

    # armure en vigueur au premier début de mesure (elle est notée sur le tout premier temps)
    cle0 = next((b["key"] for b in reversed(beats[:d0 + 1]) if b["key"] is not None), None)
    for j, b in enumerate(beats[d0:]):
        t = float(q_debut[j])
        ts = sig[0] if j == 0 else b["timesig"]
        cle = cle0 if j == 0 else b["key"]
        if ts is not None:
            num, den, _ = _lire_chiffrage(ts)
            pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, t))
        if cle is not None:
            pm.key_signature_changes.append(pretty_midi.KeySignature((7 * cle) % 12, t))
    pm.write(str(path))

## Image des n premières mesures : gris = note tenue, noir = attaque, traits bleus = barres de mesure
def plot_pianoroll(grid, beats, cases_par_temps, n_mesures=8, path=None):
    import matplotlib.pyplot as plt
    S = cases_par_temps
    d0 = first_downbeat(beats)
    barres = [(i - d0) * S for i, b in enumerate(beats) if b["type"] == "db" and i >= d0]
    fin = barres[n_mesures] if len(barres) > n_mesures else grid.shape[2]
    image = grid[1, :, :fin] + grid[0, :, :fin]              # 0 vide, 1 tenue, 2 attaque

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.imshow(image, origin="lower", aspect="auto", cmap="Greys", interpolation="nearest",
              extent=[0, fin / S, PITCH_MIN - 0.5, PITCH_MAX + 0.5])
    for c in barres:
        if c <= fin:
            ax.axvline(c / S, color="tab:blue", lw=0.8)
    ax.set_xlabel("temps")
    ax.set_ylabel("hauteur MIDI (60 = do central)")
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig