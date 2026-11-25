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