import numpy as np
import pretty_midi


def notes_in_beats(midi_path, beats):
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    notes = [n for inst in pm.instruments for n in inst.notes]
    notes.sort(key=lambda n: n.start)

    times = np.array([b["time"] for b in beats])   # instant de chaque temps (s)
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