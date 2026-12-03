### Partitions des figures : la vraie partition de Bach (MusicXML d'ASAP), où seule la mesure cachée est
### remplacée par les notes d'une variante. Demande la dépendance facultative music21 (pip install -e ".[figures]").
import copy
from fractions import Fraction

import numpy as np

from infilling.asap import ASAP_DIR
from infilling.representation import PITCH_MIN, grid_to_notes
from infilling.sampling import quantize_to_reference

# orthographe des touches noires selon l'armure (nombre de dièses, négatif = bémols) :
# tonalités à 2 bémols ou plus : tout en bémols ; à 2 dièses ou plus : tout en dièses ;
# autour de do (de 1 bémol à 1 dièse) : do#, mib, fa#, sol#, sib (sensibles des tons mineurs voisins)
NOIRES = {"bemols": {1: "D-", 3: "E-", 6: "G-", 8: "A-", 10: "B-"},
          "dieses": {1: "C#", 3: "D#", 6: "F#", 8: "G#", 10: "A#"},
          "milieu": {1: "C#", 3: "E-", 6: "F#", 8: "G#", 10: "B-"}}
BLANCHES = {0: "C", 2: "D", 4: "E", 5: "F", 7: "G", 9: "A", 11: "B"}


def _hauteur(midi, armure=0):
    from music21 import pitch
    famille = "bemols" if armure <= -2 else "dieses" if armure >= 2 else "milieu"
    nom = BLANCHES.get(midi % 12) or NOIRES[famille][midi % 12]
    return pitch.Pitch(f"{nom}{midi // 12 - 1}")


def _voix(notes):
    """notes : [(début, durée, midi)] en noires. Répartit en voix sans chevauchement ; mêmes début et durée = accord."""
    groupes = {}
    for d, l, h in notes:
        groupes.setdefault((d, l), []).append(h)
    voix = []
    for (d, l), hs in sorted(groupes.items()):
        for v in voix:
            if v[-1][0] + v[-1][1] <= d:
                v.append((d, l, sorted(hs)))
                break
        else:
            voix.append([(d, l, sorted(hs))])
    return voix


def _mesure(notes, longueur, couleur, armure=0):
    """Une mesure music21 (une portée) à partir de [(début, durée, midi)], silences compris."""
    from music21 import chord, note, stream
    m = stream.Measure()
    voix = _voix(notes)
    if not voix:
        m.append(note.Rest(quarterLength=longueur))
        return m
    for i, v in enumerate(voix):
        s = stream.Voice(id=str(i + 1))
        t = Fraction(0)
        for d, l, hs in v:
            if d > t:
                s.append(note.Rest(quarterLength=d - t))
            n = (note.Note(_hauteur(hs[0], armure)) if len(hs) == 1
                 else chord.Chord([_hauteur(h, armure) for h in hs]))
            n.quarterLength = l
            if couleur:
                n.style.color = couleur
            s.append(n)
            t = d + l
        if t < longueur:
            s.append(note.Rest(quarterLength=longueur - t))
        m.insert(0, s)
    return m


def zone_notes(grille, zone, debut_mesure, fin_mesure, cases_par_temps, quarts_par_temps=1):
    """Notes de la grille qui commencent dans [debut_mesure, fin_mesure) : [(début, durée, midi)] en noires,
    relatives au début de la mesure, coupées à la fin de la mesure."""
    S = cases_par_temps
    out = []
    debut_mesure, fin_mesure = int(debut_mesure), int(fin_mesure)
    for h, a, b in grid_to_notes(np.asarray(grille)):
        h, a, b = int(h), int(a), int(b)
        if debut_mesure <= a < fin_mesure and zone[a]:
            d = Fraction(a - debut_mesure, S) * quarts_par_temps
            l = Fraction(min(b, fin_mesure) - a, S) * quarts_par_temps
            out.append((d, l, h))
    return out


def variants_to_musicxml(x, variantes, titres, piece, premiere_mesure, mesure_cachee, debut_cachee, fin_cachee,
                         zone, cases_par_temps, path, n_mesures=4, mesures_vides=2, separation=60,
                         couleur="#2a78d6", marquer_original=False):
    """Partition MusicXML : pour chaque grille (l'original x puis les variantes), les n_mesures de Bach à partir de
    premiere_mesure (numéros de la partition), la mesure_cachee étant remplacée par les notes de la grille
    (colonnes [debut_cachee, fin_cachee) de la fenêtre), alignées sur les rythmes de l'original. Main droite :
    hauteurs >= separation. Les blocs sont séparés par des mesures vides et titrés (titres : un par grille)."""
    from music21 import converter, expressions, layout, note, stream
    S = cases_par_temps
    bach = converter.parse(str(ASAP_DIR / piece["row"]["xml_score"]))
    parties = list(bach.parts)[:2]
    longueur = parties[0].measure(mesure_cachee).duration.quarterLength
    chiffrage = parties[0].measure(mesure_cachee).getContextByClass("TimeSignature")
    armure = parties[0].measure(mesure_cachee).getContextByClass("KeySignature")
    armure = armure.sharps if armure is not None else 0
    # durée d'un temps en noires : noire pointée en mesure composée (6/8, 9/8, 12/8...)
    temps = Fraction(3, 2) * Fraction(4, chiffrage.denominator) if (
        chiffrage is not None and chiffrage.numerator % 3 == 0 and chiffrage.numerator > 3) else (
        Fraction(4, chiffrage.denominator) if chiffrage is not None else Fraction(1))

    grilles = [np.asarray(x)] + [quantize_to_reference(v, x, zone, S) for v in variantes]
    sortie = [stream.PartStaff(id="md"), stream.PartStaff(id="mg")]
    numero = 1
    for b, g in enumerate(grilles):
        if b:
            for _ in range(mesures_vides):
                for p in sortie:
                    m = stream.Measure(number=numero)
                    m.append(note.Rest(quarterLength=longueur))
                    p.append(m)
                numero += 1
        notes = zone_notes(g, zone, debut_cachee, fin_cachee, S, temps)
        for j in range(n_mesures):
            k = premiere_mesure + j
            for p_in, p_out, main in zip(parties, sortie, ("md", "mg")):
                if k == mesure_cachee and (b or marquer_original):
                    if b:
                        choix = [n for n in notes if (n[2] >= separation) == (main == "md")]
                        m = _mesure(choix, longueur, couleur, armure)
                    else:                                       # original, mesure cachée colorée
                        m = copy.deepcopy(p_in.measure(k))
                        for n in m.recurse().notes:
                            n.style.color = couleur
                else:
                    m = copy.deepcopy(p_in.measure(k))
                m.number = numero
                if j == 0 and main == "md" and titres:
                    texte = expressions.TextExpression(titres[b])
                    texte.placement = "above"
                    m.insert(0, texte)
                if numero == 1:                                 # clé, armure et chiffrage au début
                    for cls in ("Clef", "KeySignature", "TimeSignature"):
                        el = p_in.recurse().getElementsByClass(cls).first()
                        if el is not None and not m.getElementsByClass(cls):
                            m.insert(0, copy.deepcopy(el))
                p_out.append(m)
            numero += 1
    from music21 import metadata
    partition = stream.Score()
    partition.metadata = metadata.Metadata(title="", composer="")
    for p in sortie:
        partition.insert(0, p)
    partition.insert(0, layout.StaffGroup(sortie, symbol="brace", barTogether=True))
    try:
        partition.makeNotation(inPlace=True)
        partition.write("musicxml", fp=str(path))
    except KeyError:                    # liaison entre deux voix d'une mesure à l'autre : notation mesure par mesure
        from music21.stream import makeNotation
        for p in sortie:
            for m in p.getElementsByClass("Measure"):
                m.makeBeams(inPlace=True)
                for s in (list(m.voices) or [m]):
                    makeNotation.makeTupletBrackets(s, inPlace=True)
        partition.write("musicxml", fp=str(path), makeNotation=False)
    return path
