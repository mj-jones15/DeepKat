"""Export generated harmonizations to MIDI + MusicXML (PLAN Phase 7).

  python src/export.py --method B1     every renderable test output of one method
                                       -> outputs/exports/B1/<window>_s<sample>.{mid,musicxml}
  python src/export.py --audition      one test melody harmonized by every method, plus a real Bach
                                       chorale for reference -> outputs/audition/<window>/NN_<method>.*
  python src/export.py --split essen ...   same, for the Essen melodies -> outputs/exports_essen/, and
                                       outputs/audition/<window>/ (Essen window ids start with "essen_")
  python src/export.py --listening     (future work) tooling for a blind listening study

Reads the per-output files that eval.py writes (outputs/eval_samples/<method>_test.jsonl).
Only completions where all 64 steps parse can be rendered; the rest are counted and skipped.
Parts are SATB voice instruments (MIDI "Voice Oohs"), so MuseScore plays them as a choir.

Window keys: a 16- or 32-bar section yields several 8-bar windows that share one melody id, so each
output is named "<id>_w<j>" (j-th window with that id, in data order) to keep files from overwriting.
"""
import argparse
import csv
import json
import os
import random
from typing import Dict, List, Optional

from music21 import instrument, tempo

from src.config import OUTPUTS_DIR, SEED, TOTAL_STEPS
from src.tokenizer import parse_completion, tokens_to_score

AUDITION_METHODS = ["B1", "B2", "B2_400", "B3_v1", "B3", "C2_v1", "C2", "C2_400", "C3"]  # B0 never renders
LISTENING_METHODS = ["B1", "B2", "B3", "C2", "C3"]  # future-work listening study
LISTENING_BPM = 72
VOICES = [instrument.Soprano, instrument.Alto, instrument.Tenor, instrument.Bass]
N_LISTENERS = 10   # play orders generated up front; unused rows are simply left blank
RATING_COLS = ["musicality", "singability", "acappella_feel"]  # 1-5 each
# --- Future work: blind listening study (tooling only; no ratings were collected in this project) ---
INSTRUCTIONS = """# Listening test (blind)

You will hear {n_mel} short melodies, each harmonized {n_ver} different ways for four voices (SATB).
The file names are random codes: nothing in them tells you how a version was made.

1. Find your listener number (ask the organizer) and filter ratings.csv to your rows. Play the clips
   in the order of the `order` column (it is shuffled differently for every listener).
2. For every clip, rate 1 (poor) to 5 (excellent):
   - musicality: does it sound good, and like it is going somewhere?
   - singability: could a real a cappella group sing these lines comfortably?
   - acappella_feel: does it sound like a modern a cappella arrangement (vs. a hymn)?
3. Within each melody group, put 1 in `favorite` for your single favorite version (0 for the rest).
4. Optional: a few words in `comments`.

Please do not discuss clips with other listeners until everyone is done.
"""


def completion_to_score(completion: str):
    """music21 Score for a completion, or None if it does not parse into 64 full steps."""
    steps = parse_completion(completion)["step_lines"]
    if len(steps) < TOTAL_STEPS:
        return None
    voices = [[step[v] for step in steps[:TOTAL_STEPS]] for v in range(4)]  # S, A, T, B
    score = tokens_to_score(voices)
    for part, voice in zip(score.parts, VOICES):  # sung SATB voices instead of the default piano
        part.insert(0, voice())
    score.parts[0].measure(1).insert(0, tempo.MetronomeMark(number=LISTENING_BPM))
    return score


def write_score(score, path_no_ext: str):
    score.write("midi", fp=path_no_ext + ".mid")
    score.write("musicxml", fp=path_no_ext + ".musicxml")


def load_samples(method: str, split: str = "test", sample: Optional[int] = 0) -> Dict[str, str]:
    """{window key: completion} for one sample index from eval.py's sample file
    (sample=None: every sample, keyed "<window key>_s<k>"). Window key = "<id>_w<j>"."""
    path = os.path.join(OUTPUTS_DIR, "eval_samples", f"{method}_{split}.jsonl")
    out, seen = {}, {}
    with open(path) as f:
        for r in map(json.loads, f):
            k = r.get("sample", 0)
            j = seen[(k, r["id"])] = seen.get((k, r["id"]), -1) + 1  # j-th window with this id
            key = f"{r['id']}_w{j}"
            if sample is None:
                out[f"{key}_s{k}"] = r["completion"]
            elif k == sample:
                out[key] = r["completion"]
    return out


def has_samples(method: str, split: str = "test") -> bool:
    return os.path.exists(os.path.join(OUTPUTS_DIR, "eval_samples", f"{method}_{split}.jsonl"))


def export_method(method: str, split: str = "test", out_root: Optional[str] = None):
    if not has_samples(method, split):
        print(f"{method}: no eval samples (eval missing or failed), skipped")
        return 0, 0
    default_root = "exports" if split == "test" else f"exports_{split}"  # keep splits apart
    out_dir = os.path.join(out_root or os.path.join(OUTPUTS_DIR, default_root), method)
    os.makedirs(out_dir, exist_ok=True)
    done = skipped = 0
    for mid, completion in load_samples(method, split, sample=None).items():
        score = completion_to_score(completion)
        if score is None:
            skipped += 1
            continue
        write_score(score, os.path.join(out_dir, mid))
        done += 1
    print(f"{method}: exported {done}, skipped {skipped} unrenderable -> {out_dir}")
    return done, skipped


def bach_reference(n: int = 1) -> List[Dict]:
    """Real Bach harmonizations (Bach val chorales, untransposed) for comparison listening."""
    from src.config import PROCESSED_DIR
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if r["split"] == "val" and r.get("shift", 0) == 0]
    return rows[:n]


def build_audition(window: Optional[str] = None, methods: Optional[List[str]] = None,
                   out_root: Optional[str] = None, split: str = "test") -> str:
    """One test melody (sample 0) harmonized by every method, numbered in method order, plus a real
    Bach chorale for reference. Default window: the first test window every method could render."""
    methods = [m for m in (methods or AUDITION_METHODS) if has_samples(m, split)]
    samples = {m: load_samples(m, split) for m in methods}
    if window is None:
        order = list(samples[methods[0]])
        window = next((w for w in order if all(completion_to_score(samples[m].get(w, "")) is not None
                                                 for m in methods)), order[0])
    out_dir = os.path.join(out_root or os.path.join(OUTPUTS_DIR, "audition"), window)
    os.makedirs(out_dir, exist_ok=True)
    bach = bach_reference()[0]
    write_score(completion_to_score(bach["completion"]), os.path.join(out_dir, f"00_real_Bach_{bach['id']}"))
    for i, m in enumerate(methods, start=1):
        score = completion_to_score(samples[m].get(window, ""))
        if score is None:
            print(f"  {m}: output for {window} does not parse (not renderable), skipped")
            continue
        write_score(score, os.path.join(out_dir, f"{i:02d}_{m}"))
    print(f"Audition set for {window} -> {out_dir}")
    return out_dir


def build_listening_set(methods: List[str], n_melodies: int = 6, out_dir: Optional[str] = None,
                        split: str = "test") -> Dict:
    """Future work (tooling for a blind listening study; not run in this project).
    n test melodies x methods, files named by random IDs; the answer key goes in key.json.
    Melodies are drawn (seeded) preferring those that the most methods could render, so each melody
    is heard from as many methods as possible. Methods that could not render a chosen melody are
    listed under "missing" (a reward-hacking run may render almost nothing; that is a finding).
    Preferring renderable melodies favours easier melodies; key.json records the counts."""
    out_dir = out_dir or os.path.join(OUTPUTS_DIR, "listening")
    absent = [m for m in methods if not has_samples(m, split)]
    if absent:
        print(f"No eval samples for {absent} (eval missing or failed): left out of the listening set")
        methods = [m for m in methods if m not in absent]
    samples = {m: load_samples(m, split) for m in methods}
    ok = {m: {k for k, c in s.items() if completion_to_score(c) is not None} for m, s in samples.items()}
    rng = random.Random(SEED)
    melody_ids = sorted(samples[methods[0]])
    rng.shuffle(melody_ids)  # seeded tie-break among equally covered melodies
    melody_ids.sort(key=lambda k: -sum(k in ok[m] for m in methods))  # stable sort keeps the shuffle
    chosen = melody_ids[:n_melodies]
    os.makedirs(out_dir, exist_ok=True)
    key = {"methods": methods, "methods_without_samples": absent, "melodies": chosen, "bpm": LISTENING_BPM, "total_melodies": len(melody_ids),
           "melodies_rendered_by_all": len(set.intersection(*ok.values())),
           "renderable_per_method": {m: len(ok[m]) for m in methods}, "missing": [], "files": {}}
    ids = set()
    for melody_id in chosen:
        for method in methods:
            if melody_id not in ok[method]:
                key["missing"].append({"method": method, "melody": melody_id})
                continue
            fid = f"{rng.randrange(16 ** 6):06x}"
            while fid in ids:
                fid = f"{rng.randrange(16 ** 6):06x}"
            ids.add(fid)
            write_score(completion_to_score(samples[method][melody_id]), os.path.join(out_dir, fid))
            key["files"][fid] = {"method": method, "melody": melody_id}
    with open(os.path.join(out_dir, "key.json"), "w") as f:
        json.dump(key, f, indent=2)
    write_rating_sheet(key, out_dir, rng)
    print(f"Listening set: {len(key['files'])} files for {n_melodies} melodies x {methods} "
          f"({len(key['missing'])} missing: unrenderable) -> {out_dir}  (answer key: key.json)")
    return key


def write_rating_sheet(key: Dict, out_dir: str, rng: random.Random, n_listeners: int = N_LISTENERS):
    """ratings.csv with one row per (listener, clip) in a per-listener shuffled order: melody groups in
    random order, versions in random order within each group (so position effects average out)."""
    by_melody = {}
    for fid, info in key["files"].items():
        by_melody.setdefault(info["melody"], []).append(fid)
    rows = []
    for listener in range(1, n_listeners + 1):
        groups = sorted(by_melody)
        rng.shuffle(groups)
        order = 0
        for g_idx, melody in enumerate(groups, start=1):
            fids = sorted(by_melody[melody])
            rng.shuffle(fids)
            for fid in fids:
                order += 1
                rows.append({"listener": listener, "order": order, "melody_group": g_idx, "file": fid,
                             **{c: "" for c in RATING_COLS}, "favorite": "", "comments": ""})
    with open(os.path.join(out_dir, "ratings.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "INSTRUCTIONS.md"), "w") as f:
        f.write(INSTRUCTIONS.format(n_mel=len(by_melody), n_ver=max(len(v) for v in by_melody.values())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", action="append", help="Export all renderable samples of this method")
    parser.add_argument("--audition", nargs="?", const="", default=None, metavar="WINDOW",
                        help="Every method on one test melody (default: first window all methods render)")
    parser.add_argument("--split", default="test", choices=["test", "essen"],
                        help="Which evaluated melodies to export (test = Nottingham, essen = Essen)")
    parser.add_argument("--listening", action="store_true", help="Future work: blind listening-study set")
    parser.add_argument("--methods", default=",".join(LISTENING_METHODS), help="Methods in the listening set")
    parser.add_argument("--n_melodies", type=int, default=6)
    args = parser.parse_args()
    if not args.method and not args.listening and args.audition is None:
        parser.error("pass --method NAME, --audition [WINDOW] and/or --listening")
    for m in args.method or []:
        export_method(m, args.split)
    if args.audition is not None:
        build_audition(args.audition or None, split=args.split)
    if args.listening:
        build_listening_set(args.methods.split(","), args.n_melodies)


if __name__ == "__main__":
    main()
