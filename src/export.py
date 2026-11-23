"""Export generated harmonizations to MIDI + MusicXML, and build the blind listening set (PLAN Phase 7).

  python src/export.py --method B1            all renderable test samples of one method
                                              -> outputs/exports/B1/<melody id>_s<sample>.{mid,musicxml}
  python src/export.py --listening            6 test melodies x each method, random file names
                                              -> outputs/listening/<random id>.{mid,musicxml} + key.json

Reads the per-sample files that eval.py writes (outputs/eval_samples/<method>_test.jsonl).
Only completions where all 64 steps parse can be rendered; the rest are counted and skipped.
"""
import argparse
import csv
import json
import os
import random
from typing import Dict, List, Optional

from music21 import tempo

from src.config import OUTPUTS_DIR, SEED, TOTAL_STEPS
from src.tokenizer import parse_completion, tokens_to_score

LISTENING_METHODS = ["B1", "B2", "B3", "C2", "C3"]  # B0 never produces a renderable harmonization
LISTENING_BPM = 72
N_LISTENERS = 10   # play orders generated up front; unused rows are simply left blank
RATING_COLS = ["musicality", "singability", "acappella_feel"]  # 1-5 each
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
    score.parts[0].measure(1).insert(0, tempo.MetronomeMark(number=LISTENING_BPM))
    return score


def write_score(score, path_no_ext: str):
    score.write("midi", fp=path_no_ext + ".mid")
    score.write("musicxml", fp=path_no_ext + ".musicxml")


def load_samples(method: str, split: str = "test", sample: Optional[int] = 0) -> Dict[str, str]:
    """{melody id: completion} for one sample index from eval.py's sample file
    (sample=None: every sample, keyed "<id>_s<k>")."""
    path = os.path.join(OUTPUTS_DIR, "eval_samples", f"{method}_{split}.jsonl")
    out = {}
    with open(path) as f:
        for r in map(json.loads, f):
            k = r.get("sample", 0)
            if sample is None:
                out[f"{r['id']}_s{k}"] = r["completion"]
            elif k == sample:
                out[r["id"]] = r["completion"]
    return out


def has_samples(method: str, split: str = "test") -> bool:
    return os.path.exists(os.path.join(OUTPUTS_DIR, "eval_samples", f"{method}_{split}.jsonl"))


def export_method(method: str, split: str = "test", out_root: Optional[str] = None):
    if not has_samples(method, split):
        print(f"{method}: no eval samples (eval missing or failed), skipped")
        return 0, 0
    out_dir = os.path.join(out_root or os.path.join(OUTPUTS_DIR, "exports"), method)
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


def build_listening_set(methods: List[str], n_melodies: int = 6, out_dir: Optional[str] = None,
                        split: str = "test") -> Dict:
    """n test melodies x methods, files named by random IDs; the answer key goes in key.json.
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
    parser.add_argument("--listening", action="store_true", help="Build the blind listening set")
    parser.add_argument("--methods", default=",".join(LISTENING_METHODS), help="Methods in the listening set")
    parser.add_argument("--n_melodies", type=int, default=6)
    args = parser.parse_args()
    if not args.method and not args.listening:
        parser.error("pass --method NAME and/or --listening")
    for m in args.method or []:
        export_method(m)
    if args.listening:
        build_listening_set(args.methods.split(","), args.n_melodies)


if __name__ == "__main__":
    main()
