"""Offline, write-once preparation. Only distribute individual evaluator files."""
import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/locomo/data/locomo10.json"
PILOT = ROOT / "results/evaluation_pilot.json"
KEYS = ROOT / "evaluation/calibration_keys.json"
TYPES = ("atomic", "event", "summary")
LABELS = {1: "Multi-hop", 2: "Temporal", 4: "Factual"}
FIELDS = ("essential_components", "acceptable_variants", "insufficient_answers",
          "temporal_precision")
BLANK = dict(score=None, reason_code="", justification="", flags=[])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    def unique(pairs):
        obj = dict(pairs)
        check(len(pairs) == len(obj), "duplicate JSON field")
        return obj
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def new_dir(path):
    path = Path(path).resolve()
    check(not any(path.is_relative_to(ROOT / x) for x in ("results", "data")),
          "Use a separate evaluation output directory")
    path.mkdir(parents=True, exist_ok=False, mode=0o700)
    return path


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def text(value):
    return isinstance(value, str) and bool(value.strip())


def strings(values):
    return isinstance(values, list) and all(text(v) for v in values)


def identity(k):
    return k["sample_id"], " ".join(k["question"].casefold().split())


def load_keys(path=KEYS, data=DATA):
    doc = read(path)
    phase = doc["phase"]
    check(phase in ("calibration", "formal") and text(doc["version"]), "bad key header")
    pilot = {identity(r) for r in read(PILOT)}
    samples = {s["sample_id"]: s for s in read(data)}
    keys, seen = {}, set()
    for k in doc["questions"]:
        qid, pair = k["id"], identity(k)
        key = (k["sample_id"], k["qa_index"]) if phase == "formal" else pair
        check(text(qid) and qid not in keys and key not in seen, "duplicate or invalid question")
        check((pair in pilot) == (phase == "calibration"), "calibration overlap or unknown pilot")
        seen.add(key)
        sample = samples[k["sample_id"]]
        idx = k["qa_index"]
        check(type(idx) is int and 0 <= idx < len(sample["qa"]), "QA index")
        qa = sample["qa"][idx]
        check(k["category"] in LABELS and qa["category"] == k["category"]
              and qa["question"] == k["question"] and qa["answer"] == k["original"]
              and qa["evidence"] == k["original_evidence"], "original QA mismatch")
        check(strings(k["disputes"]) and text(k["review_note"])
              and strings(k["unavailable_multimodal"]), "review fields")
        check(k["status"] in ("provisional", "approved"), "review status")
        if phase == "formal":
            check(k["status"] == "approved" and text(k.get("review_record")), "formal review pending")
        for name in ("O", "V"):
            ref = k[name]
            check(type(ref["eligible"]) is bool and text(ref["basis"]), "eligibility")
            if name == "O":
                check(ref["answer"] == qa["answer"], "altered original")
            if ref["eligible"]:
                check(text(str(ref["answer"])) and ref["answer"] is not None, "missing reference")
                for field in FIELDS[:-1]:
                    check(strings(ref[field]) and ref[field], field)
                check(text(ref["temporal_precision"]), "precision")
        check(k["sources"] or not (k["O"]["eligible"] or k["V"]["eligible"]), "no source")
        media = set()
        for source in k["sources"]:
            c = sample["conversation"]
            session = "session_" + source["id"].split(":")[0][1:]
            turn = next((t for t in c[session] if t["dia_id"] == source["id"]), None)
            check(turn and turn["speaker"] == source["speaker"] and turn["text"] == source["text"]
                  and c[session+"_date_time"] == source["date_time"], "source mismatch")
            if "img_url" in turn or "blip_caption" in turn:
                media.add(source["id"])
        check(set(k["unavailable_multimodal"]) == media, "multimodal audit mismatch")
        keys[qid] = k
    check(keys and (phase != "calibration" or seen == pilot), "incomplete calibration")
    return phase, keys


def index_results(rows, keys):
    indexed = bool(rows) and "qa_index" in rows[0]
    def lookup_key(r):
        return (r["sample_id"], r["qa_index"]) if indexed else identity(r)
    lookup = {lookup_key(k): q for q, k in keys.items()}
    check(len(lookup) == len(keys), "ambiguous question, require qa_index")
    records = {}
    for r in rows:
        q = lookup.get(lookup_key(r))
        m = r["memory_type"]
        check(q and m in TYPES and (q, m) not in records, "unknown or duplicate condition")
        k = keys[q]
        check(r["question"] == k["question"] and r["reasoning_type"] == LABELS[k["category"]]
              and r["gold_answer"] == k["original"] and r["gold_evidence"] == k["original_evidence"]
              and text(r["generated_answer"]), "invalid result or reference")
        records[q, m] = r["generated_answer"]
    check(len(records) == len(keys)*3, "missing conditions")
    return records


def order(items, seed):
    rng = random.Random(seed)
    items = list(items)
    for _ in range(500):
        rng.shuffle(items)
        if all(a[0] != b[0] for a, b in zip(items, items[1:])):
            break
    return items


def make_packet(k, answer, aid, name):
    ref = k[name]
    return {"answer_id": aid, "question": k["question"], "answer": answer,
            "reference": {f: ref[f] for f in ("answer", *FIELDS)} if ref["eligible"] else None,
            "action": ("pending_review" if ref["eligible"] is None else
                       "rate" if ref["eligible"] else "hold_reference"), **BLANK}


def prepare(results, keyfile, output, seed=42, name="O"):
    phase, keys = load_keys(keyfile)
    check(name in ("O", "V"), "invalid reference set")
    records = index_results(read(results), keys)
    return write_packets(results, keyfile, output, seed, name, phase, keys, records)


def write_packets(results, keyfile, output, seed, name, phase, keys, records):
    # Independent permutations of input conditions and opaque ID assignment.
    rng = random.Random(f"{seed}:{name}:ids")
    ids = {pair: f"{rng.getrandbits(128):032x}" for pair in sorted(records)}
    check(len(set(ids.values())) == len(ids), "ID collision")
    mapping = {aid: dict(question_id=q, memory_type=m) for (q,m),aid in ids.items()}
    output = new_dir(output)
    private = new_dir(output/"private")
    save(private/"mapping.json", dict(seed=seed, phase=phase, reference=name,
         keys_sha256=digest(keyfile), results_sha256=digest(results), records=mapping))
    for who in "AB":
        save(output/f"evaluator_{who}.json", [
            make_packet(keys[q], records[q,m], ids[q,m], name)
            for q,m in order(sorted(records), f"{seed}:{name}:{who}")])
    return mapping


def verify_bundle(folder, keyfile, results):
    meta = read(folder/"private/mapping.json")
    check(digest(keyfile) == meta["keys_sha256"] and digest(results) == meta["results_sha256"],
          "input changed")
    phase, keys = load_keys(keyfile)
    records = index_results(read(results), keys)
    name = meta["reference"]
    check(name in ("O","V") and phase == meta["phase"], "wrong bundle")
    rng = random.Random(f"{meta['seed']}:{name}:ids")
    packets = {}
    for q,m in sorted(records):
        aid = f"{rng.getrandbits(128):032x}"
        check(meta["records"].get(aid) == dict(question_id=q, memory_type=m), "mapping mismatch")
        packets[aid] = make_packet(keys[q], records[q,m], aid, name)
    check(set(packets) == set(meta["records"]), "mapping size")
    return keys, meta, packets


def inputs(parser):
    parser.add_argument("--keys", type=Path, default=KEYS)
    parser.add_argument("--results", type=Path, default=PILOT)
    parser.add_argument("--out", type=Path, required=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--reference", choices=["O","V"], default="O")
    args = p.parse_args()
    prepare(args.results, args.keys, args.out, args.seed, args.reference)
