"""Prepare LoCoMo once, or verify an existing processed dataset without rewriting it."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = ROOT / "data/locomo/data/locomo10.json"
OUTPUT_PATH = ROOT / "data/processed_locomo.json"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(dataset):
    samples = set()
    require(isinstance(dataset, list) and dataset, "Empty dataset")
    for sample in dataset:
        cid = sample["sample_id"]
        require(re.fullmatch(r"conv-[0-9]+", cid) and cid not in samples, f"Invalid sample {cid}")
        samples.add(cid)
        require(sample["sessions"], f"{cid}: no sessions")
        speakers = {sample["speaker_a"], sample["speaker_b"]}
        for expected, session in enumerate(sample["sessions"], start=1):
            sid = session["session_id"]
            label = f"{cid} session {sid}"
            require(type(sid) is int and sid == expected, f"{label}: unexpected session order")
            require(isinstance(session["date_time"], str) and session["date_time"].strip(),
                    f"{label}: missing date")
            require(session["turns"], f"{label}: empty session")
            seen = set()
            for turn in session["turns"]:
                tid = turn["dia_id"]
                require(re.fullmatch(rf"D{sid}:[0-9]+", tid) and tid not in seen,
                        f"{label}: invalid or duplicate ID {tid}")
                seen.add(tid)
                require(turn["speaker"] in speakers and isinstance(turn["text"], str)
                        and turn["text"].strip(), f"{label}: invalid turn {tid}")


def prepare(raw):
    dataset = []
    for sample in raw:
        c = sample["conversation"]
        keys = sorted((k for k in c if re.fullmatch(r"session_\d+", k)),
                      key=lambda k: int(k.split("_")[1]))
        sessions = [dict(session_id=int(k.split("_")[1]), date_time=c[f"{k}_date_time"],
                         turns=c[k]) for k in keys]
        dataset.append(dict(sample_id=sample["sample_id"], speaker_a=c["speaker_a"],
                            speaker_b=c["speaker_b"], sessions=sessions, qa=sample["qa"]))
    validate(dataset)
    return dataset


def verified_dataset():
    data = read(OUTPUT_PATH)
    validate(data)
    require(data == prepare(read(INPUT_PATH)), "Processed dataset differs from original LoCoMo")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Never create a dataset")
    args = parser.parse_args()
    if not args.check and not OUTPUT_PATH.exists():
        with OUTPUT_PATH.open("x", encoding="utf-8") as out:
            json.dump(prepare(read(INPUT_PATH)), out, ensure_ascii=False, indent=2)
    data = verified_dataset()
    print(f"Verified {len(data)} samples, {sum(len(c['sessions']) for c in data)} sessions")
