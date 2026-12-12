"""Legacy word counts or validated per-conversation statistics for a generation run."""
import argparse
from hashlib import sha256
from statistics import mean

import generate_atomic
import generate_event
import generate_summary
from memory_generation import inspect_sample, run_path, verify_manifest
from prepare_dataset import ROOT, OUTPUT_PATH, read, verified_dataset

PROMPTS = {"atomic": generate_atomic.build_prompt, "event": generate_event.build_prompt,
           "summary": generate_summary.build_prompt}


def report(label, memories):
    lengths = [len(item["content"].split()) for item in memories]
    if lengths:
        print(f"{label}: memories={len(lengths)}, words={sum(lengths)}, "
              f"mean={mean(lengths):.2f}, min={min(lengths)}, max={max(lengths)}")
    else:
        print(f"{label}: no committed entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", help="Omit to report the existing conv-26 pilot")
    args = parser.parse_args()
    if not args.run_id:
        for kind in PROMPTS:
            report("pilot "+kind, read(ROOT/"results"/f"{kind}_all_sessions.json")["memories"])
        return
    run = run_path(args.run_id)
    data = verified_dataset()
    verify_manifest(run, sha256(OUTPUT_PATH.read_bytes()).hexdigest())
    for kind, prompt in PROMPTS.items():
        all_items = []
        complete = 0
        for sample in data:
            done = inspect_sample(run, kind, sample, prompt)
            cid = sample["sample_id"]
            exported = (run/cid/f"{kind}.json").exists()
            complete += exported
            items = [m for batch in done.values() for m in batch]
            report(f"{cid} {kind} {len(done)}/{len(sample['sessions'])} exported={exported}", items)
            all_items.extend(items)
        report(f"{kind} ({complete}/{len(data)} exports, includes partial checkpoints)", all_items)


if __name__ == "__main__":
    main()
