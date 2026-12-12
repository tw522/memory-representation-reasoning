"""Conversation-scoped memory loading and stable keyword overlap ranking."""
import argparse
import re
from hashlib import sha256

from memory_generation import KINDS, inspect_sample, run_path, verify_manifest
from memory_stats import PROMPTS
from prepare_dataset import OUTPUT_PATH, read, require, verified_dataset

METHOD = "lowercase-unique-word-overlap/stable-v1"


def load_pools(run, sample, sessions=None):
    """Partial checkpoints are only allowed when explicitly selecting smoke sessions."""
    verify_manifest(run, sha256(OUTPUT_PATH.read_bytes()).hexdigest())
    pools = {}
    for kind in KINDS:
        done = inspect_sample(run, kind, sample, PROMPTS[kind])
        if sessions is None:
            path = run/sample["sample_id"]/f"{kind}.json"
            require(path.is_file(), f"Missing complete export: {path}")
            pools[kind] = read(path)["memories"]
        else:
            require(sessions and set(sessions) <= done.keys(), f"Missing {kind} smoke sessions")
            pools[kind] = [m for s in sorted(set(sessions)) for m in done[s]]
    return pools


def tokenize(text):
    return set(re.findall(r"\b\w+\b", text.lower()))


def rank(question, sample_id, memories):
    words = tokenize(question)
    scored = []
    for index, m in enumerate(memories):
        require(m["sample_id"] == sample_id, "Cross-conversation retrieval")
        scored.append((len(words & tokenize(m["content"])), index, m))
    return sorted(scored, key=lambda entry: entry[0], reverse=True)


def example():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True)
    p.add_argument("--sample", required=True)
    p.add_argument("--qa-index", type=int, required=True)
    p.add_argument("--smoke-session", type=int)
    p.add_argument("--budget", type=int)
    args = p.parse_args()
    sample = next(s for s in verified_dataset() if s["sample_id"] == args.sample)
    sessions = [args.smoke_session] if args.smoke_session is not None else None
    return args, sample["qa"][args.qa_index]["question"], load_pools(run_path(args.run_id), sample, sessions)


if __name__ == "__main__":
    args, question, pools = example()
    for kind, pool in pools.items():
        print(kind, rank(question, args.sample, pool)[:3])
