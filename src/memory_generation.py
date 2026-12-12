"""Session-transactional LoCoMo memory generation. Default mode is offline."""
import argparse
import fcntl
import json
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from prepare_dataset import ROOT, OUTPUT_PATH, read, require, verified_dataset

DEFAULT_RUN = ROOT / "results/memory_runs"
KINDS = ("atomic", "event", "summary")
MODEL = "qwen2.5:7b"
OPTIONS = {"temperature": 0, "num_ctx": 4096}
SCHEMA = 1


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def atomic_save(path, record):
    """Publish only a fully synced file. Caller holds the run lock."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(record, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validated_items(kind, cid, session, payload):
    require(isinstance(payload, dict), "Expected a JSON object")
    items = payload.get("memories")
    require(isinstance(items, list) and items, "Empty or missing memories")
    require(kind != "summary" or len(items) == 1, "Expected exactly one session summary")
    valid = {t["dia_id"] for t in session["turns"]}
    identity = dict(sample_id=cid, session_id=session["session_id"],
                    date_time=session["date_time"])
    memories = []
    for item in items:
        require(isinstance(item, dict), "Invalid memory object")
        for k,v in {**identity, "memory_type":kind}.items():
            if k in item:
                require(type(item[k]) is type(v) and item[k] == v, f"Conflicting {k}")
        content = item.get("content")
        ids = item.get("source_ids")
        require(isinstance(content, str) and content.strip(), "Empty or non-text memory")
        require(isinstance(ids, list) and ids and
                all(isinstance(i,str) and i in valid for i in ids), f"Invalid source IDs: {ids}")
        require(len(ids) == len(set(ids)), "Duplicate evidence ID within a memory")
        memories.append(dict(**identity, content=content, source_ids=ids))
    return memories


def no_duplicate_fields(pairs):
    obj = dict(pairs)
    require(len(pairs) == len(obj), "Duplicate field in model response")
    return obj


def identity(kind, sample, session, prompt):
    return dict(sample_id=sample["sample_id"], memory_type=kind,
                session_id=session["session_id"], date_time=session["date_time"],
                source_hash=fingerprint(session), prompt_hash=fingerprint(prompt))


def inspect_sample(run, kind, sample, build_prompt):
    """Recheck every committed record, including evidence and provenance."""
    cid = sample["sample_id"]
    folder = run/cid/kind
    manifest = read(run/"manifest.json") if (run/"manifest.json").exists() else None
    if folder.exists():
        require(manifest, "Missing run manifest")
        check_prompt(run, kind, build_prompt, create=False)
    expected = {f"{s['session_id']}.json" for s in sample["sessions"]}
    require({p.name for p in folder.glob("*.json")} <= expected, f"{folder}: unexpected session")
    done = {}
    for session in sample["sessions"]:
        sid = session["session_id"]
        path = folder/f"{sid}.json"
        if not path.exists():
            continue
        record = read(path)
        checksum = record.pop("sha256")
        require(fingerprint(record) == checksum, f"{path}: checksum mismatch")
        require(record["manifest_hash"] == fingerprint(manifest), f"{path}: wrong run settings")
        expected_id = identity(kind, sample, session, build_prompt(session))
        require(record["identity"] == expected_id, f"{path}: source, prompt or identity changed")
        items = validated_items(kind, cid, session, record)
        require(items == record["memories"], f"{path}: schema mismatch")
        done[sid] = items
    target = run/cid/f"{kind}.json"
    if target.exists():
        require(len(done) == len(expected) and read(target) == export(kind, sample, done),
                f"{target}: export disagrees with checkpoints")
    return done


def export(kind, sample, done):
    order = [s["session_id"] for s in sample["sessions"]]
    return dict(schema_version=SCHEMA, memory_type=kind, sample_id=sample["sample_id"],
                completed_sessions=order, memories=[m for sid in order for m in done[sid]])


def settings(dataset_hash, model_digest):
    return dict(schema_version=SCHEMA, dataset_sha256=dataset_hash, model=MODEL,
                model_digest=model_digest, options=OPTIONS.copy(), format="json")


def check_prompt(run, kind, build_prompt, create):
    # Detect template changes even when resuming on a different conversation.
    probe = {"date_time":"DATE","turns":[{"speaker":"NAME","dia_id":"D1:1","text":"TEXT"}]}
    path = run/f"{kind}-template.json"
    signature = {"prompt_sha256": fingerprint(build_prompt(probe))}
    if path.exists():
        require(read(path) == signature, f"{kind} prompt changed. Use a new run ID.")
    elif create:
        require(not any(run.glob(f"conv-*/{kind}")), "Missing template signature")
        atomic_save(path, signature)
    else:
        raise ValueError("Missing template signature")


def run_path(name):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name), "Use a simple run ID")
    return DEFAULT_RUN/name


def verify_manifest(run, dataset_hash, model_digest=None):
    path = run/"manifest.json"
    if path.exists():
        manifest = read(path)
        require(manifest == settings(dataset_hash, model_digest or manifest["model_digest"])
                and manifest["model_digest"], "Run configuration or model changed. Use a new run ID.")
    else:
        require(not any(run.glob("conv-*")), "Checkpoints without a manifest")
        if model_digest:
            atomic_save(path, settings(dataset_hash, model_digest))


def generate(run, samples, kind, build_prompt, dataset_hash, model_digest, chat,
             limit=None, keep_going=False):
    require(kind in KINDS and model_digest, "Missing model digest or invalid kind")
    run.mkdir(parents=True, exist_ok=True)
    attempts = failures = 0
    with (run/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_manifest(run, dataset_hash, model_digest)
        check_prompt(run, kind, build_prompt, create=True)
        manifest_hash = fingerprint(read(run/"manifest.json"))
        for sample in samples:
            cid = sample["sample_id"]
            folder = run/cid/kind
            folder.mkdir(parents=True, exist_ok=True)
            done = inspect_sample(run, kind, sample, build_prompt)
            for session in sample["sessions"]:
                sid = session["session_id"]
                if sid in done:
                    continue
                if limit is not None and attempts >= limit:
                    return attempts, failures
                prompt = build_prompt(session)
                key = identity(kind, sample, session, prompt)
                attempts += 1
                print(f"{kind} {cid} session {sid}", flush=True)
                start = time.monotonic()
                raw = None
                try:
                    response = chat(model=MODEL, messages=[{"role":"user","content":prompt}],
                                    format="json", options=OPTIONS.copy())
                    raw = response.message.content
                    require(response.done and response.done_reason == "stop",
                            f"Incomplete response: {response.done_reason}")
                    counts = (response.prompt_eval_count, response.eval_count)
                    if None not in counts:
                        require(sum(counts) < OPTIONS["num_ctx"], "Possible context overflow")
                    payload = json.loads(raw, object_pairs_hook=no_duplicate_fields)
                    items = validated_items(kind, cid, session, payload)
                except Exception as exc:
                    failures += 1
                    errors = run/"failures"
                    errors.mkdir(exist_ok=True)
                    atomic_save(errors/f"{kind}-{cid}-{sid}-{time.time_ns()}.json",
                                dict(identity=key, reason=str(exc), response=raw))
                    print(f"Uncommitted: {exc}", flush=True)
                    if not keep_going:
                        raise
                    continue
                record = dict(identity=key, memories=items, manifest_hash=manifest_hash,
                              timestamp=datetime.now(timezone.utc).isoformat(),
                              elapsed_seconds=time.monotonic()-start,
                              prompt_eval_count=counts[0], eval_count=counts[1])
                atomic_save(folder/f"{sid}.json", dict(**record, sha256=fingerprint(record)))
                done[sid] = items
            target = run/cid/f"{kind}.json"
            if len(done) == len(sample["sessions"]) and not target.exists():
                atomic_save(target, export(kind, sample, done))
    return attempts, failures


def main(kind, build_prompt):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sample", action="append", help="Repeat for a subset. Default: all.")
    parser.add_argument("--limit", type=int, help="Max new session calls for this invocation")
    parser.add_argument("--keep-going", action="store_true", help="Log failed sessions and proceed")
    parser.add_argument("--generate", action="store_true", help="Allow local Ollama calls")
    parser.add_argument("--estimate-tokens", action="store_true", help="Use cached tokenizer only")
    args = parser.parse_args()
    require(args.limit is None or args.limit > 0, "Limit must be positive")
    data = verified_dataset()
    ids = {s["sample_id"] for s in data}
    require(not args.sample or set(args.sample) <= ids, "Unknown conversation")
    samples = [s for s in data if not args.sample or s["sample_id"] in args.sample]
    run = run_path(args.run_id)
    dataset_hash = sha256(OUTPUT_PATH.read_bytes()).hexdigest()
    verify_manifest(run, dataset_hash)
    if (run/f"{kind}-template.json").exists():
        check_prompt(run, kind, build_prompt, create=False)
    pending = []
    for sample in samples:
        done = inspect_sample(run, kind, sample, build_prompt)
        sessions = sample["sessions"]
        print(f"{sample['sample_id']} {kind}: {len(done)}/{len(sessions)} committed")
        pending.extend(build_prompt(s) for s in sessions if s["session_id"] not in done)
    print(f"Remaining: {len(pending)} sessions")
    if args.estimate_tokens and pending:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
        counts = [len(tokenizer.encode(p, add_special_tokens=False)) for p in pending]
        print(f"User prompt only: {sum(counts)} tokens, max {max(counts)}")
    if not args.generate:
        return
    from ollama import Client
    client = Client(host="http://127.0.0.1:11434")
    digest = next((m.digest for m in client.list().models if m.model == MODEL), None)
    count, errors = generate(run, samples, kind, build_prompt, dataset_hash, digest,
                             client.chat, args.limit, args.keep_going)
    print(f"Calls: {count}, failed: {errors}")
    if errors:
        raise SystemExit(1)
