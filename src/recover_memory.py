"""Stage evidence recovery outside the original run. Never write to memory_runs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import time

from memory_generation import (KINDS, MODEL, OPTIONS, atomic_save, export, fingerprint,
                               identity, inspect_sample, no_duplicate_fields, run_path,
                               validated_items, verify_manifest)
from memory_stats import PROMPTS
from prepare_dataset import ROOT, OUTPUT_PATH, read, require, verified_dataset

POLICY = "evidence-recovery-v1"
ACCEPTANCE = "original-structural-validation-v1"
MAX_ATTEMPTS = 2


def now():
    return datetime.now(timezone.utc).isoformat()


def once(path, value):
    if path.exists():
        require(read(path) == value, f"Immutable recovery record changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(path, value)


def checked(kind, cid, session, raw):
    """The only local repair is stable, per-item deduplication of existing IDs."""
    payload = json.loads(raw, object_pairs_hook=no_duplicate_fields)
    require(isinstance(payload, dict) and isinstance(payload.get("memories"), list),
            "Expected memories array")
    allowed = {t["dia_id"] for t in session["turns"]}
    changes = []
    for i, item in enumerate(payload["memories"]):
        require(isinstance(item, dict), "Expected object")
        ids = item.get("source_ids")
        require(isinstance(ids, list) and ids and
                all(isinstance(x, str) and x in allowed for x in ids),
                f"Invalid source_ids at item {i}: {ids}")
        unique = list(dict.fromkeys(ids))
        if unique != ids:
            changes.append(dict(index=i, before=ids, after=unique))
            item["source_ids"] = unique
    return validated_items(kind, cid, session, payload), changes


def feedback(base, session, attempt, error):
    valid = [t["dia_id"] for t in session["turns"]]
    return (base + "\nValidation feedback for the previous failed output "
            f"(recovery attempt {attempt}): {error[:300]}\n"
            f"Allowed source_ids for this session only: {json.dumps(valid)}\n"
            "Regenerate the complete memories array following the original rules. "
            "Preserve all supported facts. Cite only exact IDs from this list that "
            "support each item. Do not copy example IDs, guess IDs, cite metadata, "
            "or turn the session timestamp itself into a memory. "
            "Use each ID at most once per item. Return only the complete JSON object.")


def snapshot(run):
    return {str(p.relative_to(run)): sha256(p.read_bytes()).hexdigest()
            for p in run.rglob("*.json")}


def inspect_run(run, data, dataset_hash):
    verify_manifest(run, dataset_hash)
    settings = read(run/"manifest.json")
    batches, jobs = {}, {}
    for c in data:
        cid = c["sample_id"]
        for kind, build in PROMPTS.items():
            done = inspect_sample(run, kind, c, build)
            batches[cid,kind] = done
            for s in c["sessions"]:
                sid = s["session_id"]
                if sid in done:
                    continue
                name = f"{kind}-{cid}-{sid}"
                base = build(s)
                key = identity(kind,c,s,base)
                paths = sorted((run/"failures").glob(name+"-*.json"))
                require(paths, f"No failure provenance: {name}")
                log = read(paths[-1])
                require(log["identity"] == key, f"Wrong source/prompt: {name}")
                require(log["reason"].startswith(("Invalid source IDs:", "Duplicate evidence ID"))
                        and isinstance(log["response"],str), f"Not an evidence failure: {name}")
                jobs[name] = (key, s, base, paths[-1].name, log)
    return settings, batches, jobs


def attempt(folder, number, prompt, settings, chat):
    """Reserve before inference. Interrupted reservations consume budget on restart."""
    req = folder/f"request-{number}.json"
    res = folder/f"response-{number}.json"
    params = dict(model=MODEL, options=OPTIONS.copy(), format="json",
                  messages=[dict(role="user",content=prompt)])
    inputs = dict(policy=POLICY, model_digest=settings["model_digest"], request=params,
                  prompt_hash=fingerprint(prompt), attempt=number)
    if req.exists():
        require(read(req)["inputs"] == inputs, "Recovery request changed")
        if not res.exists():
            return None, "Interrupted attempt without a committed response"
        record = read(res)
        checksum = record.pop("checksum")
        require(checksum == fingerprint(record) and record["request_hash"] == fingerprint(read(req)),
                "Recovery response checksum/identity mismatch")
    else:
        require(not res.exists(), "Unbound recovery response")
        if chat is None:
            return None, None
        once(req,dict(inputs=inputs,started=now()))
        start = time.monotonic()
        record = dict(request_hash=fingerprint(read(req)),raw=None,error=None)
        try:
            r = chat(**params)
            record.update(raw=r.message.content,done=r.done,done_reason=r.done_reason,
                          prompt_eval_count=r.prompt_eval_count,eval_count=r.eval_count)
            require(r.done and r.done_reason=="stop" and isinstance(r.message.content,str),
                    "Incomplete response")
            require(isinstance(r.prompt_eval_count,int) and isinstance(r.eval_count,int)
                    and 0 < r.prompt_eval_count and 0 < r.eval_count
                    and r.prompt_eval_count+r.eval_count < OPTIONS["num_ctx"],
                    "Missing counts or possible overflow")
        except Exception as exc:
            record["error"] = str(exc) or type(exc).__name__
        record.update(finished=now(), elapsed_seconds=time.monotonic()-start)
        once(res,dict(**record,checksum=fingerprint(record)))
    return record["raw"], record["error"]


def recover(folder, job, settings, chat=None, *, replay=False):
    key, session, base, filename, log = job
    kind, cid = key["memory_type"], key["sample_id"]
    raw = log["response"]
    prior = json.loads(raw, object_pairs_hook=no_duplicate_fields)["memories"]
    old = Counter(item["content"] for item in prior)
    error = None
    for n in range(MAX_ATTEMPTS+1):
        if n:
            prompt = feedback(base,session,n,error)
            raw, error = attempt(folder,n,prompt,settings,chat)
            if raw is None and error is None:
                return None
            if error:
                continue
        try:
            items, edits = checked(kind,cid,session,raw)
        except ValueError as exc:
            error = str(exc)
            if n:
                rejected = folder/f"rejected-{n}.json"
                detail = dict(reason=error,raw_hash=fingerprint(raw))
                if replay:
                    require(read(rejected)==detail, "Rejection record mismatch")
                else:
                    once(rejected,detail)
            continue
        new = Counter(m["content"] for m in items)
        candidate = dict(identity=key,policy=POLICY,original_log=filename,
                         original_hash=fingerprint(log), attempt=n, raw_hash=fingerprint(raw),
                         method="feedback_regeneration" if n else "valid_id_deduplication",
                         deduplication=edits, original_memories=prior, memories=items,
                         removed_or_reworded=list((old-new).elements()),
                         added_or_reworded=list((new-old).elements()),turns=session["turns"])
        require(n or edits, "No duplicate found in failure")
        if replay:
            require(read(folder/"review.json")==candidate, "Staged review mismatch")
        else:
            once(folder/"review.json",candidate)
        return candidate
    print(f"{folder.name}: exhausted {MAX_ATTEMPTS} attempts: {error}")
    return None


def publish(root, data, batches, candidates, approval, verify_only):
    digest = fingerprint(dict(manifest=read(root/"manifest.json"),candidates=candidates))
    if not approval and not verify_only:
        print(f"Review all review.json files before approving: {digest}")
        return
    out = root/"exports"
    affected = sorted({r["identity"]["sample_id"] for r in candidates.values()})
    receipt = dict(approved_digest=digest, policy=POLICY, acceptance=ACCEPTANCE,
                   recovered=sorted(candidates), sensitivity_exclude=affected,
                   semantic_quality_gate=False)
    if verify_only:
        require(read(out/"approval.json")==receipt, "Missing or inconsistent approval")
    else:
        require(approval == digest, "Approval does not match current recovery review")
        if (out/"approval.json").exists():
            require(read(out/"approval.json")==receipt, "Different existing approval")
    sessions = {(c["sample_id"],s["session_id"]):s for c in data for s in c["sessions"]}
    for r in candidates.values():
        k = r["identity"]
        dest = batches[k["sample_id"],k["memory_type"]]
        require(k["session_id"] not in dest, "Refusing to replace committed session")
        # No further normalization, ID repair or semantic filtering at publication.
        items = validated_items(k["memory_type"], k["sample_id"],
                                sessions[k["sample_id"],k["session_id"]], r)
        require(items == r["memories"], "Candidate schema mismatch")
        dest[k["session_id"]] = items
    paths = set()
    pools = {}
    for c in data:
        cid = c["sample_id"]
        for kind in KINDS:
            done = batches[cid,kind]
            require(set(done)=={s["session_id"] for s in c["sessions"]}, "Incomplete session set")
            expected = export(kind,c,done)
            path = out/cid/f"{kind}.json"
            if not verify_only:
                once(path,expected)
            actual = read(path)
            require(actual==expected, f"Export mismatch: {path}")
            pools.setdefault(cid,{})[kind] = actual["memories"]
            paths.add(path)
    require(paths==set(out.glob("conv-*/*.json")), "Unexpected exports")
    if not verify_only:
        once(out/"approval.json",receipt)
    for kind in KINDS:
        print(kind, sum(len(batches[c["sample_id"],kind]) for c in data), "sessions",
              sum(len(group[kind]) for group in pools.values()), "memories")
    print(f"Verified {sum(map(len,batches.values()))} session records, {len(paths)} exports in {out}")
    return pools, receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate",action="store_true")
    mode.add_argument("--approve",metavar="REVIEW_SHA256")
    mode.add_argument("--verify",action="store_true")
    args = parser.parse_args(argv)
    run = run_path(args.run_id)
    root = ROOT/"results/memory_recovery"/args.run_id/POLICY
    data = verified_dataset()
    with (run/".lock").open("rb") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        settings,batches,jobs = inspect_run(run,data,sha256(OUTPUT_PATH.read_bytes()).hexdigest())
        manifest = dict(base=args.run_id,settings=settings,policy=POLICY,inputs=snapshot(run),
                        missing=sorted(jobs),max_feedback_attempts=MAX_ATTEMPTS)
        if args.verify or args.approve:
            require(read(root/"manifest.json")==manifest, "Inconsistent baseline")
        else:
            once(root/"manifest.json",manifest)
        chat = None
        if args.generate:
            from ollama import Client
            client = Client(host="http://127.0.0.1:11434")
            require(any(m.model==MODEL and m.digest==settings["model_digest"]
                        for m in client.list().models),"Model digest changed")
            chat = client.chat
        candidates = {}
        for name,job in jobs.items():
            result = recover(root/name,job,settings,chat,replay=bool(args.verify or args.approve))
            if result:
                candidates[name] = result
                print(name,result["method"],"attempt",result["attempt"],
                      "removed/reworded",len(result["removed_or_reworded"]))
            else:
                print(name,"PENDING")
        require(snapshot(run)==manifest["inputs"], "Base files changed")
        print(f"Unchanged base: {sum(map(len,batches.values()))}; staged: {len(candidates)}/{len(jobs)}")
        if candidates.keys()!=jobs.keys():
            if args.generate or args.approve or args.verify:
                raise SystemExit("Unresolved sessions. No export.")
            return
        return publish(root,data,batches,candidates,args.approve,args.verify)


if __name__ == "__main__":
    main()
