"""Offline by default. One batch uses one immutable selection and memory snapshot."""
import argparse
from collections import Counter
import fcntl
import platform
import re
import time
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version

from answer import PROMPT_VERSION, SYSTEM, answer, request
from memory_generation import KINDS, MODEL, OPTIONS, atomic_save, fingerprint, run_path
from prepare_dataset import ROOT, OUTPUT_PATH, read, require, verified_dataset
from retrieve import METHOD, load_pools
from retrieve_budget import TOKENIZER, REVISION, POLICY, counter, retrieve
from recover_memory import main as recovery_cli

CATEGORIES = {1:"Multi-hop", 2:"Temporal", 4:"Factual"}
FORMAL = read(ROOT/"config/formal-v1.json")


def benchmark_pairs(data):
    """Two existing calibration questions per category, selected in dataset order."""
    pilot = {(r["sample_id"], r["question"]) for r in read(ROOT/"results/evaluation_pilot.json")}
    grouped = {category: [] for category in CATEGORIES}
    for sample in data:
        for i, qa in enumerate(sample["qa"]):
            if (sample["sample_id"], qa["question"]) in pilot:
                grouped[qa["category"]].append((sample["sample_id"], i))
    require(all(len(group)>=2 for group in grouped.values()), "Incomplete calibration selection")
    return [pair for group in grouped.values() for pair in group[:2]]


def select(data, sample_ids, questions, smoke):
    by_id = {s["sample_id"]:s for s in data}
    require(not (questions and sample_ids), "Select samples or specific questions")
    require(not smoke or questions, "Smoke mode requires explicit questions")
    if questions:
        pairs = [(q.split(":")[0],int(q.split(":")[1])) for q in questions
                 if re.fullmatch(r"conv-\d+:\d+",q)]
        require(len(pairs)==len(questions), "Expected conv-N:zero-based-index")
    else:
        require(not sample_ids or set(sample_ids)<=by_id.keys(), "Unknown sample")
        pairs = [(cid,i) for cid,s in by_id.items() if not sample_ids or cid in sample_ids
                 for i,q in enumerate(s["qa"]) if q["category"] in CATEGORIES]
    calibration = {(r["sample_id"],r["question"]) for r in read(ROOT/"results/evaluation_pilot.json")}
    chosen = []
    for cid,i in pairs:
        require(cid in by_id and i < len(by_id[cid]["qa"]), "Unknown question")
        q = by_id[cid]["qa"][i]
        require(q["category"] in CATEGORIES, "Unsupported category")
        if not smoke and ((cid,q["question"]) in calibration or [cid,i] in FORMAL["exclusions"]["smoke"]):
            require(not questions, "Calibration or exposed smoke item excluded")
            continue
        chosen.append((cid,i))
    require(chosen and len(set(chosen))==len(chosen), "Empty or duplicate selection")
    return chosen


def validate_formal(args, samples, pairs, receipt):
    f = FORMAL
    require(args.recovered and not (args.sample or args.question or args.smoke_session or args.benchmark)
            and args.run_id == f["run_id"] and args.budget == f["budget"] and args.reserve == f["reserve"],
            "formal-v1 requires all approved recovered conversations and fixed settings")
    require(receipt["approved_digest"] == f["approval_digest"] and
            sha256(OUTPUT_PATH.read_bytes()).hexdigest() == f["dataset_sha256"],
            "Changed formal inputs")
    require(MODEL == f["model"] and OPTIONS == f["options"] and list(KINDS)==f["representations"]
            and {str(k):v for k,v in CATEGORIES.items()}==f["categories"], "Formal settings changed")
    counts = Counter(CATEGORIES[samples[c]["qa"][i]["category"]] for c,i in pairs)
    require(counts == f["by_category"] and set(c for c,_ in pairs)==set(f["conversations"])
            and len(pairs)==f["questions"] and len(pairs)*len(KINDS)==f["responses"]
            and fingerprint(pairs)==f["selection_sha256"], "Formal selection changed")


def make_row(cid, index, qa, kind, pool, budget, reserve, count):
    row = dict(sample_id=cid, qa_index=index, question=qa["question"],
               reasoning_type=CATEGORIES[qa["category"]], category=qa["category"],
               gold_answer=qa["answer"], gold_evidence=qa["evidence"], memory_type=kind)
    row.update(retrieve(qa["question"],cid,pool,budget,count))
    row.update(request(qa["question"],row["context"],count,reserve))
    return row


def execute(folder, config, pairs, samples, pools, count, chat):
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = folder/"manifest.json"
        if manifest.exists():
            require(read(manifest)==config, "Run inputs changed. Use a fresh batch ID.")
        else:
            require(not any(folder.glob("*.json")), "Unbound checkpoints")
            atomic_save(manifest, config)
        signature = fingerprint(config)
        rows = []
        for cid,i in pairs:
            for kind in KINDS:
                stem = f"{cid}-{i}-{kind}"
                path = folder/(stem+".json")
                row = dict(config_hash=signature, mode=config["mode"], sample_id=cid,
                           qa_index=i, memory_type=kind)
                try:
                    row.update(make_row(cid,i,samples[cid]["qa"][i],kind,pools[cid][kind],
                                        config["budget"],config["reserve"],count))
                    require(row["retrieved_count"] > 0,
                            "No whole entry fits. Inspect the budget before issuing a memory-free request.")
                    if path.exists():
                        saved = read(path)
                        checksum = saved.pop("sha256")
                        require(checksum == fingerprint(saved) and all(saved[k]==v for k,v in row.items())
                                and saved["generated_answer"].strip(), f"Invalid checkpoint {stem}")
                        row = saved
                    else:
                        start = time.monotonic()
                        row["timestamp"] = datetime.now(timezone.utc).isoformat()
                        answer(row, chat)
                        row["elapsed_seconds"] = time.monotonic()-start
                        atomic_save(path,dict(**row,sha256=fingerprint(row)))
                        print(stem, row["used_tokens"],row["prompt_eval_count"],row["generated_answer"],flush=True)
                except Exception as exc:
                    failed = folder/"failures"
                    failed.mkdir(exist_ok=True)
                    atomic_save(failed/f"{stem}-{time.time_ns()}.json",dict(error=str(exc),record=row))
                    raise
                rows.append(row)
        target = folder/"answers.json"
        if target.exists():
            require(read(target)==rows, "Aggregate differs from checkpoints")
        else:
            atomic_save(target,rows)
        return rows


def progress(folder, pairs):
    """Count only committed checkpoints bound to this selection, never failure logs."""
    manifest = folder/"manifest.json"
    paths = list(folder.glob("conv-*.json"))
    require(not paths or manifest.is_file(), "Missing run manifest")
    counts = Counter()
    if manifest.exists():
        config = read(manifest)
        require(config.get("formal") == FORMAL and config["selection"]==[list(p) for p in pairs],
                "Different formal batch")
        signature = fingerprint(config)
        allowed = set(pairs)
        for path in paths:
            row = read(path)
            checksum = row.pop("sha256")
            cid,i,kind = row["sample_id"],row["qa_index"],row["memory_type"]
            require(checksum==fingerprint(row) and row["config_hash"]==signature
                    and (cid,i) in allowed and kind in KINDS and row["generated_answer"].strip()
                    and path.name==f"{cid}-{i}-{kind}.json", f"Invalid checkpoint {path}")
            counts[kind]+=1
    total = len(pairs)*len(KINDS)
    for kind in KINDS:
        print(f"{kind}: {counts[kind]}/{len(pairs)}")
    print(f"Committed {len(paths)}/{total}, remaining {total-len(paths)}, "
          f"historical failures {len(list((folder/'failures').glob('*.json')))}, "
          f"aggregate present: {(folder/'answers.json').is_file()}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",required=True)
    p.add_argument("--batch",required=True)
    p.add_argument("--sample",action="append")
    p.add_argument("--question",action="append")
    p.add_argument("--smoke-session",type=int,action="append")
    p.add_argument("--budget",type=int,required=True)
    p.add_argument("--reserve",type=int,required=True)
    p.add_argument("--generate",action="store_true")
    p.add_argument("--progress",action="store_true", help="Read-only formal checkpoint counts")
    p.add_argument("--recovered",action="store_true", help="Replay and verify independent approved exports")
    p.add_argument("--benchmark",action="store_true", help="Calibration questions only, separate outputs")
    args = p.parse_args()
    require(not args.progress or (args.batch==FORMAL["batch"] and not args.generate),
            "Progress is read-only for formal-v1")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.batch),"Unsafe batch ID")
    data = verified_dataset()
    samples = {s["sample_id"]:s for s in data}
    require(not (args.recovered and args.smoke_session), "Recovered exports require complete sessions")
    require(not args.benchmark or (args.recovered and not args.question and not args.sample),
            "Use --benchmark with --recovered and no custom selection")
    pairs = benchmark_pairs(data) if args.benchmark else select(data,args.sample,args.question,args.smoke_session)
    run = run_path(args.run_id)
    if args.recovered:
        pools, receipt = recovery_cli(["--run-id",args.run_id,"--verify"])
    else:
        pools = {cid:load_pools(run,samples[cid],args.smoke_session) for cid in sorted({c for c,_ in pairs})}
    if args.batch == FORMAL["batch"]:
        validate_formal(args,samples,pairs,receipt if args.recovered else {})
        if args.progress:
            progress(ROOT/"results/qa_runs/recovered-batch"/args.batch,pairs)
            return
    count = counter()
    if not args.generate:
        maximum = 0
        for cid,i in pairs:
            for kind in KINDS:
                row = make_row(cid,i,samples[cid]["qa"][i],kind,pools[cid][kind],
                               args.budget,args.reserve,count)
                require(row["retrieved_count"], f"No entry fits: {cid}/{i}/{kind}")
                maximum = max(maximum,row["prompt_tokens_estimate"])
                print(cid,i,kind,row["retrieved_count"],row["used_tokens"],row["prompt_tokens_estimate"])
        print(f"Preflight OK: {len(pairs)} questions, {len(pairs)*len(KINDS)} prompts, max {maximum} tokens")
        return
    from ollama import Client
    from urllib.request import urlopen
    import json
    host = "http://127.0.0.1:11434"
    client = Client(host=host)
    memory_config = read(run/"manifest.json")
    require(any(m.model==MODEL and m.digest==memory_config["model_digest"]
                for m in client.list().models),"Local model differs from generation run")
    with urlopen(host+"/api/version",timeout=5) as response:
        runtime = json.load(response)["version"]
    mode = "incomplete-memory-smoke" if args.smoke_session else "batch"
    if args.recovered:
        mode = "calibration-benchmark" if args.benchmark else "recovered-batch"
    config = dict(batch=args.batch, mode=mode, pipeline="qa-v2", run_id=args.run_id,
                  dataset="LoCoMo10",dataset_sha256=sha256(OUTPUT_PATH.read_bytes()).hexdigest(),
                  memory_config=memory_config, sessions=args.smoke_session, selection=[list(p) for p in pairs],
                  pool_hashes={cid:{k:fingerprint(v) for k,v in group.items()} for cid,group in pools.items()},
                  tokenizer=TOKENIZER, revision=REVISION, budget=args.budget, reserve=args.reserve,
                  method=METHOD,serialization=POLICY,model=MODEL,options=OPTIONS,system=SYSTEM,
                  prompt_version=PROMPT_VERSION,ollama_runtime=runtime,python=platform.python_version(),
                  packages={k:version(k) for k in ("ollama","transformers","tokenizers")})
    if args.recovered:
        config["recovery"] = receipt
    if args.batch == FORMAL["batch"]:
        config["formal"] = FORMAL
        config["pipeline"] = "qa-v3"
    folder = ROOT/"results/qa_runs"/mode/args.batch
    rows = execute(folder,config,pairs,samples,pools,count,client.chat)
    if args.benchmark:
        total = sum(r["elapsed_seconds"] for r in rows)
        full = len(select(data,None,None,None))*len(KINDS)
        print(f"{len(rows)} calibration calls: {total:.2f}s, projected {full} inference calls: "
              f"{total*full/len(rows)/3600:.2f}h excluding retrieval and I/O")


if __name__=="__main__":
    main()
