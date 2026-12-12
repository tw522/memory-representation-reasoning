"""Read-only replay of formal retrieval and serialization, without inference."""
from types import SimpleNamespace
import sys
from statistics import mean, median
import evaluate as e
from prepare_scoring import ROOT, read, check, digest, new_dir, save, TYPES

RUN = ROOT/'results/qa_runs/recovered-batch/formal-v1'
OUT = ROOT/'evaluation/formal-v1'


def stats(values):
    return dict(total=sum(values), mean=mean(values), median=median(values),
                min=min(values), max=max(values))


def coverage(gold, stored, retrieved):
    gold = set(gold)
    check(retrieved <= stored, "foreign retrieval")
    return dict(gold=len(gold), stored=len(gold & stored), retrieved=len(gold & retrieved))


def main(out):
    manifest = read(RUN/'manifest.json')
    samples = {s['sample_id']:s for s in e.verified_dataset()}
    pairs = e.select(list(samples.values()), None, None, None)
    pools, receipt = e.recovery_cli(['--run-id','locomo-v1','--verify'])
    e.validate_formal(SimpleNamespace(**manifest, recovered=True, sample=None, question=None,
                                    smoke_session=None, benchmark=False),samples,pairs,receipt)
    expected = dict(batch='formal-v1', mode='recovered-batch', pipeline='qa-v3',
        dataset='LoCoMo10', dataset_sha256=e.FORMAL['dataset_sha256'], sessions=None,
        formal=e.FORMAL, recovery=receipt, model=e.MODEL, options=e.OPTIONS,
        memory_config=read(e.run_path('locomo-v1')/'manifest.json'),
        selection=list(map(list,pairs)), tokenizer=e.TOKENIZER,revision=e.REVISION,
        method=e.METHOD,serialization=e.POLICY,system=e.SYSTEM,prompt_version=e.PROMPT_VERSION,
        pool_hashes={c:{m:e.fingerprint(v) for m,v in g.items()} for c,g in pools.items()})
    for k,v in expected.items():
        check(manifest[k]==v,k)
    excluded = [tuple(p) for group in e.FORMAL['exclusions'].values() for p in group]
    check(len(set(excluded))==16 and not set(excluded).intersection(pairs),'exclusions')
    rows = read(RUN/'answers.json')
    check(len(rows)==4284 and len(list(RUN.glob('*.json')))==4286,'file count')
    count = e.counter()
    storage, ids = {}, {}
    for m in TYPES:
        items = [item['content'] for g in pools.values() for item in g[m]]
        storage[m] = dict(n=len(items), words=stats([len(t.split()) for t in items]),
                          tokens=stats([count(t) for t in items]))
        for c,g in pools.items():
            ids[c,m] = {i for item in g[m] for i in item['source_ids']}
    signature = e.fingerprint(manifest)
    metrics = []
    for (c,i),m in ((p,m) for p in pairs for m in TYPES):
        stem = f'{c}-{i}-{m}'
        r = rows[len(metrics)]
        cp = read(RUN/(stem+'.json'))
        check(cp.pop('sha256')==e.fingerprint(cp) and cp==r,stem)
        base = e.make_row(c,i,samples[c]['qa'][i],m,pools[c][m],256,128,count)
        base.update(config_hash=signature,mode=manifest['mode'])
        check(all(r[k]==v for k,v in base.items()) and r['retrieved_count']>0,stem)
        check(r['prompt_eval_count']==r['prompt_tokens_estimate'] and r['done_reason']=='stop'
              and 0<r['eval_count']<=128 and r['generated_answer']==r['raw_response'].strip()
              and r['generated_answer'],stem)
        metrics.append(dict(question_id=f'{c}:{i}',memory_type=m,category=r['category'],
            entries=r['retrieved_count'],tokens=r['used_tokens'],
            **coverage(r['gold_evidence'],ids[c,m],set(r['evidence_ids']))))
    folder = new_dir(out)
    save(folder/'audit.json',dict(manifest=digest(RUN/'manifest.json'),answers=digest(RUN/'answers.json'),
         questions=len(pairs), verified=len(metrics), excluded=excluded, storage=storage))
    save(folder/'coverage.json',metrics)
    print(len(metrics),storage)


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else OUT)
