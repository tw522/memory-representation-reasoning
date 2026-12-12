"""Compute mechanical metrics only. Draft packets are blocked until reference approval."""
import csv
import sys
from collections import Counter
from statistics import mean
from pathlib import Path
import locomo_f1 as f
from prepare_scoring import (ROOT, DATA, TYPES, LABELS, FIELDS, read, save, check, digest,
                             identity, index_results, write_packets, new_dir, make_packet)

ANS = ROOT/'results/qa_runs/recovered-batch/formal-v1/answers.json'
AFFECTED = {'conv-26','conv-30','conv-47','conv-48','conv-50'}


def draft(rows):
    turns = {}
    for s in read(DATA):
        c = s['conversation']
        turns[s['sample_id']] = {t['dia_id']: (t,c[k+'_date_time'])
            for k,v in c.items() if isinstance(v,list) for t in v}
    counts = Counter(map(identity,rows))
    keys = {}
    for r in rows:
        cid, idx = r['sample_id'],r['qa_index']
        q = f'{cid}:{idx}'
        sources, media, missing = [], [], []
        for eid in dict.fromkeys(r['gold_evidence']):
            if eid not in turns[cid]:
                missing.append(eid)
                continue
            t,date = turns[cid][eid]
            sources.append(dict(id=eid,speaker=t['speaker'],text=t['text'],date_time=date))
            if 'img_url' in t or 'blip_caption' in t:
                media.append(eid)
        def reference(answer):
            return dict(answer=answer,eligible=None,basis='',
                        **{k:'' if k=='temporal_precision' else [] for k in FIELDS})
        keys[q] = dict(id=q,sample_id=cid,qa_index=idx,question=r['question'],category=r['category'],
            original=r['gold_answer'],original_evidence=r['gold_evidence'],sources=sources,
            unavailable_multimodal=media,unresolved_ids=missing,repeated_text=counts[identity(r)]>1,
            disputes=[],review_note='',review_record='',status='provisional',
            O=reference(r['gold_answer']),V=reference(None))
    return keys


def summarize(group):
    valid = [r for r in group if r['valid']]
    def macro(k):
        return mean(r[k]/r['gold'] for r in valid) if valid else None
    return dict(n=len(group),f1=mean(r['f1'] for r in group),valid_ids=len(valid),
                stored_macro=macro('stored'),retrieval_macro=macro('retrieved'),
                entries=mean(r['entries'] for r in group),tokens=mean(r['tokens'] for r in group),
                utilization=mean(r['tokens']/256 for r in group))


def main(root):
    audit = read(root/'audit.json')
    check(digest(ANS)==audit['answers'],'changed aggregate')
    rows = read(ANS)
    keys = draft(rows[::3])
    records = index_results(rows,keys)
    metrics = read(root/'coverage.json')
    scores = f.benchmark([dict(category=r['category'],answer=r['gold_answer'],
                               prediction=r['generated_answer']) for r in rows])
    for r,(q,m),score in zip(metrics,records,scores,strict=True):
        check((r['question_id'],r['memory_type'])==(q,m),'order')
        r.update(f1=score,valid=bool(r['gold']) and not keys[q]['unresolved_ids'])
        if not r['valid']:
            r['stored']=r['retrieved']=None
    out = new_dir(root/'evaluation')
    save(out/'mechanical.json',dict(evaluator=digest(f.SOURCE),answers=audit['answers'],
        python=sys.version.split()[0],numpy=f.np.__version__,regex=f.regex.__version__,
        nltk=f.nltk.__version__,records=metrics))
    table = []
    for scope in ['full','without_recovery_conversations']:
        for m in TYPES:
            for c,label in [(None,'All'),*LABELS.items()]:
                group = [r for r in metrics if r['memory_type']==m and (not c or r['category']==c)
                         and (scope=='full' or keys[r['question_id']]['sample_id'] not in AFFECTED)]
                table.append(dict(scope=scope,memory=m,category=label,**summarize(group)))
    with (out/'summary.csv').open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    keyfile = out/'pending_keys.json'
    save(keyfile,dict(phase='formal',version='draft-1',questions=list(keys.values())))
    folder = out/'pending_not_for_scoring'
    mapping = write_packets(ANS,keyfile,folder,42,'O','formal',keys,records)
    orders = []
    for who in 'AB':
        path = folder/f'evaluator_{who}.json'
        packets = read(path)
        ids = [p['answer_id'] for p in packets]
        check(len(ids)==len(set(ids))==len(records) and set(ids)==set(mapping),'ID coverage')
        for p in packets:
            pair = mapping[p['answer_id']]
            q,m = pair['question_id'],pair['memory_type']
            check(p==make_packet(keys[q],records[q,m],p['answer_id'],'O'),'masked mismatch')
        orders.append(ids)
    check(orders[0]!=orders[1],'identical orders')
    save(out/'verification.json',dict(verified_per_evaluator=len(records),
        repeated_text_questions=sum(k['repeated_text'] for k in keys.values()),
        invalid={q:k['unresolved_ids'] for q,k in keys.items() if k['unresolved_ids']},
        multimedia_questions=sum(bool(k['unavailable_multimodal']) for k in keys.values()),
        pending=len(keys), scores_assigned=0))


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'evaluation/formal-v1')
