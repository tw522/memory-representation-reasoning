"""Run only the original offline LoCoMo F1 functions, without model imports."""
import argparse
import ast
import sys
from collections import Counter

import nltk
import numpy as np
import regex
import string
from nltk.stem import PorterStemmer

from prepare_scoring import ROOT, LABELS, TYPES, digest, index_results, inputs, load_keys, new_dir, read, save

SOURCE = ROOT / "data/locomo/task_eval/evaluation.py"


def original():
    tree = ast.parse(SOURCE.read_text())
    names = {"normalize_answer", "f1_score", "f1", "eval_question_answering"}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in functions} != names:
        raise RuntimeError("LoCoMo API changed")
    ns = dict(np=np, regex=regex, string=string, Counter=Counter, ps=PorterStemmer())
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), "exec"), ns)
    return ns["eval_question_answering"]


def benchmark(rows):
    values, _, _ = original()(rows)
    return [float(round(value, 3)) for value in values]


def cells(rows, field):
    out = {}
    for m in TYPES:
        out[m] = {}
        for c, label in LABELS.items():
            values = [r[field] for r in rows if r["category"] == c and r["memory_type"] == m]
            out[m][label] = dict(n=len(values), average=round(sum(values)/len(values),3) if values else None)
    return out


def calculate(keyfile, results, output):
    phase, keys = load_keys(keyfile)
    records = index_results(read(results), keys)
    pairs = list(records)
    items = [dict(category=keys[q]["category"], answer=keys[q]["original"],
                  prediction=records[q,m]) for q,m in pairs]
    scores = benchmark(items)
    rows = [dict(question_id=q, memory_type=m, category=keys[q]["category"], f1=value)
            for (q,m),value in zip(pairs,scores,strict=True)]
    folder = new_dir(output)
    for label, group in [("mechanical",rows), ("matched",[r for r in rows if keys[r["question_id"]]["O"]["eligible"]])]:
        save(folder/f"{label}.json", dict(phase=phase, mode=label, reference="original",
             evaluator_sha256=digest(SOURCE), results_sha256=digest(results), keys_sha256=digest(keyfile),
             python=sys.version.split()[0], nltk=nltk.__version__, numpy=np.__version__, regex=regex.__version__,
             n=len(group), mean=round(sum(r["f1"] for r in group)/len(group),3) if group else None,
             cells=cells(group,"f1"), records=group))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    args = p.parse_args()
    calculate(args.keys, args.results, args.out)
