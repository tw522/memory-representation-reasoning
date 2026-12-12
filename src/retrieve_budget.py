"""Serialize complete entries before measuring each candidate block."""
import json
import re
from datetime import datetime
from functools import lru_cache

from prepare_dataset import require
from retrieve import rank, example

TOKENIZER = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
POLICY = "session-iso8601-brackets-lf-v1"


def counter():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=REVISION, local_files_only=True)

    @lru_cache(maxsize=8192)
    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))
    return count


def iso(value):
    if value is None or value == "":
        return "missing"
    if not isinstance(value,str):
        return "invalid"
    try:
        if " on " in value:
            # LoCoMo dates use English names even on non-English systems.
            parts = re.fullmatch(r"(\d{1,2}):(\d{2}) (am|pm) on (\d{1,2}) ([A-Za-z]+), (\d{4})",
                                 value, re.I)
            if not parts:
                return "invalid"
            h, minute, meridian, day, month, year = parts.groups()
            months = "january february march april may june july august september october november december".split()
            if not 1 <= int(h) <= 12:
                return "invalid"
            hour = int(h)%12 + 12*(meridian.lower()=="pm")
            dt = datetime(int(year),months.index(month.lower())+1,int(day),hour,int(minute))
            return dt.isoformat(timespec="minutes")
        if re.fullmatch(r"\d{4}-\d\d-\d\d(?:T\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?)?", value):
            datetime.fromisoformat(value)
            return value
    except ValueError:
        pass
    return "invalid"


def serialize(memories):
    return "\n".join(f"[Session: {iso(m.get('date_time'))}] {m['content']}" for m in memories)


def retrieve(question, sample_id, memories, budget, count):
    require(type(budget) is int and budget > 0, "Positive token budget required")
    selected, trace = [], []
    for score, index, m in rank(question, sample_id, memories):
        candidate = count(serialize([*selected, m]))
        alone = count(serialize([m]))
        if candidate <= budget:
            selected.append(m)
            status = "selected"
        else:
            status = "oversized" if alone > budget else "remaining_budget"
        trace.append(dict(index=index, score=score, status=status, candidate_tokens=candidate,
                          standalone_tokens=alone, date=iso(m.get("date_time"))))
    block = serialize(selected)
    used = count(block)
    require(used <= budget, "Serialized memory exceeds budget")
    return dict(retrieved_memories=selected, context=block, used_tokens=used,
                content_tokens=count("\n".join(m["content"] for m in selected)),
                unused_budget=budget-used, budget_utilization=used/budget,
                retrieved_count=len(selected), skipped_count=len(memories)-len(selected),
                evidence_ids=sorted({i for m in selected for i in m["source_ids"]}),
                ranking=trace)


if __name__ == "__main__":
    args, question, pools = example()
    count = counter()
    for kind, pool in pools.items():
        result = retrieve(question,args.sample,pool,args.budget,count)
        print(kind,json.dumps(result,ensure_ascii=False,indent=2))
