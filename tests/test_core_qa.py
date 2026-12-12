import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import evaluate as qa
from answer import answer, request, user_prompt
from retrieve import rank
from retrieve_budget import retrieve, iso, serialize


def memory(text, date="4:04 pm on 20 January, 2023"):
    return dict(sample_id="conv-30", session_id=1, date_time=date, content=text,source_ids=["D1:2"])


class CoreTests(unittest.TestCase):
    def test_iso(self):
        for value,expected in [(None,"missing"),("29:15 am on 6 May, 2023","invalid"),
                               ("2023-02-29","invalid"),("2024-02-29","2024-02-29"),
                               ("12:06 am on 3 May, 2023","2023-05-03T00:06"),
                               ("2023-06-07T10:10:00+02:00","2023-06-07T10:10:00+02:00")]:
            self.assertEqual(iso(value),expected)
        self.assertEqual(serialize([memory("yesterday\n2023")]),
                         "[Session: 2023-01-20T16:04] yesterday\n2023")

    def test_rank(self):
        m = [memory("Jon jon"), memory("Jon gone"), memory("gone"),memory("other")]
        self.assertEqual([(n,i) for n,i,_ in rank("Jon GONE? 2023","conv-30",m)],
                         [(2,1),(1,0),(1,2),(0,3)])
        with self.assertRaises(ValueError):
            rank("Jon","conv-26",m)

    def test_budget(self):
        m = [memory("abc"),memory("def")]
        n = len(serialize(m))
        for delta,expected in [(-1,1),(0,2),(1,2)]:
            row = retrieve("abc","conv-30",m,n+delta,len)
            self.assertEqual(row["retrieved_count"],expected)
            self.assertLessEqual(row["used_tokens"],n+delta)
        r = retrieve("abc","conv-30",[memory("a"*1000),*m],n,len)
        self.assertEqual(r["ranking"][1]["status"],"oversized")
        self.assertEqual(r["context"],serialize(m))
        self.assertEqual(r["unused_budget"],0)
        def nonlinear(s):
            return len(s) + 5*s.count("\n")
        self.assertEqual(retrieve("abc","conv-30",m,n,nonlinear)["retrieved_count"],1)

    def test_prompt_safety(self):
        q="When?"
        block=serialize([memory("yesterday")])
        args=request(q,block,len,128)
        self.assertIn("Memory:\n"+block+"\n\nQuestion:",args["user_prompt"])
        self.assertEqual(args["user_prompt"],user_prompt(q,block))
        with self.assertRaises(ValueError):
            request(q,block,lambda _:3969,128)
        request(q,block,lambda _:3968,128)
        for n in (None,1):
            chat=Mock(return_value=SimpleNamespace(prompt_eval_count=n,eval_count=3,done=True,
                      done_reason="stop",message=SimpleNamespace(content="fixture")))
            with self.assertRaises(ValueError):
                answer(args,chat)
            self.assertNotIn("generated_answer",args)

    @unittest.skipUnless(qa.OUTPUT_PATH.exists() and (qa.ROOT/"results/evaluation_pilot.json").exists(), "requires local research inputs")
    def test_select(self):
        data=qa.verified_dataset()
        pairs = qa.select(data,None,None,None)
        self.assertEqual(len(pairs),1444-15-1)
        self.assertNotIn(("conv-30",0),pairs)
        self.assertEqual(len(qa.select(data,["conv-30"],None,None)),
                         sum(c=="conv-30" for c,i in pairs))
        with self.assertRaisesRegex(ValueError,"excluded"):
            qa.select(data,None,["conv-30:0"],None)
        self.assertEqual(qa.select(data,None,["conv-30:0"],[1]),[("conv-30",0)])
        with self.assertRaises(ValueError):
            qa.select(data,None,["conv-26:0"],None)
        with self.assertRaises(ValueError):
            qa.select(data,None,None,[1])

    def test_batch_resume(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            folder=Path(tmp)
            cid="conv-30"
            questions=[dict(question="When?",category=c,answer="gold",evidence=["D1:2"])
                       for c in (1,2,4)]
            samples={cid:dict(qa=questions)}
            pools={cid:{kind:[memory("yesterday")] for kind in qa.KINDS}}
            cfg=dict(mode="synthetic",budget=100,reserve=128)
            args=(folder,cfg,[(cid,i) for i in range(3)],samples,pools,lambda s:len(s))
            n=request("When?",serialize([memory("yesterday")]),len,128)["prompt_tokens_estimate"]
            response=SimpleNamespace(prompt_eval_count=n,eval_count=3,done=True,
                     done_reason="stop",message=SimpleNamespace(content="fixture"))
            with self.assertRaises(TimeoutError):
                qa.execute(*args,Mock(side_effect=[response,TimeoutError()]))
            self.assertEqual(len(list((folder/"failures").glob("*.json"))),1)
            chat=Mock(return_value=response)
            rows=qa.execute(*args,chat)
            self.assertEqual(len(rows),9)
            self.assertEqual(chat.call_count,8)
            self.assertEqual(set(r["reasoning_type"] for r in rows),set(qa.CATEGORIES.values()))
            self.assertEqual(qa.execute(*args,self.fail),rows)
            with self.assertRaises(ValueError):
                qa.execute(folder,dict(cfg,budget=120),*args[2:],self.fail)
            path=folder/"conv-30-0-atomic.json"
            row=qa.read(path)
            row["generated_answer"]="corrupted"
            qa.atomic_save(path,row)
            with self.assertRaises(ValueError):
                qa.execute(*args,self.fail)

    @unittest.skipUnless(qa.OUTPUT_PATH.exists() and (qa.ROOT/"snapshots/legacy-calibration-v1/src/evaluate.py").exists(), "requires local research inputs")
    def test_original_prompt_and_scope(self):
        import ast
        old=qa.ROOT/"snapshots/legacy-calibration-v1/src/evaluate.py"
        tree=ast.parse(old.read_text())
        f=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign)
               and getattr(n.targets[0],"id",None)=="prompt")
        prompt=eval(compile(ast.Expression(f),str(old),"eval"),dict(memory_text="BLOCK",question="Q"))
        self.assertEqual(prompt,user_prompt("Q","BLOCK"))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                qa.load_pools(Path(tmp),qa.verified_dataset()[1])

    def test_no_memory_request_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            cid="conv-30"
            q=dict(question="Q",category=2,answer="A",evidence=[])
            pools={cid:{k:[memory("example")] for k in qa.KINDS}}
            chat=Mock()
            with self.assertRaisesRegex(ValueError,"No whole entry"):
                qa.execute(Path(tmp),dict(mode="synthetic",budget=1,reserve=10),
                           [(cid,0)],{cid:dict(qa=[q])},pools,len,chat)
            chat.assert_not_called()
            self.assertEqual(len(list((Path(tmp)/"failures").glob("*.json"))),1)

    @unittest.skipUnless(qa.OUTPUT_PATH.exists() and (qa.ROOT/"results/evaluation_pilot.json").exists(), "requires local research inputs")
    def test_benchmark_is_calibration_only(self):
        data=qa.verified_dataset()
        pairs=qa.benchmark_pairs(data)
        self.assertEqual(len(set(pairs)),6)
        self.assertTrue(set(pairs).isdisjoint(qa.select(data,None,None,None)))
        self.assertEqual([i for cid,i in pairs if cid=="conv-26"],[3,4,0,1,82,83])

    @unittest.skipUnless(qa.OUTPUT_PATH.exists() and (qa.ROOT/"results/evaluation_pilot.json").exists(), "requires local research inputs")
    def test_full_formal_scope_and_guardrails(self):
        data=qa.verified_dataset()
        samples={s["sample_id"]:s for s in data}
        pairs=qa.select(data,None,None,None)
        args=SimpleNamespace(recovered=True,sample=None,question=None,smoke_session=None,
                             benchmark=False,run_id="locomo-v1",budget=256,reserve=128)
        receipt={"approved_digest":qa.FORMAL["approval_digest"]}
        qa.validate_formal(args,samples,pairs,receipt)
        excluded={tuple(p) for group in qa.FORMAL["exclusions"].values() for p in group}
        self.assertEqual(len(excluded),16)
        all_pairs={(c,i) for c,s in samples.items() for i,q in enumerate(s["qa"])
                   if q["category"] in (1,2,4)}
        self.assertEqual(set(pairs),all_pairs-excluded)
        self.assertEqual(len({(c,i,k) for c,i in pairs for k in qa.KINDS}),4284)
        self.assertEqual(len({c for c,i in pairs}),10)
        for changes in [{"budget":150},{"reserve":256},{"sample":["conv-30"]},
                        {"recovered":False},{"run_id":"other"}]:
            with self.assertRaises(ValueError):
                qa.validate_formal(SimpleNamespace(**(vars(args)|changes)),samples,pairs,receipt)
        with self.assertRaises(ValueError):
            qa.validate_formal(args,samples,pairs,{"approved_digest":"wrong"})
        with self.assertRaises(ValueError):
            qa.validate_formal(args,samples,pairs[::-1],receipt)

    @unittest.skipUnless(qa.OUTPUT_PATH.exists() and (qa.ROOT/"results/evaluation_pilot.json").exists(), "requires local research inputs")
    def test_formal_progress(self):
        pairs=qa.select(qa.verified_dataset(),None,None,None)
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()) as buf:
            folder=Path(tmp)
            qa.progress(folder,pairs)
            self.assertIn("Committed 0/4284",buf.getvalue())
            config=dict(formal=qa.FORMAL,selection=[list(p) for p in pairs])
            qa.atomic_save(folder/"manifest.json",config)
            cid,i=pairs[0]
            row=dict(sample_id=cid,qa_index=i,memory_type="atomic",
                     config_hash=qa.fingerprint(config),generated_answer="synthetic")
            path=folder/f"{cid}-{i}-atomic.json"
            qa.atomic_save(path,dict(**row,sha256=qa.fingerprint(row)))
            qa.progress(folder,pairs)
            self.assertIn("Committed 1/4284, remaining 4283",buf.getvalue())
            qa.atomic_save(path,dict(**row,sha256="altered"))
            with self.assertRaises(ValueError):
                qa.progress(folder,pairs)
