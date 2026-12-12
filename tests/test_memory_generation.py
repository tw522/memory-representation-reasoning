"""Offline tests. Model outputs below are synthetic and only live in temporary folders."""
import ast
import contextlib
import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import memory_generation as mg
from memory_stats import PROMPTS
from prepare_dataset import ROOT, validate, verified_dataset, read

BASE = ROOT/"snapshots/legacy-calibration-v1"


def fake(**kwargs):
    message, = kwargs["messages"]
    dialogue = message["content"].split("Conversation:\n",1)[1]
    first = dialogue.split("]",1)[0][1:]
    rows = [{"content":"synthetic", "source_ids":[first]}]
    return SimpleNamespace(message=SimpleNamespace(content=json.dumps(dict(memories=rows))),
                           done=True, done_reason="stop", prompt_eval_count=100, eval_count=20)


@unittest.skipUnless((ROOT/"data/processed_locomo.json").exists(), "requires prepared LoCoMo")
class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = verified_dataset()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.samples = [dict(s, sessions=s["sessions"][:2]) for s in self.data[:2]]
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def gen(self, kind="atomic", chat=fake, samples=None, **opts):
        return mg.generate(self.run_dir, samples or self.samples, kind, PROMPTS[kind],
                           "dataset", "digest", chat, **opts)

    @unittest.skipUnless((BASE/"manifest.json").exists(), "requires local research inputs")
    def test_all_prompts_match_legacy(self):
        count = 0
        for kind, build in PROMPTS.items():
            tree = ast.parse((BASE/"src"/f"generate_{kind}.py").read_text())
            loop = next(n for n in tree.body if isinstance(n, ast.For))
            assignments = [n for n in loop.body if isinstance(n,ast.Assign)
                           and n.targets[0].id in ("conversation_text","prompt")]
            code = compile(ast.Module(body=assignments,type_ignores=[]),"legacy","exec")
            for c in self.data:
                for session in c["sessions"]:
                    env = dict(session=session)
                    exec(code,env)
                    self.assertEqual(env["prompt"],build(session))
                    count += 1
        self.assertEqual(count,816)

    def test_all_conversations_all_representations(self):
        self.assertEqual(len(self.data),10)
        def callback(**kwargs):
            self.assertEqual(kwargs["options"], {"temperature":0,"num_ctx":4096})
            self.assertEqual(kwargs["format"],"json")
            self.assertEqual(kwargs["model"],"qwen2.5:7b")
            return fake(**kwargs)
        for kind,prompt in PROMPTS.items():
            self.assertEqual(self.gen(kind,callback,self.data),(272,0))
            for s in self.data:
                batches = mg.inspect_sample(self.run_dir,kind,s,prompt)
                self.assertEqual(len(batches),len(s["sessions"]))
                for session in s["sessions"]:
                    m, = batches[session["session_id"]]
                    self.assertEqual(m["sample_id"],s["sample_id"])
                    self.assertEqual(m["date_time"],session["date_time"])
                    self.assertEqual(m["source_ids"],[session["turns"][0]["dia_id"]])
                self.assertTrue((self.run_dir/s["sample_id"]/f"{kind}.json").exists())
            self.assertEqual(self.gen(kind, self.fail, self.data),(0,0))

    def test_session_validation(self):
        s = self.samples[0]["sessions"][0]
        item = dict(content="Example",source_ids=["D1:1"])
        for batch in [None, [],[item,item],[""],[dict(item,content=" ")],
                      [dict(item,sample_id="conv-30")],[dict(item,date_time="different")],
                      [dict(item,session_id=2)],[dict(item,memory_type="atomic")],
                      *[[dict(item,source_ids=v)] for v in [[],None,"D1:1",["D2:1"],
                          ["D1:999"],["D1:1","D1:1"],[1]]]]:
            with self.assertRaises(ValueError):
                mg.validated_items("summary","conv-26",s,dict(memories=batch))

    def test_incomplete_session_is_never_committed(self):
        def broken(**kwargs):
            r = fake(**kwargs)
            r.message.content = '{"memories":[{"content":"ok","source_ids":["D1:1"]},{}]}'
            return r
        self.assertEqual(self.gen(chat=broken,limit=1,keep_going=True),(1,1))
        self.assertFalse((self.run_dir/"conv-26/atomic/1.json").exists())
        self.assertEqual(len(list((self.run_dir/"failures").glob("*.json"))),1)
        self.assertEqual(self.gen(),(4,0))

    def test_stop_length_and_bad_json(self):
        for change in [dict(done_reason="length"),dict(done=False),dict(eval_count=3996),
                       dict(message=SimpleNamespace(content="{"))]:
            def broken(**kwargs):
                r = fake(**kwargs)
                vars(r).update(change)
                return r
            with self.assertRaises(ValueError):
                self.gen(chat=broken)
        self.assertFalse((self.run_dir/"conv-26/atomic/1.json").exists())

    def test_interrupt_and_resume(self):
        self.assertEqual(self.gen(limit=1),(1,0))
        path = self.run_dir/"conv-26/atomic/1.json"
        before = path.read_bytes()
        with self.assertRaises(KeyboardInterrupt):
            self.gen(chat=lambda **kw: (_ for _ in ()).throw(KeyboardInterrupt()))
        self.assertEqual(self.gen(),(3,0))
        self.assertEqual(path.read_bytes(),before)

    def test_export_recovery(self):
        save = mg.atomic_save
        def interrupted(path,obj):
            if path.name=="event.json":
                raise OSError("disk error")
            save(path,obj)
        with patch.object(mg,"atomic_save",interrupted), self.assertRaises(OSError):
            self.gen("event")
        self.assertEqual(self.gen("event"),(2,0))
        self.assertTrue((self.run_dir/"conv-26/event.json").exists())

    def test_corrupted_or_swapped_checkpoint(self):
        self.gen()
        src = self.run_dir/"conv-26/atomic/1.json"
        dst = self.run_dir/"conv-30/atomic/1.json"
        shutil.copyfile(src,dst)
        with self.assertRaisesRegex(ValueError,"identity"):
            self.gen()
        dst.write_text("{}")
        with self.assertRaises((ValueError,KeyError)):
            self.gen()

    def test_config_drift(self):
        self.gen(limit=1)
        for dataset,digest in [("other","digest"),("dataset","different")]:
            with self.assertRaises(ValueError):
                mg.verify_manifest(self.run_dir,dataset,digest)
        with self.assertRaisesRegex(ValueError,"prompt changed"):
            mg.check_prompt(self.run_dir,"atomic",lambda s:"changed",False)

    def test_dataset_validation(self):
        for invalid in [dict(date_time=None),dict(session_id=3),dict(turns=[])]:
            data = copy.deepcopy(self.samples)
            data[0]["sessions"][0].update(invalid)
            with self.assertRaises(ValueError):
                validate(data)
        with self.assertRaises(ValueError):
            validate(self.samples*2)

    @unittest.skipUnless((BASE/"manifest.json").exists(), "requires local research inputs")
    def test_legacy_files(self):
        for name,expected in read(BASE/"manifest.json")["sha256"].items():
            if name.startswith(("data/","results/","evaluation/")):
                self.assertEqual(sha256((ROOT/name).read_bytes()).hexdigest(),expected)
        for value in ("../results", ".", "/tmp"):
            with self.assertRaises(ValueError):
                mg.run_path(value)

    @unittest.skipUnless((ROOT/"results/atomic_all_sessions.json").exists(), "requires local research inputs")
    def test_existing_pilot_schema_compatibility(self):
        sample = self.data[0]
        for kind, count in zip(mg.KINDS,(167,54,19),strict=True):
            original = read(ROOT/"results"/f"{kind}_all_sessions.json")
            self.assertEqual(original["sample_id"],sample["sample_id"])
            checked = []
            for session in sample["sessions"]:
                batch = [m for m in original["memories"] if m["session_id"]==session["session_id"]]
                checked.extend(mg.validated_items(kind,sample["sample_id"],session,dict(memories=batch)))
            self.assertEqual(len(checked),count)
            self.assertEqual([{k:v for k,v in item.items() if k!="sample_id"} for item in checked],
                             original["memories"])

    def test_sparse_resume_restores_session_order(self):
        attempts = 0
        def fail_once(**kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TimeoutError("synthetic failure")
            return fake(**kwargs)
        self.assertEqual(self.gen(chat=fail_once,keep_going=True),(4,1))
        target = self.run_dir/"conv-26/atomic.json"
        self.assertFalse(target.exists())
        self.assertTrue((self.run_dir/"conv-30/atomic.json").exists())
        self.assertEqual(self.gen(),(1,0))
        self.assertEqual([m["session_id"] for m in read(target)["memories"]],[1,2])

    def test_lock_rejects_concurrent_writer(self):
        with (self.run_dir/".lock").open("a") as lock:
            mg.fcntl.flock(lock,mg.fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.gen()
