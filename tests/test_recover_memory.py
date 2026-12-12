"""Offline recovery tests. All mock responses and exports stay in temporary storage."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import recover_memory as r


def payload(ids):
    return json.dumps(dict(memories=[dict(content=" fixture ",source_ids=ids)]))


def reply(raw):
    return SimpleNamespace(message=SimpleNamespace(content=raw), done=True,done_reason="stop",
                           prompt_eval_count=80,eval_count=22)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.session=dict(session_id=1,date_time="test",turns=[dict(dia_id=i)
                           for i in ("D1:1","D1:2")])
        self.job=(dict(sample_id="conv-1",memory_type="atomic",session_id=1),
                  self.session,"base","failure.json",dict(response=payload(["D7"])))
        self.settings=dict(model_digest="local")

    def test_stable_dedup_across_representations(self):
        ids=["D1:2","D1:1","D1:2"]
        for kind in r.KINDS:
            with self.assertRaises(ValueError):
                r.validated_items(kind,"conv-1",self.session,json.loads(payload(ids)))
            items,changes=r.checked(kind,"conv-1",self.session,payload(ids))
            self.assertEqual(items[0]["content"]," fixture ")
            self.assertEqual(items[0]["source_ids"],ids[:2])
            self.assertEqual(changes[0]["before"],ids)

    def test_never_guesses_or_drops_invalid_ids(self):
        for bad in [[],["D1:9"],["D2:1"],["D7"],["System"],[1],["D1:1","D1:1","D7"]]:
            with self.assertRaises(ValueError):
                r.checked("event","conv-1",self.session,payload(bad))
        with self.assertRaises(ValueError):
            r.checked("atomic","conv-1",self.session,'{"memories":[],"memories":[]}')
        data=json.loads(payload(["D1:1"]))
        data["memories"].append(dict(content="bad",source_ids=["D1:7"]))
        with self.assertRaises(ValueError):
            r.checked("atomic","conv-1",self.session,json.dumps(data))

    def test_attempt_limit_survives_restart(self):
        chat=Mock(return_value=reply(payload(["D7"])))
        for _ in range(3):
            self.assertIsNone(r.recover(self.root,self.job,self.settings,chat))
        self.assertEqual(chat.call_count,2)
        self.assertFalse((self.root/"review.json").exists())
        self.assertTrue((self.root/"rejected-2.json").exists())

    def test_feedback_and_provenance(self):
        chat=Mock(side_effect=[reply(payload(["D8"])),reply(payload(["D1:1"]))])
        result=r.recover(self.root,self.job,self.settings,chat)
        self.assertEqual(result["attempt"],2)
        for call,bad in zip(chat.call_args_list,["D7","D8"]):
            self.assertEqual(call.kwargs["model"],r.MODEL)
            self.assertEqual(call.kwargs["options"],r.OPTIONS)
            prompt=call.kwargs["messages"][0]["content"]
            self.assertTrue(prompt.startswith("base"))
            self.assertIn(bad,prompt)
            self.assertIn("D1:2",prompt)
        self.assertEqual(r.recover(self.root,self.job,self.settings,self.fail,replay=True),result)
        path=self.root/"response-2.json"
        path.write_text(path.read_text().replace("fixture","tamper"))
        with self.assertRaises(ValueError):
            r.recover(self.root,self.job,self.settings,replay=True)

    def test_interruption_and_incomplete_reply(self):
        with self.assertRaises(KeyboardInterrupt):
            r.recover(self.root,self.job,self.settings,Mock(side_effect=KeyboardInterrupt))
        truncated=reply(payload(["D1:2"]))
        truncated.done_reason="length"
        chat=Mock(return_value=truncated)
        self.assertIsNone(r.recover(self.root,self.job,self.settings,chat))
        self.assertEqual(chat.call_count,1)
        self.assertIsNone(r.recover(self.root,self.job,self.settings,self.fail))

    @unittest.skipUnless(r.OUTPUT_PATH.exists(), "requires local research inputs")
    def test_separate_exports_and_approval(self):
        # Real sessions, extractive fixture only. No model calls or base file writes.
        data=r.verified_dataset()
        batches={}
        candidates={}
        for sample in data:
            cid=sample["sample_id"]
            for kind in r.KINDS:
                batches[cid,kind]={}
                for s in sample["sessions"]:
                    t=s["turns"][0]
                    items=r.validated_items(kind,cid,s,dict(memories=[
                        dict(content=t["text"],source_ids=[t["dia_id"]])]))
                    if cid=="conv-26" and kind=="atomic" and s["session_id"]==7:
                        candidates["test"]=dict(identity=dict(sample_id=cid,memory_type=kind,
                                                    session_id=7),memories=items)
                    else:
                        batches[cid,kind][s["session_id"]]=items
        r.once(self.root/"manifest.json",{})
        digest=r.fingerprint(dict(manifest={},candidates=candidates))
        def publish(code,verify):
            r.publish(self.root,data,{k:v.copy() for k,v in batches.items()},candidates,code,verify)
        with self.assertRaises(ValueError):
            publish("bad",False)
        self.assertFalse((self.root/"exports").exists())
        publish(digest,False)
        receipt=r.read(self.root/"exports/approval.json")
        self.assertFalse(receipt["semantic_quality_gate"])
        self.assertEqual(receipt["sensitivity_exclude"],["conv-26"])
        self.assertEqual(receipt["acceptance"],r.ACCEPTANCE)
        publish(None,True)
        paths=list((self.root/"exports").glob("conv-*/*.json"))
        self.assertEqual(len(paths),30)
        self.assertEqual(sum(len(r.read(p)["completed_sessions"]) for p in paths),816)
        paths[0].write_text("{}")
        with self.assertRaises(ValueError):
            publish(None,True)
        with self.assertRaises(ValueError):
            publish(digest,False)
