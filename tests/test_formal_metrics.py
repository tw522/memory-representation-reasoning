import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import formal_metrics as fm
import prepare_scoring as p


class FormalTests(unittest.TestCase):
    def test_repeated_text(self):
        keys = {str(i):dict(sample_id='c',qa_index=i,question='same',category=2,
                            original=i,original_evidence=[]) for i in range(2)}
        rows = [dict(sample_id='c',qa_index=i,question='same',reasoning_type='Temporal',
                     gold_answer=i,gold_evidence=[],generated_answer=str(i),memory_type=m)
                for i in range(2) for m in p.TYPES]
        self.assertEqual(len(p.index_results(rows,keys)),6)
        rows[0]['qa_index']=1
        with self.assertRaises(ValueError):
            p.index_results(rows,keys)

    def test_na(self):
        r = dict(entries=2,tokens=128,f1=0.5,valid=False,gold=0)
        self.assertIsNone(fm.summarize([r])['stored_macro'])
        data = fm.summarize([r,dict(r,valid=True,gold=2,stored=2,retrieved=1)])
        self.assertEqual((data['valid_ids'],data['retrieval_macro'],data['n']),(1,0.5,2))

    def test_pending(self):
        packet = p.make_packet(dict(question='?',O=dict(eligible=None)),'x','id','O')
        self.assertEqual(packet['action'],'pending_review')
        self.assertIsNone(packet['score'])
        self.assertNotIn('memory_type',packet)

    @unittest.skipUnless((p.ROOT/'evaluation/formal-v1/evaluation/verification.json').exists(),
                         'requires formal artifacts')
    def test_original_formal_scores_and_blinding(self):
        import runpy
        from unittest.mock import patch
        from types import ModuleType
        folder = p.ROOT/'evaluation/formal-v1/evaluation'
        with patch.dict(sys.modules,bert_score=ModuleType('bert_score')):
            sys.modules['bert_score'].score = None
            original = runpy.run_path(str(fm.f.SOURCE))['eval_question_answering']
        rows = p.read(fm.ANS)
        cases = [dict(category=r['category'],answer=r['gold_answer'],prediction=r['generated_answer'])
                 for r in rows]
        self.assertEqual([float(round(v,3)) for v in original(cases)[0]],
                         [r['f1'] for r in p.read(folder/'mechanical.json')['records']])
        with self.assertRaises(ValueError):
            p.load_keys(folder/'pending_keys.json')
        by_pair = {(f"{r['sample_id']}:{r['qa_index']}",r['memory_type']):r for r in rows}
        draft = folder/'pending_not_for_scoring'
        mapping = p.read(draft/'private/mapping.json')['records']
        for who in 'AB':
            seen = set()
            last = None
            for item in p.read(draft/f'evaluator_{who}.json'):
                pair = mapping[item['answer_id']]
                q = pair['question_id']
                self.assertNotEqual(q,last)
                last = q
                key = q,pair['memory_type']
                row = by_pair[key]
                self.assertNotIn(key,seen)
                seen.add(key)
                self.assertEqual((item['question'],item['answer']),(row['question'],row['generated_answer']))
                self.assertEqual(set(item),set(p.BLANK)|{'answer_id','question','answer','reference','action'})
                self.assertIsNone(item['score'])
            self.assertEqual(len(seen),4284)
