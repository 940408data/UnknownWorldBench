import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from pvagentlab.audit import ALLOWED, clean, field
from pvagentlab.broker import Broker, Limit
from pvagentlab.oracle import Oracle
from pvagentlab.policy import ask, expected_improvement
from pvagentlab.runner import decide, schedule, score, visible
from pvagentlab.worlds import generate, null_check


CONFIG = json.loads(Path("configs/mvp.json").read_text())


class OracleTest(unittest.TestCase):
    def setUp(self):
        self.o = Oracle(np.arange(5)[:, None], np.arange(5), [0], 2)

    def test_atomic_rejections(self):
        with self.assertRaises(ValueError):
            self.o.query([1])
        self.o.initialize([0])
        for ids in ([1,1], [0], [1,5], [True], [-1], [1,2,3], []):
            with self.assertRaises(ValueError):
                self.o.query(ids)
        with self.assertRaises(ValueError):
            self.o.initialize([0])
        self.assertEqual(self.o.status()["left"], 2)
        self.assertEqual(len(self.o.status()["seen"]), 1)
        self.assertEqual(len([e for e in self.o.events if e["event"]=="rejected"]), 9)

    def test_concurrent_last_slot(self):
        self.o.initialize([0])
        self.o.query([1])
        def try_query(i):
            try:
                self.o.query([i])
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(try_query,[2,3,4]*10)), 1)
        self.assertEqual(self.o.status()["left"], 0)

    def test_submission_freezes(self):
        self.o.initialize([0])
        self.assertEqual(self.o.submit(1), (0,))
        with self.assertRaises(ValueError):
            self.o.query([1])
        with self.assertRaises(ValueError):
            self.o.submit(0)

    def test_no_feedback(self):
        o = Oracle(np.arange(3)[:,None], [2,4,80], [0], 2, False)
        self.assertEqual(o.initialize([0]), [(0,2)])
        self.assertEqual(o.query([1]), [(1,None)])
        self.assertEqual(set(o.describe()), {"x","goal","budget"})
        self.assertNotIn("80", json.dumps(o.status()))


class WorldTest(unittest.TestCase):
    def test_pair_and_generation(self):
        worlds = list(generate(CONFIG))
        self.assertEqual(len(worlds), 28)
        for w, duplicate in zip(worlds, generate(CONFIG)):
            np.testing.assert_array_equal(w.x,duplicate.x)
            np.testing.assert_array_equal(w.y,duplicate.y)
            self.assertEqual(w.initial,duplicate.initial)
            self.assertTrue(np.all((w.x >= 0) & (w.x <= 1)))
            self.assertTrue(np.isfinite(w.y).all())
            self.assertEqual(len(set(map(tuple,np.vstack([w.x,w.hold_x])))),192)
            if w.family=="quadratic":
                design = np.array([[1, *x, *(x[i]*x[j] for i in range(len(x))
                                              for j in range(i+1))] for x in w.x])
                fit = np.linalg.lstsq(design,w.y,rcond=None)[0]
                self.assertAlmostEqual(float(max(design @ fit)),max(w.y))
        pairs = [w for w in worlds if w.pair]
        for left,right in zip(pairs[::2],pairs[1::2]):
            self.assertEqual(left.initial,right.initial)
            np.testing.assert_array_equal(left.x,right.x)
            idx = list(left.initial)
            np.testing.assert_array_equal(left.y[idx],right.y[idx])
            self.assertNotEqual(left.y.argmax(),right.y.argmax())
            self.assertGreater(np.max(abs(left.y-right.y)),0.5)

    def test_null(self):
        self.assertTrue(null_check()["passed"])
        w = next(w for w in generate(CONFIG) if w.family=="null")
        ids = np.random.default_rng(4).permutation(len(w.y))
        mapping = {int(i):w.y[i] for i in ids}
        self.assertEqual([mapping[i] for i in range(len(ids))],list(w.y))

    def test_hand_calculation(self):
        f = json.loads(Path("tests/fixture.json").read_text())
        y = np.array(f["y"])
        result = score(y, f["initial"]+f["queries"],1,2,2)
        self.assertEqual(result["auc"], f["auc"])
        self.assertEqual(result["regret"],0)
        self.assertEqual(score(y,[2],1,2,2)["auc"],1)
        self.assertEqual(score(y,[0,1],1,2,1)["auc"],0.5)


class PolicyTest(unittest.TestCase):
    def test_static_and_bayesian(self):
        w = next(generate(CONFIG))
        args = dict(x=w.x.tolist(), history=[(i,w.y[i]) for i in w.initial],
                    group="G2", role=0, seed=12)
        other = dict(args,history=[(i,-v) for i,v in args["history"]])
        self.assertEqual(ask(args),ask(other))
        self.assertNotEqual(ask(dict(args,group="G3")),ask(dict(other,group="G3")))
        self.assertAlmostEqual(expected_improvement(np.array([0]),np.array([1]),0)[0],
                               1/np.sqrt(2*np.pi))
        for g in ("G1","G2","G3","AL"):
            self.assertEqual(set(ask(dict(args,group=g))["rank"]),
                             set(range(len(w.y)))-set(w.initial))

    def test_role_visibility(self):
        rows = [dict(id=i,agent=i,value=10+i,card={"agent":i}) for i in range(4)]
        own,cards = visible("G5",[(8,1)],rows,2)
        self.assertEqual(own,[(8,1),(2,12)])
        self.assertEqual(cards,[{"agent":2}])
        self.assertEqual(len(visible("G6",[(8,1)],rows,2)[0]),5)
        self.assertEqual(schedule("G6",5,[0,0,1,0],[2,1,1,1]),2)
        self.assertEqual(schedule("G6",9,[0,0,1,0],[2,2,3,2]),1)

    def test_format_limit(self):
        class Bad:
            def call(self,*args):
                return "{}",{"status":"ok"}
        candidate, calls, _, fallback = decide(
            {"prompt":"a","rank":[1,3,4]}, Bad(),"test",1,random.Random(1))
        self.assertEqual(len(calls),3)
        self.assertIn(candidate,[1,3,4])
        self.assertTrue(fallback)

    def test_cost_limit_survives_restart(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, DASHSCOPE_API_KEY="test"):
            path = Path(temp,"test.sqlite")
            cfg = dict(CONFIG,cost_limit_cny=0.0002)
            Broker(cfg,path).reserve("r","x")
            with self.assertRaises(Limit):
                Broker(cfg,path).reserve("other","x")

    def test_model_comparison_uses_model_specific_prices(self):
        def response(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["max_tokens"], 96)
            self.assertFalse(body["enable_thinking"])
            return io.BytesIO(json.dumps({
                "model": body["model"],
                "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            }).encode())

        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, DASHSCOPE_API_KEY="test"):
            path = Path(temp, "test.sqlite")
            with patch("pvagentlab.broker.urllib.request.urlopen", side_effect=response):
                for model, expected in (("qwen4-max", 0.0016), ("deepseek-v4.1-flash-1214", 0.00036)):
                    with self.subTest(model=model):
                        broker = Broker(dict(CONFIG, model=model), path)
                        _, result = broker.call(model, "test", 19)
                        self.assertEqual(result["model"], model)
                        self.assertEqual(result["status"], "ok")
                        self.assertAlmostEqual(result["cost_cny"], expected)

    def test_audit(self):
        self.assertEqual(clean("Unknown"),"")
        self.assertEqual(clean("0"),"0")
        for key in ("JV_default_PCE","JV_default_Voc","JV_default_Jsc","JV_default_FF",
                    "Ref_DOI_number","Perovskite_band_gap","Stability_PCE_T80"):
            self.assertNotIn(key,ALLOWED)
            self.assertFalse(field(key,{"0":1,"":1})["candidate_feature"])


if __name__ == "__main__":
    unittest.main()
