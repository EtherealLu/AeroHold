"""Local checks of the small-sample guard and event-log interpretation."""
import contextlib
import io
import unittest

from pipeline.models.sample_multisource_small import AIRPORTS, SPLITS, validate
from scripts.audit_rf_events import inspect


def rows():
    return [dict(airport=a, split=s, trajectory_id=s+str(h), invalid=0, windows=5, positive=h)
            for a in AIRPORTS for s in SPLITS for h in (0, 3)]


def log(second="slave01", start=5, index=1, job="JobSucceeded", group="fit", failed=False):
    yield {"Event": "SparkListenerApplicationStart", "App ID": "test"}
    for j, model in enumerate(("Multi-RF", "Balanced-RF")):
        props = {"spark.jobGroup.id": f"run:{group}:{model}"}
        stage = {"Stage ID": j, "Stage Attempt ID": 0}
        yield {"Event": "SparkListenerJobStart", "Job ID": j, "Stage IDs": [j], "Properties": props}
        yield {"Event": "SparkListenerStageSubmitted", "Stage Info": stage, "Properties": props}
        for k, host in enumerate(("master", second)):
            task = {"Host": host, "Index": index if k else 0, "Task ID": 2*j+k,
                    "Executor ID": str(k), "Launch Time": start if k else 0,
                    "Finish Time": 20 if k else 10}
            yield {"Event": "SparkListenerTaskEnd", **stage, "Task Info": task,
                   "Task End Reason": {"Reason": "Success"}}
        if failed:
            stage = dict(stage, **{"Failure Reason": "failed attempt"})
        yield {"Event": "SparkListenerStageCompleted", "Stage Info": stage}
        yield {"Event": "SparkListenerJobEnd", "Job ID": j, "Job Result": {"Result": job}}
    yield {"Event": "SparkListenerApplicationEnd"}


class Check(unittest.TestCase):
    def test_sample(self):
        self.assertEqual(len(validate(rows())), 12)

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            validate(rows()[1:])

    def test_overlap(self):
        data = rows()
        data[2]["trajectory_id"] = data[0]["trajectory_id"]
        with self.assertRaises(ValueError):
            validate(data)

    def test_test_set_excluded(self):
        with self.assertRaises(ValueError):
            validate(rows()+[dict(rows()[0], split="test")])

    def test_fit(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(inspect(log(), "run"))

    def test_insufficient(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for case in [log(second="master"), log(start=10), log(index=0),
                         log(job="JobFailed"), log(group="score"), log(failed=True),
                         list(log())[:-1], list(log())[:7]+list(log())[-1:]]:
                self.assertFalse(inspect(case, "run"))
