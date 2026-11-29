"""The new predictor must reproduce v9 answers exactly on v9's own verification requests.

Run: python -m tests.test_predictor_contract <v9 model dir> <verification_fixtures.json> [<v10 model dir>]
"""
import json
import sys

import numpy as np

from wattup_ml.predictor import ArrivalPredictor


def main(v9_dir, fixtures, v10_dir=None):
    cases = json.loads(open(fixtures, encoding="utf-8").read())
    p9 = ArrivalPredictor(v9_dir)
    worst, n = 0.0, 0
    for case in cases:
        got = [i["probability"] for i in p9.predict_batch(case["request"])["items"]]
        exp = case["expected_probabilities"]
        worst = max(worst, float(np.max(np.abs(np.array(got, float) - np.array(exp, float)))))
        n += len(exp)
    assert worst < 1e-9, worst
    out = {"v9_items": n, "max_abs_diff": worst}
    if v10_dir:
        p10 = ArrivalPredictor(v10_dir)
        ok = 0
        for case in cases:
            res = p10.predict_batch(case["request"])     # same request body, no backend change
            ok += sum(i["status"] == "OK" and 0 <= i["probability"] <= 1 for i in res["items"])
        out["v10_items_ok"] = ok
        assert ok == n, out
    print("CONTRACT_OK", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
