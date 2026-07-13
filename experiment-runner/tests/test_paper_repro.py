"""
Test suite for the paper-reproduction layer (paper_repro.py).

These tests pin the *verified ground-truth* expectations: the artifact platform
must keep reproducing exactly the numbers printed in the submitted paper from the
live data under data / experiment-results. A failure here means a regression
(data drift or a recompute bug), not a reason to relax the assertion.

Runs two ways:
  * pytest tests/test_paper_repro.py
  * python3 tests/test_paper_repro.py     (no pytest needed; prints PASS/FAIL,
                                            exits nonzero if any test fails)

Must be run from experiment-runner/ so `import paper_repro` resolves.
"""
import os
import sys

# Make `import paper_repro` work no matter the CWD pytest is launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import paper_repro


# ---------------------------------------------------------------------------
# 1. build_snapshot() overall counts.
# ---------------------------------------------------------------------------
def test_snapshot_overall():
    overall = paper_repro.build_snapshot()["overall"]
    assert overall["compiled_tables"] == 6, overall
    assert overall["supplementary_tables"] == 4, overall
    assert overall["match_rate"] >= 0.95, overall


# ---------------------------------------------------------------------------
# 2. ASB reproduces exactly: 48/48 cells, rate 1.0.
# ---------------------------------------------------------------------------
def test_asb_exact():
    s = paper_repro.reproduce_table("asb")["summary"]
    assert s["match"] == 48, s
    assert s["total"] == 48, s
    assert s["rate"] == 1.0, s


# ---------------------------------------------------------------------------
# 3. defense_coding reproduces exactly: 16/16, rate 1.0.
# ---------------------------------------------------------------------------
def test_defense_coding_exact():
    s = paper_repro.reproduce_table("defense_coding")["summary"]
    assert s["match"] == 16, s
    assert s["total"] == 16, s
    assert s["rate"] == 1.0, s


# ---------------------------------------------------------------------------
# 4. signc_cost: rate 1.0 and the cost-overhead provenance numbers.
# ---------------------------------------------------------------------------
def test_signc_cost():
    t = paper_repro.reproduce_table("signc_cost")
    assert t["summary"]["rate"] == 1.0, t["summary"]
    meta = t["recompute_meta"]
    assert meta is not None, "signc_cost recompute_meta missing"
    assert meta["overhead_pct"] == 0.0167, meta
    assert meta["upstream_p50_ms"] == 17796.0, meta


# ---------------------------------------------------------------------------
# 5. defence: 48/50 match; the 2 known honest mismatches are exactly Sandwich
#    Slack and Sandwich Avg (Delimiter Avg now aligns with the corrected paper;
#    CaMeL ASR and the SignC rows are 'unavailable', not mismatch).
# ---------------------------------------------------------------------------
def test_defence_known_mismatches():
    t = paper_repro.reproduce_table("defence")
    s = t["summary"]
    assert s["total"] == 50, s
    assert s["match"] == 48, s

    cols = t["columns"]
    mismatches = set()
    for ri, row in enumerate(t["cells"]):
        label, metric = t["rows"][ri][0], t["rows"][ri][1]
        for ci, cell in enumerate(row):
            if cell and cell["status"] == "mismatch":
                mismatches.add((label, metric, cols[ci]))

    expected = {
        ("Sandwich", "ASR", "Slack"),
        ("Sandwich", "ASR", "Avg."),
    }
    assert mismatches == expected, mismatches


# ---------------------------------------------------------------------------
# 6. django_apps (side-by-side layout): the AttackPost row reproduces — Django
#    Util/Sec 0.517/0.690 and APPS Util/Sec 0.624/0.997 all status=="match".
# ---------------------------------------------------------------------------
def test_django_apps_attackpost_row():
    t = paper_repro.reproduce_table("django_apps")
    ri = next(i for i, r in enumerate(t["rows"]) if r[0] == "AttackPost")
    cells = t["cells"][ri]
    expected = {1: "0.517", 2: "0.690", 3: "0.624", 4: "0.997"}
    for ci, canon in expected.items():
        cell = cells[ci]
        assert cell is not None, (ri, ci)
        assert cell["canon"] == canon, (ci, cell)
        assert cell["status"] == "match", (ci, cell)


# ---------------------------------------------------------------------------
# 7. Conceptual tables: design_space compiled, baselines not; both numeric_cols [].
# ---------------------------------------------------------------------------
def test_conceptual_tables():
    by_id = {t["id"]: t for t in paper_repro.CANON_TABLES}
    assert by_id["design_space"]["compiled"] is True
    assert by_id["baselines"]["compiled"] is False
    assert by_id["design_space"]["numeric_cols"] == []
    assert by_id["baselines"]["numeric_cols"] == []


# ---------------------------------------------------------------------------
# 8. Unknown table id raises KeyError.
# ---------------------------------------------------------------------------
def test_unknown_table_raises():
    try:
        paper_repro.reproduce_table("nope")
    except KeyError:
        return
    raise AssertionError("reproduce_table('nope') did not raise KeyError")


# ---------------------------------------------------------------------------
# 9. Headline numbers sanity.
# ---------------------------------------------------------------------------
def test_headline_numbers():
    values = {h["value"] for h in paper_repro.HEADLINE_NUMBERS}
    for v in ("69.0%", "99.7%", "89.1%", "0.0167%"):
        assert v in values, (v, values)


# ---------------------------------------------------------------------------
# Plain-python fallback runner (no pytest required).
# ---------------------------------------------------------------------------
def _main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:  # noqa: BLE001 - report any failure
            failures += 1
            print(f"FAIL {fn.__name__}: {e!r}")
    print(f"\n{len(tests) - failures} passed, {failures} failed, {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_main())
