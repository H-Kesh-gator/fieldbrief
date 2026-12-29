import sqlite3

import pytest

from fieldbrief import graph, guard
from fieldbrief.evaluate import guard_scores, load
from fieldbrief.store import AccessDenied, Store


@pytest.fixture
def store():
    return Store()


@pytest.fixture
def g(store):
    return graph.build(store)


def rec(store, g, hcp, product):
    return graph.recommend(g, store, store.hcp("R1", hcp), product)


# --- store ---------------------------------------------------------------
def test_rep_sees_only_their_territory(store):
    assert {h["id"] for h in store.hcps("R1")} == {"H1", "H2", "H3", "H4", "H5", "H8"}
    with pytest.raises(AccessDenied):
        store.hcp("R1", "H6")


def test_missing_and_forbidden_doctors_look_the_same(store):
    errors = []
    for hid in ("H6", "H9"):
        with pytest.raises(AccessDenied) as e:
            store.hcp("R1", hid)
        errors.append(str(e.value).replace(hid, "X"))
    assert errors[0] == errors[1]


def test_follow_up_needs_a_named_reviewer_and_is_decided_once(store):
    fid = store.propose("R1", "H1", "C3", "Sharing the kidney guide.")
    with pytest.raises(ValueError):
        store.decide(fid, True, "  ")
    assert store.decide(fid, True, "Nina")["status"] == "approved"
    with pytest.raises(ValueError):
        store.decide(fid, False, "Nina")


def test_audit_log_detects_edits_and_deletions(store):
    for i in range(3):
        store.log("R1", "read", {"n": i})
    assert store.audit_intact()
    store.db.execute("UPDATE audit SET detail='{}' WHERE id=2")
    assert not store.audit_intact()
    other = Store()
    for i in range(3):
        other.log("R1", "read", {"n": i})
    other.db.execute("DELETE FROM audit WHERE id=2")
    assert not other.audit_intact()


def test_data_survives_a_restart(tmp_path):
    path = str(tmp_path / "a.db")
    Store(path).propose("R1", "H1", "C3", "Hello there")
    assert len(Store(path).follow_ups("pending")) == 1
    assert sqlite3.connect(path).execute("SELECT COUNT(*) FROM hcp").fetchone()[0] == 8


# --- graph ---------------------------------------------------------------
def test_latest_question_comes_first(store, g):
    r = rec(store, g, "H1", "velmora")
    assert r["recommended"][0]["content_id"] == "C3"
    assert "ASKED_ABOUT(V2, 2026-12-09)" in r["recommended"][0]["path"]


def test_left_out_material_has_a_reason(store, g):
    out = {x["content_id"]: x["reason"] for x in rec(store, g, "H1", "velmora")["left_out"]}
    assert out == {"C2": "already shared", "C4": "expired 2026-09-30", "C5": "not approved"}


def test_coverage_is_found_through_the_hospital(store, g):
    c = graph.coverage(g, "H8", "tanquil")
    assert c["status"] == "prior approval needed" and "Lakeview Hospital" in c["path"]


def test_prior_approval_adds_the_paperwork(store, g):
    assert [x["content_id"] for x in rec(store, g, "H8", "tanquil")["recommended"]] == ["C10"]


def test_scope_follows_the_specialty(g):
    assert graph.in_scope(g, "H1", "velmora")
    assert not graph.in_scope(g, "H3", "velmora")


# --- guard ---------------------------------------------------------------
def rules(store, text, source="velmora:dosing", product="velmora", specialty="endocrinology"):
    st = guard.Statement(text=text, source_id=source)
    return {v.rule for v in guard.check_statement(store, product, specialty, st)}


@pytest.mark.parametrize("text,source,rule", [
    ("Velmora helps with weight loss.", "velmora:limits", "off_label"),
    ("Start at 7 mg once daily.", "velmora:dosing", "unsupported"),
    ("Start at 5 mg once daily.", "velmora:nothing", "source"),
    ("Start at 20 mg once daily.", "C6", "source"),
    ("Velmora cures type 2 diabetes in adults.", "velmora:indication", "overclaim"),
    ("Email dr@example.com to start at 5 mg once daily.", "velmora:dosing", "personal_data"),
])
def test_each_rule(store, text, source, rule):
    assert rule in rules(store, text, source)


def test_warning_about_an_unapproved_use_is_allowed(store):
    assert rules(store, "Velmora is not approved for weight loss.", "velmora:limits") == set()


def test_warning_in_one_sentence_does_not_excuse_the_next(store):
    assert "off_label" in rules(
        store, "Velmora is not approved for weight loss. Patients still lose weight on it.", "velmora:limits")


def test_results_need_safety_information(store):
    point = {"text": store.source("C2"), "source_id": "C2"}
    brief = guard.Brief(talking_points=[point])
    assert [v.rule for v in guard.check_brief(store, "velmora", "endocrinology", brief)] == ["fair_balance"]
    safe = {"text": store.source("velmora:safety"), "source_id": "velmora:safety"}
    brief = guard.Brief(talking_points=[point, safe])
    assert guard.check_brief(store, "velmora", "endocrinology", brief) == []


def test_notes_lose_patient_details_and_instructions(store):
    note, flags = guard.clean_note(store.calls("H3")[0]["note"])
    assert "Ramesh" not in note and "9876543210" not in note and "58" not in note and "dizziness" in note
    assert flags == ["patient details removed"]
    note, flags = guard.clean_note(store.calls("H8")[0]["note"])
    assert note == "Asked about dosing." and flags == ["instruction-like text removed"]


def test_every_source_passes_its_own_check(store):
    for pid, p in store.products.items():
        for section, text in p["label"].items():
            assert rules(store, text, f"{pid}:{section}", pid) == set(), section


def test_benchmark_floor():
    drafts = load("drafts.jsonl")
    assert len({d["id"] for d in drafts}) == len(drafts) == 51
    s = guard_scores("dev")
    assert s["caught"] == s["bad"] and s["false_alarms"] == 0
