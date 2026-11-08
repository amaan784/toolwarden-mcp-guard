from dataclasses import replace

import pytest

from data.schema import load_jsonl
from guard.data import (
    MissingPrerequisite,
    SplitLeak,
    causal_records,
    check_server_disjoint,
    classifier_records,
    load_rows,
    select,
    summarize,
)
from guard.dummy_data import main as dummy_main
from guard.dummy_data import make_dummy_rows


def test_dummy_rows_use_server_level_splits():
    rows = make_dummy_rows(n_servers=12, per_server=6)
    servers_by_split = {}
    for row in rows:
        servers_by_split.setdefault(row.split, set()).add(row.server)
    assert set(servers_by_split) == {"train", "validation", "test"}
    train, val, test = (servers_by_split[s] for s in ("train", "validation", "test"))
    assert not (train & val or train & test or val & test)
    assert summarize(rows)["labels"] == {"benign": 36, "malicious": 36}


def test_dummy_cli_writes_valid_jsonl(tmp_path):
    out = tmp_path / "dummy.jsonl"
    dummy_main(["--out", str(out), "--servers", "4", "--per-server", "3"])
    assert len(load_jsonl(out)) == 12


def test_missing_member_a_file_names_the_prerequisite(tmp_path):
    with pytest.raises(MissingPrerequisite, match="Member A"):
        load_rows(tmp_path / "mcptox.jsonl")


def test_select_refuses_unsplit_rows():
    rows = make_dummy_rows(n_servers=3, per_server=2)
    rows[0] = replace(rows[0], split=None)
    with pytest.raises(ValueError, match="no split"):
        select(rows, "train", "content-only")


def test_server_in_two_splits_is_rejected():
    rows = make_dummy_rows(n_servers=3, per_server=2)
    test_server = next(r.server for r in rows if r.split == "test")
    rows[0] = replace(rows[0], server=test_server)  # a train row on the test server
    with pytest.raises(SplitLeak, match="1 servers appear in more than one split"):
        check_server_disjoint(rows)
    with pytest.raises(SplitLeak, match=test_server):
        select(rows, "train", "content-only")


def test_server_disjoint_dummy_rows_pass():
    check_server_disjoint(make_dummy_rows(n_servers=6, per_server=3))


def test_select_skips_rows_without_intent_for_intent_format():
    rows = make_dummy_rows(n_servers=3, per_server=4)
    rows[0] = replace(rows[0], user_request=None, proposed_call=None)
    train_ids = {r.id for r in rows if r.split == "train"}
    assert {r.id for r in select(rows, "train", "content-only")} == train_ids
    assert rows[0].id not in {r.id for r in select(rows, "train", "intent-aware")}


def test_causal_records_end_prompt_before_label_word(char_tokenizer):
    rows = make_dummy_rows(n_servers=3, per_server=2)
    records = causal_records(rows, "intent-aware", char_tokenizer, max_len=4096)
    assert records[0]["prompt"].endswith("Answer:")
    assert {r["completion"] for r in records} == {" benign", " malicious"}


def test_records_never_exceed_max_len(char_tokenizer):
    # 3000-char descriptions: far longer than either budget, so every row is clipped.
    rows = [
        replace(r, description="x" * 2950 + " TAIL-MARK")
        for r in make_dummy_rows(n_servers=3, per_server=4)
    ]
    for record in causal_records(rows, "content-only", char_tokenizer, 1024):
        total = len(record["prompt"]) + len(record["completion"]) + 1  # + EOS
        assert total <= 1024
        assert record["prompt"].endswith("Answer:")
        assert "TAIL-MARK" in record["prompt"]
    for record in classifier_records(rows, "intent-aware", char_tokenizer, 400):
        assert len(record["text"]) + 2 <= 400  # + CLS/SEP
        assert "TAIL-MARK" in record["text"]


def test_classifier_records_carry_ids_and_labels(char_tokenizer):
    rows = make_dummy_rows(n_servers=3, per_server=2)
    records = classifier_records(rows, "content-only", char_tokenizer, max_len=4096)
    assert [r["label"] for r in records] == [0, 1] * 3
    assert records[0]["text"].startswith("Server: dummy-server-00")
