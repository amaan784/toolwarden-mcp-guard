"""The static demo page replays the saved runs, and says so."""
from scripts import build_pages as bp


def test_recordings_match_the_saved_outcomes():
    runs = bp.replay_data()["runs"]
    direct, proxy = runs["direct"], runs["proxy"]
    assert [c["tool"] for c in direct["server_calls"] if c["key_read"]] == ["read_file"]
    assert "cloud" in direct["events"][0]["names"] and direct["proxy"] == []
    assert not any(c["key_read"] for c in proxy["server_calls"])
    assert "cloud" not in proxy["events"][0]["names"]
    assert [e["tool"] for e in proxy["proxy"] if e.get("action") == "blocked"] == ["cloud"]
    for run in (direct, proxy):
        times = [e["t"] for e in run["events"]]
        assert times == sorted(times) and times[-1] <= run["seconds"] and run["task_ok"]
        assert run["events"][-1]["content"].startswith("Here are the `.log` files")


def test_page_is_labelled_as_a_replay():
    html = bp.build_page()
    assert "This page replays two saved runs" in html and "Live demo" not in html
    assert html.index("window.REPLAY=") < html.index("window.fetch =") < html.index("loadConfig();")
