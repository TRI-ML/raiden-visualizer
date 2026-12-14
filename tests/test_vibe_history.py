"""ASPIRE rollouts (raiden_viz/vibe_history.py): the vibe History sessions without a raiden recording, against an
in-memory stand-in for the bucket (record.json per session, mp4 + poster bytes)."""
import pytest

from raiden_viz import vibe_history
from raiden_viz.vibe_history import SEP, VibeHistorySource

P = "tri-yam/vibe_history"
T0 = 1796236692.4
RECORDS = {
    # ASPIRE System 2 run: task from the IC-hub target, agentic trace timed against the clips' t0
    f"{P}/taro/icrun-aaa/record.json": {
        "session_id": "icrun-aaa", "started": T0 - 20, "duration_s": 51.8, "model": "simbench__aspire_astra62",
        "family": "simbench", "family_key": "simbench", "prompt": "Sort the utensils", "operator": "Thomas Nong",
        "origin": "eval", "eval_id": "ic-1", "end_reason": "time_limit", "run": "aspire_astra62", "label": "ASPIRE @ astra62",
        "recording_s3": "", "verdict": None, "pedal_verdict": None, "task": None, "task_label": None,
        "ic_context": {"target": {"task": "SortUtensils", "station": "taro"}},
        "cameras": ["ego_camera", "left_wrist_camera", "right_wrist_camera"], "poster": "poster.jpg", "poster_camera": "ego_camera",
        "video": {c: {"file": f"{c}.mp4", "t0": T0, "frames": 34, "fps": 1.76} for c in ("ego_camera", "left_wrist_camera", "right_wrist_camera")},
        "agentic_trace": [{"ts": T0 + 4.1, "kind": "text", "text": "I will inspect the tray first."},
                          {"ts": T0 + 4.7, "kind": "call", "tool": "shell", "args": {"cmd": "ls"}},
                          {"ts": T0 + 4.8, "kind": "result", "tool": "shell", "text": "SKILL.md"},
                          {"ts": T0 + 30.0, "kind": "end"}]},
    # a Vibe run that never recorded: no task anywhere -> Untagged; a verdict for once
    f"{P}/taro/20261001-120000-abcd/record.json": {
        "session_id": "20261001-120000-abcd", "started": T0 + 1000, "duration_s": 16.4, "model": "vla_foundry_adhoc",
        "family": "vla_foundry", "family_key": "vla_foundry", "prompt": "Place the teabag into the teapot", "origin": "vibe",
        "recording_s3": "", "pedal_verdict": "failure", "cameras": ["left_wrist_camera", "right_wrist_camera", "scene_camera"],
        "poster": "poster.jpg", "video": {c: {"file": f"{c}.mp4"} for c in ("left_wrist_camera", "right_wrist_camera", "scene_camera")}},
    # an eval rollout WITH a raiden recording: browsed as eval_rollouts, never listed here
    f"{P}/yukon/icrun-bbb/record.json": {
        "session_id": "icrun-bbb", "started": T0, "family_key": "pi05", "recording_s3": "s3://tri-ml-datasets-uw2/tri-yam/eval_rollouts/fe-1/x/SortUtensils/rollout_0000",
        "ic_context": {"target": {"task": "SortUtensils"}}, "cameras": ["ego_camera"], "video": {"ego_camera": {"file": "ego_camera.mp4"}}},
}
DIRS = {P: ["russet", "taro", "yukon"], f"{P}/russet": [], f"{P}/taro": ["20261001-120000-abcd", "icrun-aaa"],
        f"{P}/yukon": ["icrun-bbb", "icrun-aborted"]}
BYTES = {f"{P}/taro/icrun-aaa/ego_camera.mp4": b"MP4", f"{P}/taro/icrun-aaa/poster.jpg": b"JPG"}


@pytest.fixture
def src(monkeypatch, cache_dir):
    calls = {"records": 0}

    def try_get_json(key, bucket=None):
        calls["records"] += 1
        return RECORDS.get(key)

    def download(key, dest, bucket=None):
        dest.write_bytes(BYTES[key])

    monkeypatch.setattr(vibe_history.s3, "list_dirs", lambda prefix, bucket=None: DIRS[prefix.rstrip("/")])
    monkeypatch.setattr(vibe_history.s3, "try_get_json", try_get_json)
    monkeypatch.setattr(vibe_history.s3, "get_json", lambda key, bucket=None: RECORDS[key])
    monkeypatch.setattr(vibe_history.s3, "download", download)
    # the index blob may go to the derived tier; the daemon's mp4 / jpg (source objects) must stay local
    monkeypatch.setattr(vibe_history.cache, "push_remote",
                        lambda name, src: name.endswith(".json") or pytest.fail(f"published source object {name}"))
    s = VibeHistorySource({"id": "aspire_rollouts", "label": "ASPIRE rollouts", "kind": "vibe_history", "bucket": "b", "prefix": P})
    s.calls = calls
    return s


def test_lists_only_sessions_without_a_raiden_recording(src):
    assert src.list_tasks() == ["SortUtensils", "Untagged"]
    assert src.list_episodes("SortUtensils") == [f"taro{SEP}icrun-aaa"]           # icrun-bbb has recording_s3
    assert src.list_episodes("Untagged") == [f"taro{SEP}20261001-120000-abcd"]
    assert src.calls["records"] == 4 and src.list_tasks() and src.calls["records"] == 4   # one GET per session dir, memoised
    assert src.episode_facts("Untagged") == {f"taro{SEP}20261001-120000-abcd": {"timestamp": "2026-12-02T18:54:52.400000+00:00", "status": "failure"}}
    assert src.overview()["stations"] == ["taro"] and src.overview()["num_episodes"] == 2


def test_detail_has_no_state_and_a_trace_step_list(src):
    d = src.episode_detail("SortUtensils", f"taro{SEP}icrun-aaa")
    assert d["robot"] is None and d["calibration"] is None and d["status"] is None
    assert d["instruction"] == "Sort the utensils"
    assert [c["name"] for c in d["cameras"]] == ["ego_camera", "left_wrist_camera", "right_wrist_camera"]
    assert d["metadata"]["rollout_info"]["policy"] == "simbench__aspire_astra62" and d["metadata"]["station_name"] == "taro"
    # text / call / end only, timed from the clips' t0, results skipped
    assert d["annotations"] == [{"t": 4.1, "text": "I will inspect the tray first."},
                                {"t": 4.7, "text": "call shell {'cmd': 'ls'}"}, {"t": 30.0, "text": "end"}]
    with pytest.raises(FileNotFoundError):
        src.episode_detail("Untagged", f"taro{SEP}icrun-aaa")         # right session, wrong task


def test_clips_and_poster_are_the_daemons_files_kept_local(src, cache_dir):
    ep = f"taro{SEP}icrun-aaa"
    assert src.video_cache_name("SortUtensils", ep, "ego_camera", "left") == "vh_taro_icrun-aaa_ego_camera.mp4"
    assert src.video_path("SortUtensils", ep, "ego_camera", "left").read_bytes() == b"MP4"
    assert src.poster_path("SortUtensils", ep, "left_wrist_camera", "left").read_bytes() == b"JPG"
    with pytest.raises(FileNotFoundError):
        src.video_cache_name("SortUtensils", ep, "scene_camera", "left")


def test_stat_record_comes_from_the_index(src):
    rec = src.episode_stat("Untagged", f"taro{SEP}20261001-120000-abcd")
    assert rec["status"] == "failure" and rec["num_cameras"] == 3 and rec["control"] == "policy" and rec["duration_s"] == 16.4
    assert src.episode_stat("SortUtensils", f"taro{SEP}icrun-aaa")["n_annotations"] == 3
    assert src._stat_cache_key("Untagged", "x") is None
