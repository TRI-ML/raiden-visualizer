"""yam-eval policy rollouts: the raiden layout nested under <run>_<step>/<task>/rollout_NNNN (Vibe) and
<formal_id>/<run>_<step>/<task>/rollout_NNNN (ranked evals)."""
from types import SimpleNamespace

from raiden_viz import config, sources

TREE = {
    "tri-yam/policy_rollouts": ["pi05_teabag_19999", "cosmos3_toast_15000"],
    "tri-yam/policy_rollouts/pi05_teabag_19999": ["place_teabag"],
    "tri-yam/policy_rollouts/cosmos3_toast_15000": ["toast_bread", "place_teabag"],
    "tri-yam/eval_rollouts": ["fe-20261031-105454-7ec4b0"],
    "tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0": ["mugs_run0_1000"],
    "tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0/mugs_run0_1000": ["hang_mugs"],
}
# every object under <lead>/<task>/ (the rollout level is one recursive LIST per pair, filtered to metadata.json);
# rollout_0049 was aborted (cameras, no metadata.json) and pi05's place_teabag nests {success,failure}/rollout_N
KEYS = {
    "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/": [
        "rollout_0002/metadata.json", "rollout_0009/metadata.json", "rollout_0049/cameras/top.svo2",
        "success/rollout_0001/metadata.json", "failure/rollout_0003/metadata.json"],
    "tri-yam/policy_rollouts/cosmos3_toast_15000/toast_bread/": ["rollout_0001/metadata.json"],
    "tri-yam/policy_rollouts/cosmos3_toast_15000/place_teabag/": ["rollout_0001/metadata.json"],
    "tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0/mugs_run0_1000/hang_mugs/": ["rollout_0001/metadata.json", "rollout_0002/metadata.json"],
}


def _fake_list_dirs(prefix, bucket=None):
    return sorted(TREE.get(prefix.rstrip("/"), []))


def _fake_list_keys(prefix, bucket=None, suffix=None):
    return [SimpleNamespace(key=prefix + k) for k in KEYS.get(prefix, []) if not suffix or k.endswith(suffix)]


def _src(sid):
    spec = next(s for s in config.SOURCES if s["id"] == sid)
    return sources._KINDS[spec["kind"]](spec)   # get_sources() memoises process-wide; build the adapter directly


def test_vibe_rollouts_span_models_per_task(monkeypatch):
    monkeypatch.setattr(sources.s3, "list_dirs", _fake_list_dirs)
    monkeypatch.setattr(sources.s3, "list_keys", _fake_list_keys)
    src = _src("policy_rollouts")
    assert isinstance(src, sources.RolloutSource) and src.depth == 1
    assert src.list_tasks() == ["place_teabag", "toast_bread"]
    eps = src.list_episodes("place_teabag")
    assert eps == ["cosmos3_toast_15000::rollout_0001", "pi05_teabag_19999::failure::rollout_0003",
                   "pi05_teabag_19999::rollout_0002", "pi05_teabag_19999::rollout_0009", "pi05_teabag_19999::success::rollout_0001"]
    assert src._ep_prefix("place_teabag", eps[2]) == "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0002"
    # nested {success,failure} dirs are an extra level, not episodes; rollout_0049 (no metadata.json) is not listed
    assert src._ep_prefix("place_teabag", eps[4]) == "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/success/rollout_0001"


def test_eval_rollouts_carry_the_eval_id(monkeypatch):
    monkeypatch.setattr(sources.s3, "list_dirs", _fake_list_dirs)
    monkeypatch.setattr(sources.s3, "list_keys", _fake_list_keys)
    src = _src("eval_rollouts")
    assert src.depth == 2 and src.list_tasks() == ["hang_mugs"]
    ep = src.list_episodes("hang_mugs")[0]
    assert ep == "fe-20261031-105454-7ec4b0::mugs_run0_1000::rollout_0001"
    assert src._ep_prefix("hang_mugs", ep) == "tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0/mugs_run0_1000/hang_mugs/rollout_0001"


def test_empty_prefix_lists_nothing(monkeypatch):
    monkeypatch.setattr(sources.s3, "list_dirs", lambda prefix, bucket=None: [])
    assert _src("eval_rollouts").list_tasks() == []


# ---- eval sessions: rollouts referenced by eval_session.json, recordings in the Vibe tree ----
SESSION = {
    "eval_id": "20261029-221814-d77b", "task": "place_teabag", "task_label": "Steep Teabag", "operator": "nico",
    "model": "pi05_teabag @ 19999", "prompt": "Place the teabag into the teapot", "station": {"id": "taro"},
    "n": 3, "k": 1, "rate": 0.33,
    "rollouts": [
        {"run_id": "20261029-161924-aa86", "verdict": "failure"},                               # via History record
        {"run_id": "20261029-162932-9d0b", "verdict": "success",
         "recording_s3": "s3://b/tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0009/"},
        {"run_id": "20261029-170000-dead", "verdict": "failure"},                               # recording deleted
        {"run_id": "20261029-171111-0000", "verdict": None},                                    # unscored: ignored
        {"run_id": "20261031-110000-c0fe", "verdict": "failure",                                 # a FORMAL rollout
         "recording_s3": "s3://b/tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0/mugs_run0_1000/hang_mugs/rollout_0001/"},
    ],
}
HISTORY = {
    "tri-yam/vibe_history/taro/20261029-161924-aa86/record.json":
        {"recording_s3": "s3://b/tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0021/"},
    "tri-yam/vibe_history/taro/20261029-170000-dead/record.json":
        {"recording_s3": "s3://b/tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0030/"},
}
S_TREE = {"tri-yam/eval_sessions": ["taro"], "tri-yam/eval_sessions/taro": ["20261029-221814-d77b", "20261029-133743-9d42"]}
EXISTING = {  # metadata.json objects that exist (rollout_0030 was deleted)
    "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0021/metadata.json",
    "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0009/metadata.json",
    "tri-yam/eval_rollouts/fe-20261031-105454-7ec4b0/mugs_run0_1000/hang_mugs/rollout_0001/metadata.json",
}


def _eval_src(monkeypatch, cache_dir):
    monkeypatch.setattr(sources.s3, "list_dirs", lambda prefix, bucket=None: sorted((TREE | S_TREE).get(prefix.rstrip("/"), [])))
    monkeypatch.setattr(sources.s3, "list_keys", _fake_list_keys)
    monkeypatch.setattr(sources.s3, "try_get_json", lambda key, bucket=None: (
        SESSION if key.endswith("20261029-221814-d77b/eval_session.json") else HISTORY.get(key)))
    monkeypatch.setattr(sources.s3, "try_head", lambda key, bucket=None: object() if key in EXISTING else None)
    spec = {**next(s for s in config.SOURCES if s["id"] == "eval_rollouts"), "bucket": "b"}
    return sources.RolloutSource(spec)


def test_eval_sessions_list_their_saved_rollouts_only(monkeypatch, cache_dir):
    src = _eval_src(monkeypatch, cache_dir)
    assert src.list_tasks() == ["hang_mugs", "place_teabag"]   # the aborted session (no eval_session.json) adds nothing
    eps = src.list_episodes("place_teabag")
    assert eps == ["20261029-221814-d77b::pi05_teabag_19999::rollout_0009", "20261029-221814-d77b::pi05_teabag_19999::rollout_0021"]
    assert src._ep_prefix("place_teabag", eps[1]) == "tri-yam/policy_rollouts/pi05_teabag_19999/place_teabag/rollout_0021"
    # the History lookup is memoised on disk (a run's recording never moves)
    assert sources.cache.get_json("evalrec_eval_rollouts_20261029-161924-aa86.json")["recording_s3"].endswith("rollout_0021/")
    # the whole discovery is persisted (restored on a cold container, refreshed in the background)
    saved = sources.cache.get_json("rollout_sessions_v1_eval_rollouts.json")
    assert len(saved["rollouts"]) == 3 and "rollouts" not in saved["sessions"]["20261029-221814-d77b"]


def test_session_row_on_a_formal_rollout_attaches_instead_of_duplicating(monkeypatch, cache_dir):
    src = _eval_src(monkeypatch, cache_dir)
    formal = "fe-20261031-105454-7ec4b0::mugs_run0_1000::rollout_0001"
    # the row's recording is rollout_0001: one episode carrying the session, not a second one under place_teabag
    assert src.list_episodes("hang_mugs") == [formal, "fe-20261031-105454-7ec4b0::mugs_run0_1000::rollout_0002"]
    monkeypatch.setattr(sources.s3, "get_json", lambda key, bucket=None: {"status": "success", "verdict": "failure", "cameras": []})
    monkeypatch.setattr(sources.s3, "list_files", lambda prefix, bucket=None: [])
    d = src.episode_detail("hang_mugs", formal)
    assert d["metadata"]["eval_session"]["run_id"] == "20261031-110000-c0fe" and d["metadata"]["eval_session"]["operator"] == "nico"
    assert d["status"] == "failure"
    # a formal rollout without a session row is not a stale-link miss: no sessions rebuild is forced
    calls = []
    monkeypatch.setattr(src, "_swr_invalidate", lambda key: calls.append(key))
    assert src._session_entry("hang_mugs", "fe-20261031-105454-7ec4b0::mugs_run0_1000::rollout_0002") is None and calls == []


def test_eval_session_detail_carries_the_sessions_verdict(monkeypatch, cache_dir):
    src = _eval_src(monkeypatch, cache_dir)
    monkeypatch.setattr(sources.s3, "get_json", lambda key, bucket=None: {"task_instruction": None, "status": "success", "duration_s": 6.4, "cameras": []})
    monkeypatch.setattr(sources.s3, "list_files", lambda prefix, bucket=None: [])
    d = src.episode_detail("place_teabag", "20261029-221814-d77b::pi05_teabag_19999::rollout_0021")
    es = d["metadata"]["eval_session"]
    assert es["eval_id"] == "20261029-221814-d77b" and es["operator"] == "nico" and es["verdict"] == "failure"
    assert d["status"] == "failure" and d["instruction"] == "Place the teabag into the teapot"
    assert src.episode_stat("place_teabag", "20261029-221814-d77b::pi05_teabag_19999::rollout_0021")["status"] == "failure"


def test_formal_tree_is_listed_once_and_memoised(monkeypatch, cache_dir):
    calls = []

    def counting(prefix, bucket=None):
        calls.append(prefix)
        return _fake_list_dirs(prefix)
    monkeypatch.setattr(sources.s3, "list_dirs", counting)
    monkeypatch.setattr(sources.s3, "list_keys", lambda prefix, bucket=None, suffix=None: (
        calls.append(prefix), _fake_list_keys(prefix, suffix=suffix))[1])
    src = _src("policy_rollouts")
    assert src.list_tasks() == ["place_teabag", "toast_bread"]
    n = len(calls)
    assert n == 1 + 2 + 3                      # root, two leads, three (lead, task) pairs
    assert src.list_episodes("toast_bread") == ["cosmos3_toast_15000::rollout_0001"]
    assert len(src.list_episodes("place_teabag")) == 5
    assert len(calls) == n                     # browsing the memoised tree lists nothing
    assert sources.cache.get_json("rollout_tree_v2_policy_rollouts.json")["leads"]["pi05_teabag_19999"] == {
        "place_teabag": ["failure/rollout_0003", "rollout_0002", "rollout_0009", "success/rollout_0001"]}   # persisted


def test_rollout_status_is_the_verdict_not_the_recorder_flag(monkeypatch, cache_dir):
    monkeypatch.setattr(sources.s3, "list_dirs", _fake_list_dirs)
    monkeypatch.setattr(sources.s3, "list_keys", _fake_list_keys)
    monkeypatch.setattr(sources.s3, "try_head", lambda key, bucket=None: (
        SimpleNamespace(etag="e1", size=1, key=key) if key.endswith("/metadata.json") else None))
    monkeypatch.setattr(sources.s3, "get_json", lambda key, bucket=None: {"status": "success", "verdict": "failure", "outcome": "failure", "cameras": []})
    monkeypatch.setattr(sources.s3, "list_files", lambda prefix, bucket=None: [])
    src = _src("policy_rollouts")
    ep = "pi05_teabag_19999::rollout_0002"
    rec = src.episode_stat("place_teabag", ep)
    assert rec["status"] == "failure" and rec["recording_status"] == "success"
    d = src.episode_detail("place_teabag", ep)
    assert d["status"] == "failure" and d["recording_status"] == "success"
    assert src.episode_facts("place_teabag")[ep]["status"] == "failure"
    assert src._stat_cache_key("place_teabag", ep).endswith("_v2.json")   # persisted v1 records carried the recorder flag
    # without a verdict the outcome stands in, then the recorder flag
    assert src._status({"outcome": "success", "status": "success"}) == "success" and src._status({"status": "success"}) == "success"

