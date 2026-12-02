"""Part 7 checks that need no LLM key: the number check, the tool loop, and the fallback."""
import httpx
import pytest

from src.geomine import analyst
from src.geomine.analyst import grounding, numbers
from tests.test_api import CLONCURRY, client, pytestmark  # noqa: F401  (shared fixture and skip rule)


def test_numbers_skip_list_markers_and_cell_ids():
    text = "1. Score 88.41 at c_59_399, −20.70 S\n2) capture 89.7% of 29 cells; driver S5"
    assert numbers(text) == ["88.41", "-20.70", "89.7", "29"]


@pytest.mark.parametrize("answer,ok", [
    ("score 88.4, percentile 98", True),     # rounded from 88.41 and 98.2
    ("lat 20.70 S", True),                   # sign dropped, -20.6979 rounds to 20.70
    ("captures 89.7% of deposits", True),    # fraction 0.897 shown as a percent
    ("top 10% of the area", True),           # the 10 inside the key capture_at_10pct
    ("score 88.5", False),                   # wrong at the answer's own precision
    ("a 15% chance of 10 Mt", False),        # invented numbers
])
def test_grounding_allows_rounding_but_not_invention(answer, ok):
    tool = {"score": 88.41, "percentile": 98.2, "lat": -20.6979, "capture_at_10pct": 0.897}
    assert grounding(answer, [tool])["grounded"] is ok


def test_loop_calls_tool_then_answers(client, monkeypatch):
    replies = iter([
        {"tool_calls": [{"id": "1", "function": {"name": "explain", "arguments": '{"lat": -20.7, "lon": 140.5}'}}]},
        None,  # filled from the tool result below
    ])

    def fake_chat(messages, tool_choice="auto", deadline=None):
        r = next(replies)
        if r is None:
            score = messages[-1]["content"].split('"score": ')[1].split(",")[0]
            return {"content": f"The score is {score}."}
        return r
    monkeypatch.setattr(analyst, "chat", fake_chat)
    out = client.post("/ask", json={"question": "Score near Cloncurry?"}).json()
    assert out["available"] and out["grounding"]["grounded"] and "88.41" in out["answer"]
    assert out["tool_calls"][0]["name"] == "explain" and out["tool_calls"][0]["result"]["score"] == 88.41


def test_invented_number_gets_one_repair(client, monkeypatch):
    replies = iter([{"content": "There is a 37% chance of a deposit."}, {"content": "I cannot give a probability."}])
    monkeypatch.setattr(analyst, "chat", lambda m, tool_choice="auto", deadline=None: next(replies))
    out = client.post("/ask", json={"question": "Chance of a deposit?"}).json()
    assert out["grounding"] == {"numbers_checked": 0, "unsupported": [], "grounded": True, "repaired": True}


def test_timeout_retries_once_then_friendly_message(client, monkeypatch):
    calls = []

    def slow(*a, **k):
        calls.append(1)
        raise httpx.ReadTimeout("slow")
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    monkeypatch.setattr(analyst.httpx, "post", slow)
    r = client.post("/ask", json={"question": "Score near Cloncurry?"})
    assert r.status_code == 200 and r.json()["available"] is False and len(calls) == 2
    assert client.get("/cell", params=CLONCURRY).status_code == 200  # the rest keeps working


def test_bad_tool_arguments_come_back_as_errors(client):
    from src.geomine.api import app
    assert "error" in analyst.run_tool(app, "explain", {"lat": "north"})
    assert "error" in analyst.run_tool(app, "drop_tables", {})


def test_spelled_out_numbers_are_not_a_loophole():
    g = grounding("score of eighty-eight point four one, a fifty percent chance; three drivers", [{"score": 88.41}])
    assert not g["grounded"] and {"eighty", "fifty"} <= set(g["unsupported"])
    assert grounding("three drivers and five targets", [])["grounded"]


def test_invented_claims_fail_against_a_real_explanation(client):
    e = client.get("/explain", params=CLONCURRY).json()  # holds 0.35, 1.00, c_59_399, D3 ...
    assert grounding("Score 88.41, percentile 98.2.", [e])["grounded"]
    for claim in ["a 35% chance", "100% certain", "59 deposits nearby", "399 m deep"]:
        assert not grounding(claim, [e])["grounded"], claim


def test_whole_question_has_a_deadline(client, monkeypatch):
    def tool_forever(messages, tool_choice="auto", deadline=None):
        return {"tool_calls": [{"id": "1", "function": {"name": "validation", "arguments": "{}"}}]}
    monkeypatch.setattr(analyst, "DEADLINE_S", -1)  # already past: must stop before calling the LLM
    monkeypatch.setattr(analyst, "chat", tool_forever)
    out = client.post("/ask", json={"question": "Anything?"}).json()
    assert out["available"] is False and "no answer within" in out["message"]


def test_env_file_is_parsed_not_executed(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# comment\nGM_A= spaced value \nGM_B=from_file\nGM_C=\"quoted\"\nGM_D='single'\n$(echo nope)\n")
    monkeypatch.setenv("GM_B", "from_shell")
    for k in ("GM_A", "GM_C", "GM_D"):
        monkeypatch.delenv(k, raising=False)
    analyst.load_env(env)
    assert analyst.os.environ["GM_A"] == "spaced value" and analyst.os.environ["GM_B"] == "from_shell"
    assert analyst.os.environ["GM_C"] == "quoted" and analyst.os.environ["GM_D"] == "single"  # quotes dropped, as Docker does
    for k in ("GM_A", "GM_C", "GM_D"):
        monkeypatch.delenv(k)


def test_each_llm_request_gets_only_the_time_left(monkeypatch):
    import time
    seen = []

    def fake_post(*a, timeout, **k):
        seen.append(timeout)
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    monkeypatch.setattr(analyst.httpx, "post", fake_post)
    analyst.chat([], deadline=time.monotonic() + 3)
    assert seen[0] <= 3


@pytest.mark.parametrize("reply", [{"error": "busy"}, {"choices": []},
                                   {"choices": [{"message": {"tool_calls": [{"function": {"name": "explain"}}]}}]}])
def test_odd_llm_reply_gives_friendly_message(client, monkeypatch, reply):
    monkeypatch.setenv("LLM_API_KEY", "test-not-a-key")
    monkeypatch.setattr(analyst.httpx, "post", lambda *a, **k: httpx.Response(200, json=reply))
    r = client.post("/ask", json={"question": "Score near Cloncurry?"})
    assert r.status_code == 200 and r.json()["available"] is False and "unexpected shape" in r.json()["message"]


def test_ask_needs_lat_and_lon_together(client):
    assert client.post("/ask", json={"question": "Here?", "lat": -20.7}).status_code == 422
