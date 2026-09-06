import importlib.util, json, os, sys, tempfile, types
spec = importlib.util.spec_from_file_location("gw", os.path.join(os.path.dirname(os.path.abspath(__file__)), "gateway.py"))
gw = importlib.util.module_from_spec(spec); spec.loader.exec_module(gw)

# 1. no registry -> single default project from AGENT_CI_URL
gw.PROJECTS_FILE = "/nonexistent/projects.json"; os.environ.pop("AGENT_CI_PROJECTS", None)
assert gw.agentci_projects() == [{"name": "default", "url": gw.AGENT_CI_URL}]
assert gw.agentci_project_for("") == ("default", gw.AGENT_CI_URL)

# 2. registry file, re-read on mtime change, unknown name -> None
d = tempfile.mkdtemp(); gw.PROJECTS_FILE = os.path.join(d, "projects.json")
json.dump([{"name": "x-scraping", "url": "http://127.0.0.1:8765/"},
           {"name": "snoopy_frog", "url": "http://127.0.0.1:8766"},
           {"name": "", "url": "bad"}, {"name": "snoopy_frog", "url": "dup"}], open(gw.PROJECTS_FILE, "w"))
assert [p["name"] for p in gw.agentci_projects()] == ["x-scraping", "snoopy_frog"]
assert gw.agentci_project_for("project=snoopy_frog&run_id=1") == ("snoopy_frog", "http://127.0.0.1:8766")
assert gw.agentci_project_for("") == ("x-scraping", "http://127.0.0.1:8765")
assert gw.agentci_project_for("project=nope") == (None, None)
assert gw._strip_project("project=snoopy_frog&run_id=1&file=a.md") == "run_id=1&file=a.md"

# 3. states: probe with a fake urlopen (one online, one dead)
class R:
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def read(self): return self.body
def fake_urlopen(url, timeout=0):
    if "8765" in url:
        return R(json.dumps({"active_run": {"task_id": "TASK-7.5", "status": "REVIEWING"},
                             "human_required": False, "project_root": "/x"}).encode())
    raise OSError("refused")
gw.urllib.request.urlopen = fake_urlopen
st = gw.agentci_project_states(ttl=0)
assert st[0]["online"] and st[0]["task"] == "TASK-7.5" and st[0]["status"] == "REVIEWING"
assert st[1]["online"] is False and st[1]["name"] == "snoopy_frog"

# 4. env var wins over the file
os.environ["AGENT_CI_PROJECTS"] = json.dumps([{"name": "only", "url": "http://h:1"}])
assert gw.agentci_projects() == [{"name": "only", "url": "http://h:1"}]
print("gateway project registry: all checks passed")

# --- LAN token -------------------------------------------------------------
import tempfile as _tf
gw.TOKEN_FILE = os.path.join(_tf.mkdtemp(), "lan-token.txt")
os.environ.pop("GATEWAY_TOKEN", None)
t1 = gw.lan_token()
assert len(t1) >= 20 and gw.lan_token() == t1, "token is generated once and reused"
assert oct(os.stat(gw.TOKEN_FILE).st_mode)[-3:] == "600", "token file is private"
os.environ["GATEWAY_TOKEN"] = "from-env"
assert gw.lan_token() == "from-env", "the environment wins"
os.environ.pop("GATEWAY_TOKEN")

# --- chat snapshot ---------------------------------------------------------
class _R:
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def read(self): return self.body
def _fake(url, timeout=0):
    if url.endswith("/api/status"):
        return _R(json.dumps({
            "active_run": {"task_id": "TASK-3.6", "status": "BUILDING", "attempt": 2},
            "last_finished": {"task_id": "TASK-3.4", "status": "PASSED"},
            "tasks": [{"id": "TASK-3.6", "state": "ELIGIBLE"}, {"id": "TASK-9", "state": "BLOCKED"}],
            "human_required": False,
            "suggestion": {"kind": "running", "text": "the pipeline is working",
                           "required": {"headline": "Fix the environment, then re-run.",
                                        "steps": ["clean /tmp", "re-run"]}},
            "escalation": {"alive": True, "task_id": "TASK-3.6"},
        }).encode())
    if url.endswith("/api/transcript"):
        return _R(json.dumps({"rows": [{"attempt": 2, "from": "reviewer", "to": "supervisor",
                                        "kind": "verdict", "summary": "FIX · 1 blocking issue"}]}).encode())
    raise OSError("no")
gw.urllib.request.urlopen = _fake
snap = gw.chat_snapshot("http://x", "snoopy")
for expected in ("PROJECT: snoopy", "TASK-3.6 BUILDING", "1 blocked, 1 eligible",
                 "REQUIRED ACTION: Fix the environment", "1. clean /tmp",
                 "escalation is working on TASK-3.6", "reviewer -> supervisor"):
    assert expected in snap, f"snapshot missing: {expected}\n{snap}"

# the system prompt must carry the pipeline's invariant into every answer
assert "no model can pass one" in gw.CHAT_SYSTEM
print("gateway LAN token + chat snapshot: all checks passed")
