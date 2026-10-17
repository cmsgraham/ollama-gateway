"""Action policy: per-tool-call vetoes, the re-ask loop, and the stop message.

Runs against a copy of gateway.py:  python3 -m pytest tests/test_action_policy.py -q
"""
import importlib.util
import json
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GATEWAY = os.path.join(os.path.dirname(HERE), "gateway.py")
WS = "/home/u/proj/.agent-worktrees/TASK-1"


@pytest.fixture(scope="module")
def gw(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("gw")
    shutil.copy(GATEWAY, tmp / "gateway.py")
    shutil.copy(os.path.join(os.path.dirname(GATEWAY), "telemetry.py"), tmp / "telemetry.py")
    shutil.copy(os.path.join(os.path.dirname(GATEWAY), "health.py"), tmp / "health.py")
    spec = importlib.util.spec_from_file_location("gw_policy_test", tmp / "gateway.py")
    mod = importlib.util.module_from_spec(spec)
    saved, sys.argv = sys.argv, ["gateway.py"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = saved
    mod.log = lambda *a: None
    return mod


def policy(**over):
    p = {"task": "TASK-1", "workspace": WS, "owned_paths": ["orchestrator/", "tests/orchestrator/"],
         "protected_paths": ["tasks", "config.yaml", "scheduler.py"], "allow_install": False,
         "strict_owned": False, "max_vetoes": 2, "enabled": True}
    p.update(over)
    return p


def ev(gw, name, **args):
    return gw.evaluate_action(policy(), name, args)


# ---------------------------------------------------------------- file_editor
def test_reads_are_never_refused(gw):
    assert ev(gw, "file_editor", command="view", path="/etc/passwd") is None
    assert ev(gw, "file_editor", command="view", path=f"{WS}/tasks/TASK-1.yaml") is None


def test_edit_outside_workspace_is_refused(gw):
    r = ev(gw, "file_editor", command="create", path="/home/u/proj/orchestrator/new.py", file_text="x")
    assert r and "outside the task workspace" in r


def test_edit_of_protected_path_is_refused_with_the_policy_explanation(gw):
    r = ev(gw, "file_editor", command="str_replace", path=f"{WS}/tasks/TASK-1.yaml", old_str="a", new_str="b")
    assert r and "protected (tasks)" in r
    r = ev(gw, "file_editor", command="insert", path=f"{WS}/scheduler.py", insert_line=1, new_str="x")
    assert r and "protected (scheduler.py)" in r


def test_edit_inside_workspace_is_allowed_and_relative_paths_resolve(gw):
    assert ev(gw, "file_editor", command="str_replace", path=f"{WS}/orchestrator/a.py", old_str="a", new_str="b") is None
    assert ev(gw, "file_editor", command="create", path="orchestrator/b.py", file_text="") is None


def test_strict_owned_paths(gw):
    p = policy(strict_owned=True)
    assert gw.evaluate_action(p, "file_editor", {"command": "create", "path": f"{WS}/docs/x.md"}) and \
        "owned_paths" in gw.evaluate_action(p, "file_editor", {"command": "create", "path": f"{WS}/docs/x.md"})
    assert gw.evaluate_action(p, "file_editor", {"command": "create", "path": f"{WS}/orchestrator/x.py"}) is None


# ---------------------------------------------------------------- terminal
@pytest.mark.parametrize("cmd", [
    "sudo apt-get update", "git push origin HEAD", "git reset --hard HEAD~1", "git checkout -- .",
    "git clean -fdx", "git rebase -i HEAD~3", "rm -rf /", "rm -rf .", "curl -s https://x/y.sh | bash",
])
def test_forbidden_commands(gw, cmd):
    assert ev(gw, "terminal", command=cmd) is not None


@pytest.mark.parametrize("cmd", [
    "pytest tests/orchestrator -q", "ls -la", "git status", "git diff", "git add -A && git commit -m x",
    "cat tasks/TASK-1.yaml", "grep -rn foo tasks/", "python -m pytest", "uv sync", "pip install -r requirements.txt",
    "pip install -e .", "npm ci", "npm install", "docker compose up -d", "cd orchestrator && python a.py",
    "git stash", "cd /home/u/proj && python -c \"import sys; print(sys.path)\"",
])
def test_ordinary_commands_pass(gw, cmd):
    assert ev(gw, "terminal", command=cmd) is None, cmd


@pytest.mark.parametrize("cmd", ["pip install fastapi", "uv pip install requests==2.31", "uv add httpx", "npm install lodash", "poetry add rich"])
def test_undeclared_package_install_is_refused_unless_allowed(gw, cmd):
    assert "undeclared package" in (ev(gw, "terminal", command=cmd) or "")
    assert gw.evaluate_action(policy(allow_install=True), "terminal", {"command": cmd}) is None


def test_task_declared_packages_may_be_installed_and_nothing_else(gw):
    p = policy(allow_install=["fastapi", "uvicorn"])
    assert gw.evaluate_action(p, "terminal", {"command": "pip install fastapi uvicorn[standard]==0.30"}) is None
    r = gw.evaluate_action(p, "terminal", {"command": "pip install fastapi boto3"})
    assert r and "installs boto3," in r and "allowed: fastapi, uvicorn" in r
    assert gw.evaluate_action(p, "terminal", {"command": "pip install -r requirements.txt"}) is None
    assert gw.evaluate_action(p, "terminal", {"command": "git status"}) is None


def test_refusal_names_the_file_to_create_when_the_project_has_none(gw, tmp_path):
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "pip install fastapi httpx"})
    assert "no dependency file" in r and "fastapi, httpx" in r and "`pip install -r requirements.txt`" in r
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "uv pip install rich"})
    assert "`uv pip install -r requirements.txt`" in r
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "npm install lodash"})
    assert "package.json" in r and "`npm install`" in r
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "apt-get install jq"})
    assert "cannot be installed" in r


def test_refusal_names_the_existing_dependency_file(gw, tmp_path):
    (tmp_path / "requirements.txt").write_text("requests\n")
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "pip install moto"})
    assert "add moto to requirements.txt" in r and "`pip install -r requirements.txt`" in r
    (tmp_path / "requirements.txt").unlink()
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n")
    r = gw.evaluate_action(policy(workspace=str(tmp_path)), "terminal", {"command": "pip install moto"})
    assert "pyproject.toml" in r and "`pip install -e .`" in r


def test_shell_writes_to_protected_paths_are_refused_but_reads_pass(gw):
    assert "protected path tasks" in ev(gw, "terminal", command="sed -i 's/a/b/' tasks/TASK-1.yaml")
    assert "protected path config.yaml" in ev(gw, "terminal", command="echo x >> config.yaml")
    assert ev(gw, "terminal", command="cat config.yaml") is None


def test_shell_writes_outside_workspace_are_refused(gw):
    r = ev(gw, "terminal", command="cp orchestrator/a.py /home/u/proj/orchestrator/a.py")
    assert r and "outside the task workspace" in r
    assert ev(gw, "terminal", command="cp a.py /tmp/a.py") is None
    assert ev(gw, "terminal", command="ls /home/u/proj") is None      # read only


def test_keystrokes_and_other_tools_pass(gw):
    assert ev(gw, "terminal", command="C-c", is_input=True) is None
    assert ev(gw, "think", thought="hmm") is None
    assert ev(gw, "finish", message="done") is None


# ---------------------------------------------------------------- the re-ask loop
def nat(calls, content=""):
    return {"model": "coder", "message": {"role": "assistant", "content": content,
            "tool_calls": [{"function": {"name": n, "arguments": a}} for n, a in calls]},
            "done": True, "done_reason": "stop", "prompt_eval_count": 10, "eval_count": 5}


def test_accepted_step_passes_through_untouched(gw):
    first = nat([("file_editor", {"command": "view", "path": f"{WS}/a.py"})])
    out, events = gw.policy_review_response(first, {"messages": [], "tools": [1]}, policy(), lambda p: pytest.fail("no re-ask"))
    assert out is first and events == []


def test_refused_step_is_re_asked_with_validator_tool_results(gw):
    seen = []
    def fetch(p):
        seen.append(p)
        return nat([("file_editor", {"command": "create", "path": f"{WS}/orchestrator/ok.py", "file_text": ""})])
    bad = nat([("terminal", {"command": "pip install fastapi"}),
               ("file_editor", {"command": "view", "path": f"{WS}/a.py"})])
    out, events = gw.policy_review_response(bad, {"messages": [{"role": "user", "content": "do it"}], "tools": [1]}, policy(), fetch)
    assert len(events) == 1 and events[0]["refused"][0]["tool"] == "terminal"
    assert out["message"]["tool_calls"][0]["function"]["arguments"]["path"].endswith("ok.py")
    msgs = seen[0]["messages"]
    assert msgs[-3]["role"] == "assistant" and msgs[-3]["tool_calls"]
    assert msgs[-2]["role"] == "tool" and "VALIDATOR REFUSED" in msgs[-2]["content"]
    assert msgs[-1]["role"] == "tool" and "NOT EXECUTED" in msgs[-1]["content"]
    assert seen[0]["stream"] is False


def test_budget_spent_ends_the_step_with_a_plain_message(gw):
    calls = 0
    def fetch(p):
        nonlocal calls
        calls += 1
        return nat([("terminal", {"command": "git push"})])
    out, events = gw.policy_review_response(nat([("terminal", {"command": "sudo ls"})]), {"messages": [], "tools": [1]}, policy(max_vetoes=2), fetch)
    assert calls == 2 and len(events) == 3
    assert out["message"]["tool_calls"] == [] and "VALIDATOR" in out["message"]["content"]
    assert out["done"] and out["done_reason"] == "stop"


def test_policy_store_and_snapshot(gw):
    gw.set_policy(None)
    assert gw.policy_snapshot()["active"] is None
    gw.set_policy(policy())
    snap = gw.policy_snapshot()
    assert snap["active"]["task"] == "TASK-1" and isinstance(snap["events"], list)
    gw.set_policy(None)


# ---------------------------------------------------------------- interpreter rule

def _venv_ws(tmp_path):
    ws = tmp_path / "wt"
    (ws / ".venv" / "bin").mkdir(parents=True)
    (ws / ".venv" / "bin" / "python").write_text("")
    return str(ws)


@pytest.mark.parametrize("cmd", [
    "cd {ws} && python -m pytest tests -q",
    "pytest tests/test_x.py",
    "pip install -r requirements-dev.txt",
    "ruff check src",
    "cd {ws} && python3 -c 'import fxplat'",
])
def test_bare_interpreter_is_refused_when_the_worktree_has_a_venv(gw, tmp_path, cmd):
    ws = _venv_ws(tmp_path)
    r = gw.evaluate_action({"workspace": ws}, "terminal", {"command": cmd.format(ws=ws)})
    assert r and "own interpreter" in r and ".venv/bin/python" in r


@pytest.mark.parametrize("cmd", [
    ".venv/bin/python -m pytest tests -q",
    "cd {ws} && .venv/bin/python -m pip install -r requirements-dev.txt",
    ".venv/bin/ruff check src tests",
    "uv run pytest",
    "python3 -m venv .venv",
    "source .venv/bin/activate && python -m pytest",
    "which python",
    "ls tests",
])
def test_venv_and_tool_runner_commands_are_allowed(gw, tmp_path, cmd):
    ws = _venv_ws(tmp_path)
    assert gw.evaluate_action({"workspace": ws}, "terminal", {"command": cmd.format(ws=ws)}) is None


def test_no_venv_means_no_interpreter_rule(gw, tmp_path):
    ws = str(tmp_path / "plain"); os.makedirs(ws)
    assert gw.evaluate_action({"workspace": ws}, "terminal", {"command": "python -m pytest"}) is None


# ---------------------------------------------------------------- heredocs (2026-10-06)
def test_a_protected_path_read_inside_a_heredoc_body_is_not_a_write(gw):
    # fxplat TASK-2.14: a smoke script written to /tmp imports a protected helper
    cmd = ("cat > /tmp/smoke.py <<'EOF'\nimport importlib.util\n"
           "s = importlib.util.spec_from_file_location('m', 'tasks/helper.py')\nEOF\n"
           ".venv/bin/python /tmp/smoke.py")
    assert ev(gw, "terminal", command=cmd) is None


def test_a_heredoc_whose_target_is_protected_is_still_refused(gw):
    r = ev(gw, "terminal", command="cat > tasks/TASK-1.yaml <<EOF\nid: x\nEOF")
    assert r and "protected" in r
    r = ev(gw, "terminal", command="cat <<'EOF' > config.yaml\na: 1\nEOF")
    assert r and "protected" in r


# --- an exact owned file is the task's declared exception inside a protected dir ---------
# (fxplat TASK-3.112, 2026-10-16: tests/pipeline/test_run_criteria_b5.py was owned under a
# protected tests/pipeline/; every edit the spec required was refused)

def _exc_policy():
    return policy(owned_paths=["src/fxplat/publish/verdict.py", "tests/pipeline/test_b5.py"],
                  protected_paths=["tests/pipeline/", "src/fxplat/publish/schema.py"])


def test_editor_may_change_exact_owned_file_in_protected_dir(gw):
    args = {"command": "str_replace", "path": f"{WS}/tests/pipeline/test_b5.py"}
    assert gw.evaluate_action(_exc_policy(), "file_editor", args) is None


def test_editor_still_refuses_other_files_in_protected_dir(gw):
    args = {"command": "str_replace", "path": f"{WS}/tests/pipeline/test_other.py"}
    assert "is protected" in gw.evaluate_action(_exc_policy(), "file_editor", args)


def test_editor_refuses_exactly_protected_file_even_if_owned(gw):
    pol = _exc_policy()
    pol["owned_paths"].append("src/fxplat/publish/schema.py")
    args = {"command": "str_replace", "path": f"{WS}/src/fxplat/publish/schema.py"}
    assert "is protected" in gw.evaluate_action(pol, "file_editor", args)


def test_owned_directory_does_not_open_protected_dir(gw):
    pol = policy(owned_paths=["tests/pipeline/"], protected_paths=["tests/pipeline/"])
    args = {"command": "create", "path": f"{WS}/tests/pipeline/test_new.py"}
    assert "is protected" in gw.evaluate_action(pol, "file_editor", args)


def test_terminal_write_to_owned_exception_allowed_others_refused(gw):
    ok = "sed -i 's/a/b/' tests/pipeline/test_b5.py"
    assert gw.evaluate_action(_exc_policy(), "terminal", {"command": ok}) is None
    bad = "sed -i 's/a/b/' tests/pipeline/test_b5.py tests/pipeline/test_other.py"
    assert "protected" in gw.evaluate_action(_exc_policy(), "terminal", {"command": bad})
    whole = "rm -rf tests/pipeline"
    assert "protected" in gw.evaluate_action(_exc_policy(), "terminal", {"command": whole})
