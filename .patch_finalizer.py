"""Gateway agent-ci panel: show who finalized each task (local models vs the
Claude Code escalation), using the fields the agent-ci status API now carries."""
from pathlib import Path

p = Path("/home/cmadrigal/ollama-gateway/gateway.py")
t = p.read_text()


def patch(old, new, count=1):
    global t
    assert t.count(old) == count, f"anchor x{t.count(old)}, expected {count}:\n{old[:140]}"
    t = t.replace(old, new)
    print("patched:", old.splitlines()[0][:70])


# a small helper next to acTasks
patch("""function acTasks(st){""",
      """function acFinalizer(x){
  // who actually got this task over the line: the local builder/reviewer, or
  // the Claude Code escalation that runs after max_attempts. Validation stays
  // the only completion authority either way.
  const att = x.attempts?`<span class="dim"> ${x.attempts} att</span>`:'';
  if(x.finalized_by==='claude') return `<span class="s-warn">Claude</span>${att}`;
  if(x.finalized_by==='local')  return `<span class="s-ok">local</span>${att}`;
  if(x.escalations)             return `<span class="s-warn">Claude ran</span>${att}`;
  return att;
}

function acTasks(st){""")

patch("""      `<td class="dim mono">${(x.depends_on||[]).map(acEsc).join(', ')}</td></tr>`;""",
      """      `<td class="dim mono">${(x.depends_on||[]).map(acEsc).join(', ')}</td>`+
      `<td class="mono">${acFinalizer(x)}</td></tr>`;""")

p.write_text(t)
print("gateway.py written")
