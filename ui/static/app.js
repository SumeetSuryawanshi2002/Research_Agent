/* Research Agent control panel — dependency-free frontend. */
(() => {
  'use strict';

  // ------------------------------------------------------------------ utils
  const $ = (sel, el = document) => el.querySelector(sel);
  const el = (tag, attrs = {}, ...children) => {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === 'class') n.className = v;
      else if (k === 'html') n.innerHTML = v;
      else if (k.startsWith('on')) n.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined) n.setAttribute(k, v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined) n.append(c.nodeType ? c : document.createTextNode(String(c)));
    return n;
  };
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmtDur = (s) => {
    if (s == null || isNaN(s)) return '–';
    s = Math.max(0, Math.round(s));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h}h ${m}m` : m ? `${m}m ${r}s` : `${r}s`;
  };
  const fmtTime = (t) => (t ? new Date(t * 1000).toLocaleString(undefined, { hour12: false }) : '–');
  const fmtBytes = (b) => (b < 1024 ? `${b} B` : b < 1048576 ? `${(b / 1024).toFixed(1)} KB` : `${(b / 1048576).toFixed(1)} MB`);
  const fmtNum = (n) => (n == null ? '–' : Number(n).toLocaleString());
  const pill = (status, text) => el('span', { class: `pill ${status}` }, text ?? status);

  async function api(path, opts = {}) {
    const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts, body: opts.body ? JSON.stringify(opts.body) : undefined });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) { /* ignore */ }
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    }
    return res.status === 204 ? null : res.json();
  }

  function toast(msg, kind = '') {
    const t = el('div', { class: `toast ${kind}` }, msg);
    $('#toasts').append(t);
    setTimeout(() => t.remove(), 5200);
  }

  const modal = {
    open(title, body) { $('#modal-title').textContent = title; const b = $('#modal-body'); b.innerHTML = ''; b.append(body); $('#modal').classList.remove('hidden'); },
    close() { $('#modal').classList.add('hidden'); },
  };
  $('#modal-close').onclick = modal.close;
  $('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') modal.close(); });

  // ------------------------------------------------------------------ state / router
  const state = { profiles: null, health: null, timers: [], es: null };
  const clearTimers = () => { state.timers.forEach(clearInterval); state.timers = []; if (state.es) { state.es.close(); state.es = null; } };
  const every = (ms, fn) => { fn(); state.timers.push(setInterval(fn, ms)); };

  const routes = {
    overview: viewOverview, runs: viewRuns, run: viewRun, roles: viewRoles, system: viewSystem,
  };
  function navigate() {
    clearTimers();
    const hash = location.hash.replace(/^#\/?/, '') || 'overview';
    const [name, ...rest] = hash.split('?')[0].split('/'); // '?open=<path>' is read by the Files tab
    document.querySelectorAll('.nav a').forEach((a) => a.classList.toggle('active', a.dataset.route === (name === 'run' ? 'runs' : name)));
    // Fresh container per navigation: in-flight renders of the previous page write into a detached node.
    const view = el('div', { class: 'stack', style: 'gap:0' });
    $('#view').replaceChildren(view);
    (routes[name] || viewOverview)(view, ...rest).catch((e) => { view.append(el('div', { class: 'empty' }, `Error: ${e.message}`)); console.error(e); });
  }
  window.addEventListener('hashchange', navigate);

  function crumbs(...parts) { $('#crumbs').innerHTML = parts.map(esc).join('<span class="sep">/</span>'); }

  async function refreshSidebar() {
    try {
      const [p, h] = await Promise.all([api('/api/profiles'), api('/api/health')]);
      state.profiles = p; state.health = h;
      $('#side-profile').textContent = p.active || '–';
      $('#side-running').textContent = h.running_jobs.length;
      const ok = h.endpoints.filter((e) => e.ok).length;
      $('#side-endpoints').textContent = `${ok}/${h.endpoints.length} up`;
      const cp = $('#conn-pill'); cp.className = 'pill ok'; cp.textContent = 'connected';
    } catch (e) {
      const cp = $('#conn-pill'); cp.className = 'pill err'; cp.textContent = 'backend unreachable';
    }
  }

  // ------------------------------------------------------------------ overview
  async function viewOverview(view) {
    crumbs('Overview');
    const render = async () => {
      const [h, runs] = await Promise.all([api('/api/health'), api('/api/runs')]);
      const running = runs.filter((r) => r.status === 'running');
      const gpus = h.gpus.gpus || [];
      const usedGb = gpus.reduce((a, g) => a + (g.memory_used_mb || 0), 0) / 1024;
      const totGb = gpus.reduce((a, g) => a + (g.memory_total_mb || 0), 0) / 1024;
      view.innerHTML = '';
      view.append(
        el('div', { class: 'grid cols-4' },
          stat('Active runs', running.length, `${runs.length} total workspaces`),
          stat('Profile', h.profile || '–', h.endpoints.map((e) => `${e.name}: ${e.ok ? 'up' : 'down'}`).join(' · ') || 'no endpoints'),
          stat('GPUs', h.gpus.available ? `${gpus.length}` : 'none', h.gpus.available ? `${usedGb.toFixed(1)} / ${totGb.toFixed(0)} GB used` : h.gpus.error),
          stat('Host', `${h.host.cpu_percent}% CPU`, `${h.host.mem_used_gb}/${h.host.mem_total_gb} GB RAM · ${h.host.disk_free_gb} GB free · ${h.docker.available ? 'docker up' : 'docker down'}`),
        ),
        el('div', { class: 'grid cols-2', style: 'margin-top:14px' },
          card('Running now', running.length ? runsTable(running) : el('div', { class: 'empty' }, 'Nothing is running. Start a run with “New run”.'), true),
          card('Endpoints', endpointsTable(h.endpoints), true),
        ),
        el('div', { style: 'margin-top:14px' }, card('Recent runs', runsTable(runs.slice(0, 8)), true)),
      );
    };
    every(5000, () => render().catch(() => {}));
  }
  const stat = (label, value, sub) => el('div', { class: 'card stat' }, el('div', { class: 'label' }, label), el('div', { class: 'value' }, value), el('div', { class: 'sub' }, sub || ''));
  const card = (title, body, tight = false, actions = null) => el('div', { class: `card${tight ? ' tight' : ''}` },
    el('div', { class: 'card-head' }, el('h3', {}, title), actions || ''), el('div', { class: 'card-body' }, body));

  function endpointsTable(eps) {
    if (!eps.length) return el('div', { class: 'empty' }, 'The active profile defines no endpoints.');
    return el('table', { class: 'tbl' },
      el('thead', {}, el('tr', {}, el('th', {}, 'Endpoint'), el('th', {}, 'Provider'), el('th', {}, 'Base URL'), el('th', {}, 'Status'), el('th', { class: 'right' }, 'Latency'))),
      el('tbody', {}, eps.map((e) => el('tr', {}, el('td', {}, el('b', {}, e.name)), el('td', {}, e.provider), el('td', { class: 'mono' }, e.api_base),
        el('td', {}, pill(e.ok ? 'ok' : 'err', e.ok ? e.detail : 'down'), e.ok ? '' : el('div', { class: 'muted small' }, e.detail)), el('td', { class: 'right' }, e.latency_ms != null ? `${e.latency_ms} ms` : '–')))));
  }

  function runsTable(runs) {
    if (!runs.length) return el('div', { class: 'empty' }, 'No runs yet.');
    return el('table', { class: 'tbl' },
      el('thead', {}, el('tr', {}, el('th', {}, 'Run'), el('th', {}, 'Status'), el('th', {}, 'Profile'), el('th', {}, 'Task'), el('th', {}, 'Started'), el('th', { class: 'right' }, 'Elapsed'), el('th', {}, ''))),
      el('tbody', {}, runs.map((r) => el('tr', { class: 'clickable', onclick: () => (location.hash = `#/run/${r.id}`) },
        el('td', {}, el('b', {}, r.label || r.workspace_name || r.id), r.resumed ? el('span', { class: 'badge' }, 'resumed') : ''),
        el('td', {}, pill(r.status)), el('td', {}, r.profile || el('span', { class: 'muted' }, 'cli')),
        el('td', { class: 'ellipsis', title: r.task || '' }, r.task || el('span', { class: 'muted' }, '—')),
        el('td', { class: 'nowrap' }, fmtTime(r.started)), el('td', { class: 'right nowrap' }, fmtDur(r.elapsed)),
        el('td', { class: 'right' }, r.status === 'running' ? el('button', { class: 'btn sm danger', onclick: (e) => { e.stopPropagation(); stopRun(r.id); } }, 'Stop') : '')))));
  }

  async function stopRun(id) {
    if (!confirm('Stop this run? The manager and its workers will be terminated.')) return;
    try { await api(`/api/runs/${id}/stop`, { method: 'POST' }); toast('Run stopped', 'warn'); navigate(); } catch (e) { toast(e.message, 'err'); }
  }

  // ------------------------------------------------------------------ runs
  async function viewRuns(view) {
    crumbs('Runs');
    const render = async () => {
      const runs = await api('/api/runs');
      view.innerHTML = '';
      view.append(card('All runs', runsTable(runs), true, el('div', { class: 'row' }, el('span', { class: 'muted small' }, `${runs.length} workspaces under results/`))));
    };
    every(5000, () => render().catch(() => {}));
  }

  async function newRunDialog(resumeWorkspace = null) {
    const profiles = state.profiles || (await api('/api/profiles'));
    const f = {};
    const body = el('div', { class: 'stack' },
      resumeWorkspace ? el('div', { class: 'muted' }, `Resuming workspace ${resumeWorkspace}. The agents re-read its files and memory.`) : '',
      field('Research task', (f.task = el('textarea', { class: 'input', placeholder: 'Describe the research question, constraints, datasets, success criteria…' }))),
      el('div', { class: 'grid cols-2' },
        field('LLM profile', (f.profile = el('select', { class: 'input' }, profiles.profiles.map((p) => el('option', { value: p, selected: p === profiles.active ? '' : null }, p + (p === profiles.active ? ' (active)' : '')))))),
        field('Label (optional)', (f.label = el('input', { class: 'input', placeholder: 'e.g. paraphrase-hallucination-v1' }))),
      ),
      el('div', { class: 'grid cols-2' },
        field('Override every role with one model (optional)', (f.model = el('input', { class: 'input mono', placeholder: 'e.g. qwen3:14b' }))),
        el('div', { class: 'stack', style: 'justify-content:flex-end' },
          el('label', { class: 'check' }, (f.planning = el('input', { type: 'checkbox' })), 'Enable periodic planning steps'),
          el('label', { class: 'check' }, (f.debug = el('input', { type: 'checkbox' })), 'LiteLLM debug logging'),
          el('label', { class: 'check' }, (f.phoenix = el('input', { type: 'checkbox' })), 'Phoenix tracing (needs collector)'),
        ),
      ),
      el('div', { class: 'row', style: 'justify-content:flex-end' },
        el('button', { class: 'btn ghost', onclick: modal.close }, 'Cancel'),
        el('button', { class: 'btn primary', onclick: async () => {
          const task = f.task.value.trim();
          if (task.length < 5) return toast('Please describe the task', 'warn');
          try {
            const run = await api('/api/runs', { method: 'POST', body: { task, profile: f.profile.value, label: f.label.value || null, model_override: f.model.value || null, enable_planning: f.planning.checked, debug: f.debug.checked, phoenix: f.phoenix.checked, resume_workspace: resumeWorkspace } });
            modal.close(); toast('Run started', 'ok'); location.hash = `#/run/${run.id}`;
          } catch (e) { toast(e.message, 'err'); }
        } }, resumeWorkspace ? 'Resume run' : 'Start run')),
    );
    modal.open(resumeWorkspace ? 'Resume run' : 'New run', body);
    f.task.focus();
  }
  const field = (label, input) => el('div', { class: 'field' }, el('label', {}, label), input);
  $('#btn-new-run').onclick = () => newRunDialog();

  // ------------------------------------------------------------------ run detail
  async function viewRun(view, id, tab = 'console') {
    let run = await api(`/api/runs/${id}`);
    crumbs('Runs', run.label || run.workspace_name || id);
    const head = el('div', { class: 'card' });
    const tabs = el('div', { class: 'tabs' });
    const pane = el('div');
    view.append(head, tabs, pane);

    const renderHead = () => {
      head.innerHTML = '';
      head.append(el('div', { class: 'card-body' },
        el('div', { class: 'row between' },
          el('div', { class: 'row' }, el('h2', { style: 'margin:0;font-size:18px' }, run.label || run.workspace_name || id), pill(run.status), run.profile ? el('span', { class: 'badge' }, run.profile) : ''),
          el('div', { class: 'row' },
            run.status === 'running' ? el('button', { class: 'btn danger', onclick: () => stopRun(id) }, '■ Stop') : '',
            run.status !== 'running' && run.status !== 'external' ? el('button', { class: 'btn', onclick: () => newRunDialog(run.workspace_name || id) }, '↻ Resume') : '',
            run.status === 'external' ? el('button', { class: 'btn', onclick: () => newRunDialog(run.workspace_name || id) }, '↻ Resume') : '',
            run.status !== 'running' ? el('button', { class: 'btn ghost', onclick: async () => { if (!confirm('Delete this workspace and all its files? This cannot be undone.')) return; try { await api(`/api/runs/${id}`, { method: 'DELETE' }); toast('Workspace deleted', 'warn'); location.hash = '#/runs'; } catch (e) { toast(e.message, 'err'); } } }, 'Delete') : '',
          )),
        el('dl', { class: 'kvs', style: 'margin-top:12px' },
          el('dt', {}, 'Workspace'), el('dd', { class: 'mono' }, run.workspace || '–'),
          el('dt', {}, 'Started'), el('dd', {}, `${fmtTime(run.started)} · elapsed ${fmtDur(run.elapsed)}${run.pid ? ` · pid ${run.pid}` : ''}${run.exit_code != null ? ` · exit ${run.exit_code}` : ''}`),
          el('dt', {}, 'Agents'), el('dd', {}, (run.summary?.agents || []).join(', ') || '–'),
          el('dt', {}, 'Task'), el('dd', { class: 'task-text' }, run.task || '—'),
        ),
        deliverablesBox(id, run)));
    };
    renderHead();
    state.timers.push(setInterval(async () => { try { const fresh = await api(`/api/runs/${id}`); if (fresh.status !== run.status || Math.abs(fresh.elapsed - run.elapsed) > 20) { run = fresh; renderHead(); } } catch (_) { /* ignore */ } }, 5000));

    const tabDefs = [['console', 'Console'], ['steps', 'Steps'], ['llm', 'LLM calls'], ['messages', 'Messages'], ['files', 'Files'], ['control', 'Control']];
    const renderTabs = (active) => { tabs.innerHTML = ''; tabDefs.forEach(([k, label]) => tabs.append(el('button', { class: k === active ? 'active' : '', onclick: () => { location.hash = `#/run/${id}/${k}`; } }, label))); };
    renderTabs(tab);
    pane.innerHTML = '';
    await ({ console: tabConsole, steps: tabSteps, llm: tabLlm, messages: tabMessages, files: tabFiles, control: tabControl }[tab] || tabConsole)(pane, id, run);
  }

  function colorize(text) {
    return esc(text).split('\n').map((line) => {
      if (/❌|Error|Traceback|error:/i.test(line)) return `<span class="err">${line}</span>`;
      if (/⚠️|Warn/i.test(line)) return `<span class="warn">${line}</span>`;
      if (/✅|Final answer|finished/i.test(line)) return `<span class="ok">${line}</span>`;
      if (/^\[Step|^─|^━|^═|^\s*\|/.test(line)) return `<span class="dim">${line}</span>`;
      return line;
    }).join('\n');
  }

  async function tabConsole(pane, id, run) {
    let autoscroll = true;
    const box = el('div', { class: 'console' });
    const status = el('span', { class: 'muted small' }, 'loading…');
    pane.append(el('div', { class: 'toolbar' },
      el('label', { class: 'check' }, el('input', { type: 'checkbox', checked: '', onchange: (e) => { autoscroll = e.target.checked; } }), 'Auto-scroll'),
      el('button', { class: 'btn sm', onclick: () => { box.innerHTML = ''; } }, 'Clear view'),
      el('a', { class: 'btn sm', href: `/api/runs/${id}/file?path=console.log&raw=true`, target: '_blank' }, 'Open raw log ↗'),
      el('span', { class: 'grow' }), status), box);
    const first = await api(`/api/runs/${id}/console?offset=-1`);
    box.innerHTML = first.size ? colorize(first.text) : '<span class="dim">No console captured for this workspace (it was started from the CLI, not from the panel). Use the Steps, LLM calls and Files tabs instead.</span>';
    box.scrollTop = box.scrollHeight;
    status.textContent = `${fmtBytes(first.size)} · ${run.status}`;
    if (run.status === 'running') {
      const es = new EventSource(`/api/runs/${id}/console/stream?offset=${first.offset}`);
      state.es = es;
      es.onmessage = (ev) => { const d = JSON.parse(ev.data); box.insertAdjacentHTML('beforeend', colorize(d.text)); if (autoscroll) box.scrollTop = box.scrollHeight; status.textContent = `${fmtBytes(d.offset)} · live`; };
      es.addEventListener('end', (ev) => { const d = JSON.parse(ev.data); status.textContent = `ended · ${d.status}`; es.close(); });
      es.onerror = () => { status.textContent = 'stream disconnected'; };
    }
  }

  const AGENT_COLORS = { manager_agent: '#93c5fd', ideation_agent: '#c4b5fd', experimentation_agent: '#fdba74', resource_preparation_agent: '#5eead4', writeup_agent: '#86efac', reviewer_agent: '#fcd34d', proofreading_agent: '#f9a8d4', typocheck_agent: '#f9a8d4' };
  const agentColor = (a) => AGENT_COLORS[a] || '#cbd5e1';
  const agentTag = (a, extra = '') => el('span', { class: `agent-tag ${extra}`, style: `--c:${agentColor(a)}` }, (a || '?').replace(/_agent$/, ''));
  const shortTask = (t, n = 160) => (t && t.length > n ? t.slice(0, n) + '…' : t || '');
  const ago = (sec) => (sec == null ? '' : sec < 90 ? `${Math.round(sec)} s ago` : sec < 5400 ? `${Math.round(sec / 60)} min ago` : `${(sec / 3600).toFixed(1)} h ago`);

  function stepSummary(s) {
    // One line that says what the step did, so the timeline reads without opening every step.
    if (s.error) return el('span', { class: 'sum err-text' }, '✗ ' + String(s.error).split('\n')[0].slice(0, 160));
    if (s.delegations && s.delegations.length) return el('span', { class: 'sum' }, ...s.delegations.map((d) => el('span', { class: 'deleg' }, '→ ', agentTag(d.agent), el('span', { class: 'task' }, shortTask(d.task)))));
    if (s.is_final_answer) return el('span', { class: 'sum ok-text' }, '✓ final answer' + (s.thought ? ' · ' + shortTask(s.thought, 120) : ''));
    const tools = (s.tools || []).length ? el('span', { class: 'tools' }, ...s.tools.map((t) => el('code', {}, t))) : '';
    return el('span', { class: 'sum' }, tools, s.thought ? el('span', { class: 'muted' }, shortTask(s.thought, 140)) : (tools ? '' : el('span', { class: 'muted' }, 'no code')));
  }

  function stepCard(s, open, opts = {}) {
    const body = el('div', { class: 'step-body' },
      s.error ? el('div', {}, el('h4', {}, 'Error'), el('pre', { class: 'err' }, s.error)) : '',
      s.delegations && s.delegations.length ? el('div', {}, el('h4', {}, 'Delegated'), ...s.delegations.map((d) => el('div', { class: 'deleg-full' }, agentTag(d.agent), el('span', {}, d.task || '(no task text found)')))) : '',
      s.model_output ? el('div', {}, el('h4', {}, 'Model output'), el('pre', {}, s.model_output)) : '',
      s.tool_calls ? el('div', {}, el('h4', {}, 'Tool calls'), el('pre', {}, s.tool_calls)) : '',
      s.observations ? el('div', {}, el('h4', {}, 'Observations'), el('pre', {}, s.observations)) : '');
    const stepEl = el('div', { class: `step ${opts.nested ? 'nested' : ''} ${s.error ? 'has-error' : ''}`, 'data-key': s.key, 'data-open': open.has(s.key) ? '1' : '0' });
    body.classList.toggle('hidden', !open.has(s.key));
    stepEl.append(el('div', { class: 'step-head', onclick: () => { const o = stepEl.dataset.open === '1'; stepEl.dataset.open = o ? '0' : '1'; body.classList.toggle('hidden', o); } },
      agentTag(s.agent), el('span', { class: 'num' }, `#${s.step ?? '?'}`),
      stepSummary(s), el('span', { class: 'grow' }),
      el('span', { class: 'muted small nowrap' }, s.start ? fmtTime(s.start) : ''), el('span', { class: 'muted small nowrap dur' }, fmtDur(s.duration))), body);
    return stepEl;
  }

  function nowBox(act, run) {
    const box = el('div', { class: 'card now-box' });
    const c = act.current;
    const running = act.running || run.status === 'running';
    if (!running) {
      const last = act.last_call;
      box.append(el('div', { class: 'card-body row' }, pill(run.status || 'ended'), el('span', { class: 'muted' }, last ? `Last model call by ` : 'No model calls logged.'), last ? agentTag(last.agent) : '', last ? el('span', { class: 'muted' }, `${fmtTime(last.at)} (${ago(last.age)})`) : ''));
      return box;
    }
    const lines = [];
    if (c) {
      const what = c.delegations.length
        ? el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Delegated to'), ...c.delegations.map((d) => el('span', { class: 'deleg' }, agentTag(d.agent, 'big'), el('span', { class: 'task' }, shortTask(d.task, 260)))))
        : el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Running'), c.tools.length ? el('span', { class: 'tools' }, ...c.tools.map((t) => el('code', {}, t))) : el('span', { class: 'muted' }, 'a code block'), c.thought ? el('span', { class: 'muted' }, shortTask(c.thought, 200)) : '');
      lines.push(el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Manager'), el('span', {}, `step #${c.step}`, c.session > 1 ? el('span', { class: 'badge' }, `session ${c.session}`) : ''), el('span', { class: 'muted' }, `in progress since ${fmtTime(c.since)} · ${fmtDur(act.now - c.since)}`)), what);
      if (c.delegations.length) lines.push(el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Worker progress'), el('span', {}, `${c.worker_steps_done} step${c.worker_steps_done === 1 ? '' : 's'} finished in this delegation`, c.worker_errors ? el('span', { class: 'badge red' }, `${c.worker_errors} with errors`) : '')));
    } else {
      lines.push(el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Manager'), el('span', { class: 'muted' }, 'between steps (no model call since its last finished step)')));
    }
    const last = act.last_call;
    lines.push(el('div', { class: 'now-line' }, el('span', { class: 'now-k' }, 'Thinking now'), last ? agentTag(last.agent, 'big') : el('span', { class: 'muted' }, '–'), last ? el('span', { class: 'muted' }, `last model call ${ago(last.age)}${last.age > 1800 ? ' · a long gap usually means a tool is running (experiment, LaTeX, download)' : ''}`) : ''));
    box.append(el('div', { class: 'card-body' }, el('div', { class: 'row', style: 'margin-bottom:8px' }, el('span', { class: 'pill running' }, 'live'), el('b', {}, 'What is happening now')), ...lines));
    return box;
  }

  function agentsStrip(act) {
    const row = el('div', { class: 'agents-strip' });
    act.agents.forEach((a) => {
      const active = act.running && act.active_agent === a.agent;
      row.append(el('div', { class: `agent-card ${active ? 'active' : ''}`, style: `--c:${agentColor(a.agent)}` },
        el('div', { class: 'row' }, agentTag(a.agent), active ? el('span', { class: 'pill running' }, 'active') : ''),
        el('div', { class: 'muted small' }, `${a.steps} step${a.steps === 1 ? '' : 's'}${a.errors ? ` · ${a.errors} error${a.errors === 1 ? '' : 's'}` : ''} · busy ${fmtDur(a.busy_seconds)}`),
        el('div', { class: 'muted small' }, a.last_call ? `last call ${ago(act.now - a.last_call)}` : 'no model calls')));
    });
    return row;
  }

  async function tabSteps(pane, id, run) {
    const render = async () => {
      const act = await api(`/api/runs/${id}/activity`);
      const open = new Set([...pane.querySelectorAll('.step[data-open="1"]')].map((s) => s.dataset.key));
      const collapsed = new Set([...pane.querySelectorAll('.session[data-collapsed="1"]')].map((s) => s.dataset.session));
      pane.innerHTML = '';
      pane.append(nowBox(act, run));
      const steps = act.steps;
      if (!steps.length) return pane.append(el('div', { class: 'empty' }, 'No finished steps yet. A step is written when the agent finishes it, so the first one shows up after the manager\'s first delegation returns; the box above tracks what is running meanwhile.'));
      pane.append(agentsStrip(act));
      pane.append(el('div', { class: 'toolbar' }, el('span', { class: 'muted small' }, `${steps.length} finished steps · ${act.agents.length} agents · ${act.sessions.length} launcher session${act.sessions.length === 1 ? '' : 's'}`), el('span', { class: 'grow' }), el('span', { class: 'muted small' }, 'manager steps at top level, worker steps nested under the delegation that ran them · auto-refresh 10 s')));

      const bySession = new Map();
      steps.forEach((s) => { if (!bySession.has(s.session)) bySession.set(s.session, []); bySession.get(s.session).push(s); });
      const sessions = [...bySession.keys()].sort((a, b) => b - a);
      sessions.forEach((sid) => {
        const list = bySession.get(sid);
        const first = list[0], last = list[list.length - 1];
        const isLatest = sid === sessions[0];
        const sess = el('div', { class: 'session', 'data-session': String(sid), 'data-collapsed': collapsed.has(String(sid)) || (!isLatest && !collapsed.size && sessions.length > 1 && false) ? '1' : '0' });
        const body = el('div', { class: 'session-body' });
        const head = el('div', { class: 'session-head', onclick: () => { const c = sess.dataset.collapsed === '1'; sess.dataset.collapsed = c ? '0' : '1'; body.classList.toggle('hidden', !c); } },
          el('b', {}, `Launcher session ${sid}`), sid > 1 ? el('span', { class: 'badge' }, 'resumed') : '', isLatest && act.running ? el('span', { class: 'pill running' }, 'current') : '',
          el('span', { class: 'muted small' }, `${fmtTime(first.start)} → ${fmtTime(last.end || last.start)} · ${list.length} steps`), el('span', { class: 'grow' }), el('span', { class: 'muted small' }, sess.dataset.collapsed === '1' ? '▸' : '▾'));
        body.classList.toggle('hidden', sess.dataset.collapsed === '1');

        const children = new Map();
        const orphans = [];
        list.forEach((s) => { if (s.agent !== 'manager_agent') { if (s.parent) { if (!children.has(s.parent)) children.set(s.parent, []); children.get(s.parent).push(s); } else orphans.push(s); } });
        const managers = list.filter((s) => s.agent === 'manager_agent').slice().reverse();
        // Worker steps that belong to the manager step still in progress (not written yet) go first, under a placeholder.
        if (orphans.length) {
          const c = act.current;
          const ph = el('div', { class: 'step placeholder' }, el('div', { class: 'step-head' }, agentTag('manager_agent'), el('span', { class: 'num' }, c && isLatest ? `#${c.step}` : '#?'), el('span', { class: 'sum muted' }, c && isLatest && act.running ? 'in progress (written when it finishes)' : 'step not written (run ended or was interrupted before it finished)'), el('span', { class: 'grow' }), c && isLatest ? el('span', { class: 'muted small nowrap' }, fmtTime(c.since)) : ''));
          body.append(ph);
          orphans.slice().reverse().forEach((s) => body.append(stepCard(s, open, { nested: true })));
        }
        managers.forEach((m) => {
          body.append(stepCard(m, open));
          (children.get(m.key) || []).slice().reverse().forEach((s) => body.append(stepCard(s, open, { nested: true })));
        });
        sess.append(head, body);
        pane.append(sess);
      });
    };
    every(10000, () => render().catch((e) => { pane.innerHTML = ''; pane.append(el('div', { class: 'empty' }, `Could not load steps: ${e.message}`)); }));
  }

  async function tabLlm(pane, id) {
    const render = async () => {
      const d = await api(`/api/runs/${id}/llm`);
      pane.innerHTML = '';
      const t = d.total;
      pane.append(el('div', { class: 'grid cols-4' },
        stat('LLM calls', fmtNum(t.calls), `${t.errors} errors`),
        stat('Prompt tokens', fmtNum(t.prompt_tokens), 'input to the models'),
        stat('Completion tokens', fmtNum(t.completion_tokens), 'generated'),
        stat('Model time', fmtDur(t.duration_ms / 1000), t.calls ? `avg ${(t.duration_ms / t.calls / 1000).toFixed(1)} s / call` : '')));
      const per = Object.entries(d.per_agent);
      if (per.length) pane.append(el('div', { style: 'margin-top:14px' }, card('Per agent', el('table', { class: 'tbl' },
        el('thead', {}, el('tr', {}, el('th', {}, 'Agent'), el('th', { class: 'right' }, 'Calls'), el('th', { class: 'right' }, 'Prompt tok'), el('th', { class: 'right' }, 'Completion tok'), el('th', { class: 'right' }, 'Time'), el('th', { class: 'right' }, 'Errors'))),
        el('tbody', {}, per.map(([a, v]) => el('tr', {}, el('td', {}, el('b', {}, a)), el('td', { class: 'right' }, fmtNum(v.calls)), el('td', { class: 'right' }, fmtNum(v.prompt_tokens)), el('td', { class: 'right' }, fmtNum(v.completion_tokens)), el('td', { class: 'right' }, fmtDur(v.duration_ms / 1000)), el('td', { class: 'right' }, v.errors))))), true)));
      const recent = d.recent.slice().reverse();
      pane.append(el('div', { style: 'margin-top:14px' }, card(`Recent calls (${recent.length})`, recent.length ? el('div', {}, recent.map((c) => {
        const body = el('div', { class: 'step-body hidden' }, el('div', {}, el('h4', {}, 'Last input message'), el('pre', {}, c.last_input || '')), el('div', {}, el('h4', {}, 'Output'), el('pre', {}, c.output || '')));
        const s = el('div', { class: 'step' });
        s.append(el('div', { class: 'step-head', onclick: () => body.classList.toggle('hidden') }, el('span', { class: 'agent' }, c.agent), pill(c.status === 'success' ? 'finished' : 'failed', c.status), el('span', { class: 'muted small' }, c.timestamp ? new Date(c.timestamp).toLocaleTimeString() : ''), el('span', { class: 'grow' }), el('span', { class: 'muted small mono' }, `${fmtNum(c.prompt_tokens)}→${fmtNum(c.completion_tokens)} tok · ${(c.duration_ms / 1000).toFixed(1)} s`)), body);
        return s;
      })) : el('div', { class: 'empty' }, 'No LLM calls logged yet.'))));
    };
    every(10000, () => render().catch(() => {}));
  }

  async function tabMessages(pane, id) {
    const render = async () => {
      const msgs = await api(`/api/runs/${id}/messages`);
      pane.innerHTML = '';
      if (!msgs.length) return pane.append(el('div', { class: 'empty' }, 'No inter-agent messages yet. The manager writes them when it delegates to workers.'));
      msgs.slice().reverse().forEach((m) => pane.append(el('div', { class: 'step' }, el('div', { class: 'step-head' }, el('span', { class: 'agent mono' }, m.name), el('span', { class: 'grow' }), el('span', { class: 'muted small' }, fmtTime(m.mtime))), el('div', { class: 'step-body' }, el('pre', {}, m.text)))));
    };
    every(10000, () => render().catch(() => {}));
  }

  // "Where is the final report?" — the run's outputs, with direct links, on top of the run page.
  function deliverablesBox(id, run) {
    const d = run.summary?.deliverables || {};
    const fileUrl = (p) => `/api/runs/${id}/file?path=${encodeURIComponent(p)}`;
    const openInFiles = (p) => el('a', { href: `#/run/${id}/files?open=${encodeURIComponent(p)}` }, p);
    const rowFor = (label, node, hint) => el('div', { class: 'deliv-row' }, el('span', { class: 'deliv-label' }, label), el('span', { class: 'deliv-value' }, node), hint ? el('span', { class: 'muted small' }, hint) : '');
    const missing = (what) => el('span', { class: 'muted' }, run.status === 'running' ? `${what} not produced yet` : `${what} not produced`);
    const rows = [];
    rows.push(rowFor('Paper (PDF)', d.paper
      ? el('span', {}, el('a', { class: 'btn sm primary', href: fileUrl(d.paper.path) + '&raw=true', target: '_blank' }, '⬇ Download PDF'), ' ', openInFiles(d.paper.path), el('span', { class: 'muted small' }, ` · ${fmtBytes(d.paper.size)} · ${fmtTime(d.paper.mtime)}`))
      : missing('PDF'), d.paper ? '' : 'written by writeup_agent to paper_workspace/final_paper.pdf once experiments are done'));
    if (d.latex) rows.push(rowFor('LaTeX source', openInFiles(d.latex)));
    rows.push(rowFor('Research idea', d.idea ? openInFiles(d.idea) : missing('working_idea.json')));
    rows.push(rowFor('Experiment results', d.experiments?.length ? el('span', {}, d.experiments.map((p) => el('span', {}, openInFiles(p), ' '))) : missing('experiment_results.json'), d.figures ? `${d.figures} figure${d.figures === 1 ? '' : 's'}` : ''));
    rows.push(rowFor('Review reports', d.reviews?.length ? el('span', {}, d.reviews.map((p) => el('span', {}, openInFiles(p), ' '))) : missing('reviewer report')));
    return el('div', { class: 'deliverables' }, el('div', { class: 'deliv-title' }, 'Deliverables', el('span', { class: 'muted small' }, ' — everything else is under the Files tab')), ...rows);
  }

  async function tabFiles(pane, id) {
    const list = el('div', { class: 'file-list' });
    const viewer = el('div', { class: 'file-view' }, el('div', { class: 'empty' }, 'Select a file'));
    const refresh = el('button', { class: 'btn sm', onclick: () => load() }, '↻ Refresh');
    pane.append(el('div', { class: 'toolbar' }, refresh, el('span', { class: 'muted small', id: 'file-count' })), el('div', { class: 'files' }, list, viewer));
    const openFile = async (f, node) => {
      list.querySelectorAll('.f').forEach((n) => n.classList.remove('active')); node.classList.add('active');
      viewer.innerHTML = '';
      const url = `/api/runs/${id}/file?path=${encodeURIComponent(f.path)}`;
      if (f.kind === 'image') return viewer.append(el('img', { src: url + '&raw=true' }));
      if (f.kind === 'pdf') return viewer.append(el('iframe', { src: url + '&raw=true' }));
      if (f.kind === 'binary') return viewer.append(el('div', { class: 'empty' }, `Binary file (${fmtBytes(f.size)}). `, el('a', { href: url + '&raw=true', target: '_blank' }, 'Download ↗')));
      try { const d = await api(url); viewer.append(el('div', { class: 'toolbar', style: 'padding:8px 12px 0' }, el('span', { class: 'muted small mono' }, f.path), el('span', { class: 'grow' }), el('a', { class: 'small', href: url + '&raw=true', target: '_blank' }, 'raw ↗')), el('pre', {}, d.text + (d.truncated ? '\n… [truncated]' : ''))); } catch (e) { viewer.append(el('div', { class: 'empty' }, e.message)); }
    };
    const load = async () => {
      const files = await api(`/api/runs/${id}/files`);
      list.innerHTML = '';
      $('#file-count').textContent = `${files.length} files`;
      const want = new URLSearchParams((location.hash.split('?')[1] || '')).get('open');
      files.forEach((f) => { const n = el('div', { class: 'f', title: f.path }, el('span', {}, f.path), el('span', { class: 'sz' }, fmtBytes(f.size))); n.onclick = () => openFile(f, n); list.append(n); if (want && f.path === want) { openFile(f, n); n.scrollIntoView({ block: 'center' }); } });
    };
    await load();
  }

  async function tabControl(pane, id, run) {
    const instr = el('textarea', { class: 'input', placeholder: 'e.g. Drop idea 2, it duplicates Smith et al. 2024. Focus the experiments on the 5K subset only.' });
    const mode = el('select', { class: 'input' }, el('option', { value: 'm' }, 'Modify the current task (keeps context)'), el('option', { value: 'n' }, 'Give a new task'));
    const history = el('div');
    const loadHistory = async () => { const h = await api(`/api/runs/${id}/interrupts`); history.innerHTML = ''; if (!h.length) return history.append(el('div', { class: 'muted small' }, 'No instructions sent yet.')); h.slice().reverse().forEach((n) => history.append(el('div', { class: 'step' }, el('div', { class: 'step-head' }, pill('finished', n.mode === 'm' ? 'modify' : 'new task'), el('span', { class: 'muted small' }, fmtTime(n.time))), el('div', { class: 'step-body' }, el('pre', {}, n.instruction))))); };
    pane.append(el('div', { class: 'grid cols-2' },
      card('Human-in-the-loop instruction', el('div', { class: 'stack' },
        el('div', { class: 'muted small' }, 'Sends an interrupt to the running manager over its control port. The agent pauses at its next step boundary, appends your instruction to its memory and continues.'),
        field('Instruction', instr), field('How to apply', mode),
        el('div', { class: 'row' }, el('button', { class: 'btn primary', disabled: run.status === 'running' ? null : '', onclick: async () => { const t = instr.value.trim(); if (!t) return toast('Write an instruction first', 'warn'); try { const r = await api(`/api/runs/${id}/interrupt`, { method: 'POST', body: { instruction: t, mode: mode.value } }); toast(r.note, 'ok'); instr.value = ''; loadHistory(); } catch (e) { toast(e.message, 'err'); } } }, 'Send to agent'),
          run.status !== 'running' ? el('span', { class: 'muted small' }, 'Only available while the run is running.') : ''))),
      el('div', { class: 'stack' },
        card('Lifecycle', el('div', { class: 'stack' },
          el('div', { class: 'row' }, el('button', { class: 'btn danger', disabled: run.status === 'running' ? null : '', onclick: () => stopRun(id) }, '■ Stop run'), el('span', { class: 'muted small' }, 'Terminates the launcher and every child process (experiment subprocesses included). Workspace files are kept.')),
          el('div', { class: 'row' }, el('button', { class: 'btn', disabled: run.status !== 'running' ? null : '', onclick: () => newRunDialog(run.workspace_name || id) }, '↻ Resume with a new instruction'), el('span', { class: 'muted small' }, 'Starts a new launcher on this workspace; agents reload their memory files.')))),
        card('Instruction history', history))));
    loadHistory();
  }

  // ------------------------------------------------------------------ roles & models
  async function viewRoles(view, selected) {
    crumbs('Roles & Models');
    const profiles = await api('/api/profiles');
    const name = selected || profiles.active || profiles.profiles[0];
    const prof = await api(`/api/profiles/${name}`);
    const cfg = JSON.parse(JSON.stringify(prof.config));
    const modelsCache = {};
    let resolved = prof.resolved;

    const header = el('div', { class: 'card' });
    const rolesCard = el('div');
    const extraCard = el('div', { class: 'grid cols-2', style: 'margin-top:14px' });
    const yamlCard = el('div', { style: 'margin-top:14px' });
    view.append(header, el('div', { style: 'margin-top:14px' }, rolesCard), extraCard, yamlCard);

    const endpointNames = () => Object.keys(cfg.endpoints || {});
    const fetchModels = async (ep) => {
      if (modelsCache[ep]) return modelsCache[ep];
      try { modelsCache[ep] = await api(`/api/profiles/${name}/endpoints/${ep}/models`); } catch (e) { modelsCache[ep] = { models: [], error: e.message }; }
      return modelsCache[ep];
    };
    const revalidate = async () => {
      const r = await api(`/api/profiles/${name}/validate`, { method: 'POST', body: { config: cfg } });
      resolved = r.resolved; return r.problems;
    };
    const dirty = { v: false };
    const markDirty = () => { dirty.v = true; saveBtn.disabled = false; };

    const saveBtn = el('button', { class: 'btn primary', disabled: '', onclick: async () => {
      try { const r = await api(`/api/profiles/${name}`, { method: 'PUT', body: { config: cfg } }); resolved = r.resolved; dirty.v = false; saveBtn.disabled = true; toast(`Profile ${name} saved. Applies to the next run.`, 'ok'); renderAll(); refreshSidebar(); } catch (e) { toast(e.message, 'err'); }
    } }, 'Save profile');

    const renderHeader = () => {
      header.innerHTML = '';
      const sel = el('select', { class: 'input', style: 'width:220px', onchange: (e) => { location.hash = `#/roles/${e.target.value}`; } }, profiles.profiles.map((p) => el('option', { value: p, selected: p === name ? '' : null }, p + (p === profiles.active ? '  (active)' : ''))));
      header.append(el('div', { class: 'card-body row between' },
        el('div', { class: 'row' }, el('div', { class: 'field' }, el('label', {}, 'Profile'), sel),
          el('div', { class: 'field' }, el('label', {}, 'Executor for agent code'), el('select', { class: 'input', onchange: (e) => { cfg.executor = e.target.value; markDirty(); } }, ['local', 'docker'].map((v) => el('option', { value: v, selected: (cfg.executor || 'local') === v ? '' : null }, v === 'local' ? 'local process' : 'docker sandbox (workers)')))),
          el('div', { class: 'field' }, el('label', {}, 'Policy'), el('label', { class: 'check', style: 'height:36px' }, el('input', { type: 'checkbox', checked: cfg.open_only !== false ? '' : null, onchange: (e) => { cfg.open_only = e.target.checked; markDirty(); } }), 'Open-weight models only'))),
        el('div', { class: 'row' },
          name !== profiles.active ? el('button', { class: 'btn', onclick: async () => { try { await api(`/api/profiles/${name}/activate`, { method: 'POST' }); toast(`${name} is now the active profile`, 'ok'); refreshSidebar(); location.hash = `#/roles/${name}`; navigate(); } catch (e) { toast(e.message, 'err'); } } }, '★ Make active') : el('span', { class: 'pill ok' }, 'active profile'),
          el('button', { class: 'btn', onclick: async () => { const j = await api(`/api/profiles/${name}/smoke`, { method: 'POST' }); toast('Smoke test started', 'ok'); smokeDialog(j.id); } }, '⚡ Smoke test'),
          el('button', { class: 'btn', onclick: () => cloneDialog() }, '⧉ Save as…'),
          saveBtn)));
    };

    const roleRow = (r) => {
      const roleCfg = () => { cfg.roles = cfg.roles || {}; cfg.roles[r.role] = cfg.roles[r.role] || {}; return cfg.roles[r.role]; };
      const set = (k, v) => { const rc = roleCfg(); if (v === '' || v === null || (r.role !== 'default' && String(v) === String(resolved.roles.find((x) => x.role === 'default')?.[k]))) { if (r.role !== 'default') delete rc[k]; else rc[k] = v; } else rc[k] = v; if (r.role !== 'default' && Object.keys(rc).length === 0) delete cfg.roles[r.role]; markDirty(); scheduleResolve(); };
      const epSel = el('select', { class: 'input sm', onchange: (e) => set('endpoint', e.target.value) }, endpointNames().map((n) => el('option', { value: n, selected: n === r.endpoint ? '' : null }, n)));
      const listId = `models-${r.role}`;
      const modelIn = el('input', { class: 'input sm mono', list: listId, value: r.model, onchange: (e) => set('model', e.target.value.trim()), onfocus: async () => { const d = await fetchModels(epSel.value); const dl = $(`#${listId}`); dl.innerHTML = ''; (d.models || []).forEach((m) => dl.append(el('option', { value: m.name }, m.size_gb ? `${m.size_gb} GB${m.quant ? ' · ' + m.quant : ''}` : ''))); } });
      const num = (k, v, step = 1) => el('input', { class: 'input sm mono', type: 'number', step, value: v ?? '', style: 'width:96px', onchange: (e) => set(k, e.target.value === '' ? '' : Number(e.target.value)) });
      return el('tr', {},
        el('td', {}, el('b', {}, r.role), r.inherits ? el('span', { class: 'inherit' }, 'inherits default') : '', el('div', { class: 'muted small' }, r.description)),
        el('td', {}, epSel),
        el('td', { class: 'model' }, modelIn, el('datalist', { id: listId }), r.proprietary ? el('span', { class: 'badge red' }, 'proprietary') : '', el('div', { class: 'muted small mono' }, r.litellm_model_id)),
        el('td', {}, num('context_length', r.context_length, 1024)), el('td', {}, num('max_tokens', r.max_tokens, 256)), el('td', {}, num('temperature', r.temperature, 0.1)),
        el('td', {}, el('input', { class: 'input sm', value: r.family || '', style: 'width:90px', onchange: (e) => set('family', e.target.value.trim()) })),
        el('td', { class: 'right' }, r.role !== 'default' && !r.inherits ? el('button', { class: 'btn sm ghost', title: 'Remove overrides, inherit default', onclick: () => { delete cfg.roles[r.role]; markDirty(); scheduleResolve(); } }, '↺') : ''));
    };

    let resolveTimer = null;
    const scheduleResolve = () => { clearTimeout(resolveTimer); resolveTimer = setTimeout(async () => { try { const problems = await revalidate(); renderRoles(problems); renderYaml(); } catch (e) { toast(e.message, 'err'); } }, 350); };

    const renderRoles = (problems = resolved.problems || []) => {
      rolesCard.innerHTML = '';
      rolesCard.append(card('Role → model assignment', el('div', {},
        problems.length ? el('div', { class: 'card-body', style: 'color:#fca5a5' }, problems.map((p) => el('div', {}, '⚠ ' + p))) : '',
        el('table', { class: 'tbl roles-table' },
          el('thead', {}, el('tr', {}, el('th', {}, 'Role'), el('th', {}, 'Endpoint'), el('th', {}, 'Model'), el('th', {}, 'Context'), el('th', {}, 'Max tokens'), el('th', {}, 'Temp'), el('th', {}, 'Family'), el('th', {}, ''))),
          el('tbody', {}, resolved.roles.map(roleRow)))), true,
        el('span', { class: 'muted small' }, 'Edit a cell to override that role; empty or equal-to-default values fall back to “default”. Changes apply to runs started after saving.')));
    };

    const renderExtra = () => {
      extraCard.innerHTML = '';
      const vlm = cfg.vlm || (cfg.vlm = {}); const exp = cfg.run_experiment_tool || (cfg.run_experiment_tool = {});
      const epOpts = (cur) => endpointNames().map((n) => el('option', { value: n, selected: n === cur ? '' : null }, n));
      const txt = (obj, k, mono = true) => el('input', { class: `input sm${mono ? ' mono' : ''}`, value: obj[k] ?? '', onchange: (e) => { if (e.target.value === '') delete obj[k]; else obj[k] = e.target.value.trim(); markDirty(); scheduleResolve(); } });
      extraCard.append(
        card('Vision model (figure checks)', el('div', { class: 'stack' },
          field('Endpoint', el('select', { class: 'input sm', onchange: (e) => { vlm.endpoint = e.target.value; markDirty(); scheduleResolve(); } }, epOpts(vlm.endpoint))),
          field('Model', txt(vlm, 'model')), field('Max tokens', el('input', { class: 'input sm mono', type: 'number', value: vlm.max_tokens ?? '', onchange: (e) => { vlm.max_tokens = Number(e.target.value); markDirty(); } })))),
        card('Experiment subprocess (AI-Scientist tree search)', el('div', { class: 'stack' },
          field('Endpoint', el('select', { class: 'input sm', onchange: (e) => { exp.endpoint = e.target.value; markDirty(); scheduleResolve(); } }, epOpts(exp.endpoint))),
          el('div', { class: 'grid cols-2' }, field('Code model', txt(exp, 'code_model')), field('Feedback model', txt(exp, 'feedback_model')), field('Report model', txt(exp, 'report_model')), field('VLM model', txt(exp, 'vlm_model'))))),
        card('Endpoints', el('div', { class: 'stack' },
          ...Object.entries(cfg.endpoints || {}).map(([n, e]) => el('div', { class: 'row' }, el('b', { style: 'min-width:110px' }, n), el('select', { class: 'input sm', style: 'width:150px', onchange: (ev) => { e.provider = ev.target.value; markDirty(); scheduleResolve(); } }, ['ollama', 'vllm', 'openai_compatible', 'llamacpp', 'sglang'].map((p) => el('option', { value: p, selected: p === e.provider ? '' : null }, p))), el('input', { class: 'input sm mono grow', value: e.api_base || '', onchange: (ev) => { e.api_base = ev.target.value.trim(); markDirty(); scheduleResolve(); } }), el('button', { class: 'btn sm ghost', title: 'Remove endpoint', onclick: () => { delete cfg.endpoints[n]; markDirty(); renderExtra(); scheduleResolve(); } }, '✕'))),
          el('button', { class: 'btn sm', onclick: () => { const n = prompt('Endpoint name (e.g. vllm_b)'); if (!n) return; cfg.endpoints[n] = { provider: 'openai_compatible', api_base: 'http://127.0.0.1:8000/v1', api_key: 'EMPTY' }; markDirty(); renderExtra(); scheduleResolve(); } }, '＋ Add endpoint'),
          el('div', { class: 'muted small' }, '${VAR:-default} placeholders are expanded from .env at run time.'))),
        card('Exported for tools', el('pre', { class: 'mono small', style: 'margin:0;white-space:pre-wrap' }, Object.entries(resolved.exported_env || {}).map(([k, v]) => `${k}=${v}`).join('\n') || '–')));
    };

    const renderYaml = () => {
      yamlCard.innerHTML = '';
      yamlCard.append(card('Profile source (read-only preview of what will be saved)', el('pre', { class: 'mono small', style: 'margin:0;white-space:pre-wrap;max-height:320px;overflow:auto' }, toYaml(cfg)), false, el('span', { class: 'muted small' }, `configs/llm/${name}.yaml`)));
    };
    const renderAll = () => { renderHeader(); renderRoles(); renderExtra(); renderYaml(); };
    renderAll();

    function cloneDialog() {
      const inp = el('input', { class: 'input', placeholder: 'new-profile-name' });
      modal.open('Save profile as', el('div', { class: 'stack' }, field('New profile name', inp), el('div', { class: 'row', style: 'justify-content:flex-end' }, el('button', { class: 'btn ghost', onclick: modal.close }, 'Cancel'), el('button', { class: 'btn primary', onclick: async () => { const n = inp.value.trim(); if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(n)) return toast('Use letters, digits, . _ -', 'warn'); try { await api(`/api/profiles/${n}`, { method: 'PUT', body: { config: cfg } }); modal.close(); toast(`Saved as ${n}`, 'ok'); location.hash = `#/roles/${n}`; } catch (e) { toast(e.message, 'err'); } } }, 'Save'))));
    }
  }

  function toYaml(obj, indent = 0) {
    const pad = '  '.repeat(indent);
    if (obj === null || obj === undefined) return 'null';
    if (Array.isArray(obj)) return obj.map((v) => `${pad}- ${typeof v === 'object' ? toYaml(v, indent + 1).trimStart() : yamlScalar(v)}`).join('\n');
    if (typeof obj === 'object') return Object.entries(obj).map(([k, v]) => (v && typeof v === 'object' && Object.keys(v).length ? `${pad}${k}:\n${toYaml(v, indent + 1)}` : `${pad}${k}: ${v && typeof v === 'object' ? '{}' : yamlScalar(v)}`)).join('\n');
    return yamlScalar(obj);
  }
  const yamlScalar = (v) => (typeof v === 'string' && /[:#{}\[\],&*!|>'"%@`]|^\s|\s$|^$/.test(v) && !/^\$\{/.test(v) ? JSON.stringify(v) : String(v));

  async function smokeDialog(jobId) {
    const box = el('div', { class: 'console', style: 'height:50vh' });
    const status = el('span', { class: 'pill running' }, 'running');
    modal.open('Smoke test', el('div', { class: 'stack' }, el('div', { class: 'row' }, status, el('span', { class: 'muted small' }, 'Sends one short prompt to every distinct model of the profile, then the experiment endpoint and the vision model.')), box));
    let offset = 0;
    const timer = setInterval(async () => {
      try {
        const d = await api(`/api/jobs/${jobId}/console?offset=${offset}`);
        if (d.text) { offset = d.offset; box.insertAdjacentHTML('beforeend', colorize(d.text)); box.scrollTop = box.scrollHeight; }
        const jobs = await api('/api/jobs?kind=smoke'); const j = jobs.find((x) => x.id === jobId);
        if (j && j.status !== 'running') { status.className = `pill ${j.status}`; status.textContent = j.status; clearInterval(timer); }
        if ($('#modal').classList.contains('hidden')) clearInterval(timer);
      } catch (_) { clearInterval(timer); }
    }, 1000);
  }

  // ------------------------------------------------------------------ system
  async function viewSystem(view) {
    crumbs('System');
    const render = async () => {
      const h = await api('/api/health');
      view.innerHTML = '';
      const gpuRows = (h.gpus.gpus || []).map((g) => { const pct = g.memory_total_mb ? (g.memory_used_mb / g.memory_total_mb) * 100 : 0; return el('tr', {}, el('td', {}, el('b', {}, `GPU ${g.index}`), el('div', { class: 'muted small' }, g.name)), el('td', {}, el('div', { class: `bar${pct > 85 ? ' hot' : ''}`, style: 'width:180px' }, el('i', { style: `width:${pct.toFixed(0)}%` })), el('div', { class: 'small muted' }, `${((g.memory_used_mb || 0) / 1024).toFixed(1)} / ${((g.memory_total_mb || 0) / 1024).toFixed(0)} GB`)), el('td', { class: 'right' }, g.utilization != null ? `${g.utilization}%` : '–'), el('td', { class: 'right' }, g.temperature != null ? `${g.temperature} °C` : '–'), el('td', { class: 'right' }, g.power_w != null ? `${g.power_w.toFixed(0)} W` : '–')); });
      view.append(
        el('div', { class: 'grid cols-4' },
          stat('Host', h.host.hostname, h.host.python_warning ? `⚠ ${h.host.python_warning}` : `${h.host.platform} · Python ${h.host.python}`),
          stat('CPU', `${h.host.cpu_percent}%`, `${h.host.cpu_count} logical cores`),
          stat('Memory', `${h.host.mem_used_gb} GB`, `of ${h.host.mem_total_gb} GB`),
          stat('Disk (results)', `${h.host.disk_free_gb} GB free`, `of ${h.host.disk_total_gb} GB`)),
        el('div', { class: 'grid cols-2', style: 'margin-top:14px' },
          card('GPUs', h.gpus.available ? el('table', { class: 'tbl' }, el('thead', {}, el('tr', {}, el('th', {}, 'Device'), el('th', {}, 'Memory'), el('th', { class: 'right' }, 'Util'), el('th', { class: 'right' }, 'Temp'), el('th', { class: 'right' }, 'Power'))), el('tbody', {}, gpuRows)) : el('div', { class: 'empty' }, `No GPU telemetry: ${h.gpus.error}. On the V100 server this table shows all eight cards.`), true),
          el('div', { class: 'stack' },
            card('Services', el('table', { class: 'tbl' }, el('tbody', {},
              el('tr', {}, el('td', {}, 'Docker engine'), el('td', {}, pill(h.docker.available ? 'ok' : 'warn', h.docker.available ? 'up' : 'down')), el('td', { class: 'muted small' }, h.docker.detail)),
              el('tr', {}, el('td', {}, 'LaTeX (pdflatex)'), el('td', {}, pill(h.latex ? 'ok' : 'warn', h.latex ? 'found' : 'missing')), el('td', { class: 'muted small' }, h.latex ? 'write-up agent can compile PDFs' : 'install TeX Live or set PDFLATEX_BIN')),
              el('tr', {}, el('td', {}, 'Repository'), el('td', {}, pill('ok', 'ok')), el('td', { class: 'muted small mono' }, h.root)))), true),
            card('Endpoints of the active profile', endpointsTable(h.endpoints), true))),
        el('div', { style: 'margin-top:14px' }, card('Background jobs', jobsTable(await api('/api/jobs')), true)));
    };
    every(5000, () => render().catch(() => {}));
  }
  function jobsTable(jobs) {
    if (!jobs.length) return el('div', { class: 'empty' }, 'No jobs yet.');
    return el('table', { class: 'tbl' }, el('thead', {}, el('tr', {}, el('th', {}, 'Job'), el('th', {}, 'Kind'), el('th', {}, 'Status'), el('th', {}, 'Profile'), el('th', {}, 'Started'), el('th', { class: 'right' }, 'Elapsed'), el('th', {}, ''))),
      el('tbody', {}, jobs.slice(0, 30).map((j) => el('tr', {}, el('td', { class: 'mono small' }, j.id), el('td', {}, pill(j.kind === 'smoke' ? 'smoke' : 'external', j.kind)), el('td', {}, pill(j.status)), el('td', {}, j.profile || '–'), el('td', { class: 'nowrap' }, fmtTime(j.started)), el('td', { class: 'right' }, fmtDur(j.elapsed)),
        el('td', { class: 'right' }, j.kind === 'run' ? el('a', { href: `#/run/${j.id}` }, 'open') : j.kind === 'smoke' ? el('button', { class: 'btn sm ghost', onclick: () => smokeDialog(j.id) }, 'log') : '')))));
  }

  // ------------------------------------------------------------------ boot
  refreshSidebar();
  setInterval(refreshSidebar, 15000);
  navigate();
})();
