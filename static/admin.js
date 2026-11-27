(function () {
  "use strict";
  const API = (document.querySelector('meta[name="askudit-api"]')?.content || "").replace(/\/$/, "");
  const $ = (s) => document.querySelector(s);
  const esc = window.AskMD.escape;
  const KEY = "askudit.admin.token";
  const token = () => { try { return sessionStorage.getItem(KEY); } catch (_) { return null; } };
  const fmt = (ts) => new Date(ts * 1000).toLocaleString();

  async function api(path) {
    const r = await fetch(API + path, { headers: { Authorization: "Bearer " + token() } });
    if (r.status === 401 || r.status === 503) { const b = await r.json().catch(() => ({})); throw Object.assign(new Error(b.detail || "Unauthorized"), { auth: true }); }
    if (!r.ok) throw new Error("Request failed: " + r.status);
    return r.json();
  }

  function showLogin(msg) {
    $("#app").hidden = true; $("#login").hidden = false; $("#login-err").textContent = msg || "";
    $("#token").focus();
  }

  $("#login-form").addEventListener("submit", (e) => {
    e.preventDefault();
    try { sessionStorage.setItem(KEY, $("#token").value.trim()); } catch (_) { /* ignore */ }
    load();
  });
  $("#logout").addEventListener("click", () => { try { sessionStorage.removeItem(KEY); } catch (_) { /* ignore */ } showLogin(); });
  $("#refresh").addEventListener("click", load);

  function bars(container, entries) {
    const max = Math.max(1, ...entries.map((e) => e[1]));
    container.innerHTML = entries.length ? entries.map(([k, v]) =>
      `<div class="bar-row"><span class="q" title="${esc(k)}">${esc(k)}</span><div class="trace-track"><div class="bar" style="width:${(v / max) * 100}%"></div></div><span>${v}</span></div>`).join("")
      : '<p style="color:var(--muted)">No data yet.</p>';
  }

  function waterfall(trace) {
    if (!trace || !trace.length) return "";
    const max = Math.max(...trace.map((t) => t.ms), 1);
    return '<div class="trace">' + trace.map((t) =>
      `<div class="trace-row"><span>${esc(t.node)}</span><div class="trace-track"><div class="trace-bar" style="width:${Math.max(2, (t.ms / max) * 100)}%"></div></div><span class="trace-ms">${t.ms.toFixed(1)} ms</span></div>`).join("") + "</div>";
  }

  function renderThread(conv) {
    $("#thread").innerHTML = conv.messages.map((m) => {
      const tags = m.role === "user" ? `visitor · intent ${esc(m.intent || "-")} · guard ${esc(m.guard || "ok")}`
        : `agent · ${esc(m.mode || "")} · ${m.latency_ms ? m.latency_ms.toFixed(0) + " ms" : ""}${m.sources && m.sources.length ? " · " + m.sources.map((s) => esc(s.id)).join(", ") : ""}`;
      const body = m.role === "user" ? `<div style="white-space:pre-wrap">${esc(m.content)}</div>` : `<div class="content" style="box-shadow:none">${window.AskMD.render(m.content)}</div>`;
      return `<div class="turn ${m.role}"><div class="tags">${tags}</div>${body}${m.role === "assistant" ? waterfall(m.trace) : ""}</div>`;
    }).join("");
  }

  async function load() {
    if (!token()) return showLogin();
    try {
      const [stats, leads, convs] = await Promise.all([api("/admin/api/stats"), api("/admin/api/leads"), api("/admin/api/conversations")]);
      $("#login").hidden = true; $("#app").hidden = false;
      $("#subtitle").textContent = `mode: ${stats.mode} · model: ${stats.mode === "llm" ? stats.model : "offline composer"} · prompt: ${stats.prompt_version}`;
      const cards = [["Conversations", stats.conversations], ["Messages", stats.messages], ["Leads", stats.leads],
        ["Avg latency", stats.avg_latency_ms + " ms"], ["Mode", stats.mode === "llm" ? "Claude" : "Offline"]];
      $("#cards").innerHTML = cards.map(([k, v]) => `<div class="card"><div class="k">${k}</div><div class="v">${esc(String(v))}</div></div>`).join("");
      bars($("#top-questions"), stats.top_questions.map((q) => [q.question, q.count]));
      bars($("#intents"), [...Object.entries(stats.intents).map(([k, v]) => ["intent: " + k, v]),
        ...Object.entries(stats.guard_verdicts).map(([k, v]) => ["guard: " + k, v])]);
      $("#leads tbody").innerHTML = leads.leads.length ? leads.leads.map((l) =>
        `<tr><td>${fmt(l.created_at)}</td><td>${esc(l.name)}</td><td>${esc(l.email)}</td><td>${esc(l.company || "")}</td><td>${esc(l.role || "")}</td><td>${esc(l.message || "")}</td><td>${esc(l.source || "")}</td></tr>`).join("")
        : '<tr><td colspan="7" style="color:var(--muted)">No leads yet.</td></tr>';
      const list = $("#conv-list");
      list.innerHTML = "";
      convs.conversations.forEach((c, i) => {
        const first = c.messages.find((m) => m.role === "user");
        const b = document.createElement("button");
        b.className = "conv-item";
        b.innerHTML = `<div>${esc((first ? first.content : "(empty)").slice(0, 70))}</div><div class="when">${fmt(c.last_at)} · ${c.turns} turns · ${esc(c.channel || "")}</div>`;
        b.addEventListener("click", () => { list.querySelectorAll(".conv-item").forEach((x) => x.removeAttribute("aria-current")); b.setAttribute("aria-current", "true"); renderThread(c); });
        list.appendChild(b);
        if (i === 0) { b.setAttribute("aria-current", "true"); renderThread(c); }
      });
      if (!convs.conversations.length) list.innerHTML = '<p style="color:var(--muted)">No conversations yet.</p>';
    } catch (err) {
      if (err.auth) { try { sessionStorage.removeItem(KEY); } catch (_) { /* ignore */ } showLogin(err.message); }
      else alert(err.message);
    }
  }
  load();
})();
