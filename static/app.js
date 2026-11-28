/* Ask Udit chat UI: SSE streaming over fetch, safe markdown, sources, tool activity, trace waterfall, inline lead form. */
(function () {
  "use strict";
  const API = (document.querySelector('meta[name="askudit-api"]')?.content || window.ASKUDIT_API || "").replace(/\/$/, "");
  const $ = (sel) => document.querySelector(sel);
  const messagesEl = $("#messages");
  const input = $("#composer-input");
  const form = $("#composer");
  const sendBtn = $("#send");
  const chipsEl = $("#chips");
  const jdToggle = $("#jd-toggle");
  const SUGGESTIONS = [
    "What has Udit built with LangGraph?",
    "Is he a fit for this job? (paste JD)",
    "Tell me about his RAG experience",
    "How can I contact him?",
  ];
  const TOOL_LABELS = {
    analyze_job_fit: "Checking job fit…", search_knowledge: "Searching the knowledge base…", get_project: "Looking up the project…",
    capture_lead: "Passing your details to Udit…", suggest_call: "Finding a time with Udit…", get_contact_links: "Fetching contact links…",
  };
  let config = { booking_url: null };
  let busy = false;

  function storage(kind) { try { return window[kind]; } catch (_) { return null; } }
  function sessionId() {
    const s = storage("sessionStorage");
    let id = s && s.getItem("askudit.session");
    if (!id) {
      id = (crypto.randomUUID ? crypto.randomUUID() : String(Date.now()) + Math.random().toString(16).slice(2)).replace(/[^A-Za-z0-9_-]/g, "");
      s && s.setItem("askudit.session", id);
    }
    return id;
  }

  // ---------- theme ----------
  const themeKey = "askudit.theme";
  const saved = storage("localStorage")?.getItem(themeKey);
  if (saved) document.documentElement.dataset.theme = saved;
  $("#theme-toggle").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem(themeKey, next); } catch (_) { /* private mode */ }
  });

  // ---------- rendering ----------
  function el(tag, cls, html) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html != null) n.innerHTML = html;
    return n;
  }
  function scrollDown() { messagesEl.scrollTop = messagesEl.scrollHeight; }

  function addUser(text) {
    const m = el("div", "msg user");
    const b = el("div", "bubble" + (text.length > 400 ? " jd" : ""));
    b.textContent = text.length > 400 ? "Job description (" + text.length.toLocaleString() + " chars)\n\n" + text : text;
    m.appendChild(b);
    messagesEl.appendChild(m);
    scrollDown();
  }

  function addAgent() {
    const m = el("div", "msg agent");
    m.appendChild(el("div", "avatar", "AI"));
    const bubble = el("div", "bubble");
    const content = el("div", "content cursor");
    const activity = el("div", "activity", '<span class="spinner"></span><span class="activity-text">Thinking…</span>');
    bubble.append(content, activity);
    m.appendChild(bubble);
    messagesEl.appendChild(m);
    scrollDown();
    let raw = "";
    return {
      bubble, content,
      append(t) { raw += t; content.innerHTML = AskMD.render(raw); scrollDown(); },
      replace(t) { raw = t; content.innerHTML = AskMD.render(raw); },
      get text() { return raw; },
      activity(label) { activity.classList.remove("idle"); activity.querySelector(".activity-text").textContent = label; },
      idle() { activity.classList.add("idle"); content.classList.remove("cursor"); },
    };
  }

  function renderMeta(view, done) {
    const row = el("div", "meta-row");
    if (done.sources && done.sources.length) {
      row.appendChild(el("span", "source-label", "Sources"));
      done.sources.slice(0, 5).forEach((s) => {
        const label = s.label || s.title.split("›").pop().trim();
        const pill = el(s.url ? "a" : "span", "source-pill");
        pill.textContent = label;
        pill.title = s.id;
        if (s.url) { pill.href = s.url; pill.target = "_blank"; pill.rel = "noopener"; }
        row.appendChild(pill);
      });
    }
    const actions = el("div", "actions");
    const copy = el("button", "mini-btn", "Copy");
    copy.type = "button";
    copy.addEventListener("click", async () => {
      try { await navigator.clipboard.writeText(view.text); copy.textContent = "Copied"; } catch (_) { copy.textContent = "Copy failed"; }
      setTimeout(() => (copy.textContent = "Copy"), 1500);
    });
    actions.appendChild(copy);
    if (done.trace && done.trace.length) {
      const total = done.trace.reduce((a, t) => a + t.ms, 0);
      const btn = el("button", "mini-btn");
      btn.type = "button";
      btn.textContent = Math.round(done.latency_ms || total) + " ms · " + done.trace.length + " steps";
      btn.setAttribute("aria-expanded", "false");
      const trace = el("div", "trace");
      trace.hidden = true;
      const max = Math.max(...done.trace.map((t) => t.ms), 1);
      done.trace.forEach((t) => {
        const r = el("div", "trace-row");
        const name = t.node + (t.tools && t.tools.length ? " (" + t.tools.join(", ") + ")" : "");
        r.innerHTML = '<span></span><div class="trace-track"><div class="trace-bar"></div></div><span class="trace-ms"></span>';
        r.children[0].textContent = name.length > 16 ? t.node : name;
        r.children[0].title = name;
        r.querySelector(".trace-bar").style.width = Math.max(2, (t.ms / max) * 100) + "%";
        r.children[2].textContent = t.ms.toFixed(1) + " ms";
        trace.appendChild(r);
      });
      const info = el("div", "trace-row");
      info.innerHTML = "<span>mode</span><span></span><span></span>";
      info.children[1].textContent = done.mode + " · intent " + done.intent + " · guard " + done.guard;
      trace.appendChild(info);
      btn.addEventListener("click", () => {
        trace.hidden = !trace.hidden;
        btn.setAttribute("aria-expanded", String(!trace.hidden));
        if (!trace.hidden) trace.scrollIntoView({ block: "nearest" });
      });
      actions.appendChild(btn);
      view.bubble.appendChild(row);
      row.appendChild(actions);
      view.bubble.appendChild(trace);
    } else {
      row.appendChild(actions);
      view.bubble.appendChild(row);
    }
  }

  function renderLeadForm(view) {
    if (view.bubble.querySelector(".lead-card")) return;
    const node = $("#lead-template").content.firstElementChild.cloneNode(true);
    const booking = node.querySelector(".booking");
    if (config.booking_url) { booking.href = config.booking_url; booking.hidden = false; }
    node.addEventListener("submit", async (e) => {
      e.preventDefault();
      const status = node.querySelector(".lead-status");
      const data = Object.fromEntries(new FormData(node).entries());
      if (!data.name.trim() || !/^\S+@\S+\.\S+$/.test(data.email.trim())) {
        status.className = "lead-status err"; status.textContent = "Please add your name and a valid email.";
        return;
      }
      const payload = { name: data.name.trim(), email: data.email.trim(), company: data.company || null, role: data.role || null, budget: data.budget || null,
        message: data.message || null, website: data.website || null, session_id: sessionId(),
        source: document.body.dataset.channel === "widget" ? "widget" : "form" };
      node.querySelector("button").disabled = true;
      try {
        const res = await fetch(API + "/api/leads", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || "Could not send");
        status.className = "lead-status ok"; status.textContent = body.message || "Sent! Udit will get back to you.";
        node.querySelectorAll("input,textarea,button").forEach((x) => (x.disabled = true));
      } catch (err) {
        status.className = "lead-status err"; status.textContent = String(err.message || err);
        node.querySelector("button").disabled = false;
      }
    });
    view.bubble.appendChild(node);
    messagesEl.scrollTop = Math.max(0, view.bubble.parentElement.offsetTop - messagesEl.offsetTop - 8);
  }

  // ---------- SSE over fetch ----------
  async function streamChat(message, view, onStart) {
    const res = await fetch(API + "/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ message, session_id: sessionId(), channel: document.body.dataset.channel || "web" }),
    });
    if (!res.ok || !res.body) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail && typeof body.detail === "string" ? body.detail : "The agent is unavailable right now (" + res.status + ").");
    }
    if (onStart) onStart();
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "", done = null;
    for (;;) {
      const { value, done: eof } = await reader.read();
      if (eof) break;
      buf += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const dataLine = block.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
        if (!dataLine) continue;
        let ev;
        try { ev = JSON.parse(dataLine); } catch (_) { continue; }
        done = handleEvent(ev, view) || done;
      }
    }
    return done;
  }

  function handleEvent(ev, view) {
    switch (ev.type) {
      case "token": view.append(ev.text); break;
      case "replace": view.replace(ev.text); break;
      case "node":
        if (ev.status === "start" && ev.label && !["respond", "input_guard"].includes(ev.node)) view.activity(ev.label);
        break;
      case "tool":
        if (ev.status === "start" || ev.status === "planned") view.activity(ev.label || TOOL_LABELS[ev.name] || "Working…");
        break;
      case "notice": view.activity(ev.text); break;
      case "error": view.replace(ev.message || "Sorry, something went wrong."); break;
      case "done": return ev;
      default: break;
    }
    return null;
  }

  async function send(text) {
    text = text.trim();
    if (!text || busy) return;
    busy = true;
    sendBtn.disabled = true;
    chipsEl.hidden = true;
    addUser(text);
    input.value = "";
    autosize();
    setJdMode(false);
    const view = addAgent();
    // Render's free tier sleeps when idle: tell the visitor why the first answer is slow
    const waking = setTimeout(() => view.activity("Waking up the server (free hosting, up to a minute)…"), 5000);
    try {
      const done = await streamChat(text, view, () => clearTimeout(waking));
      view.idle();
      if (done) {
        if (!view.text && done.answer) view.replace(done.answer);
        renderMeta(view, done);
        if (done.needs_handoff) renderLeadForm(view);
      }
    } catch (err) {
      view.replace(/fetch|network/i.test(String(err.message || err)) ? "I couldn't reach the server. Please try again in a moment." : String(err.message || err));
      view.idle();
    } finally {
      clearTimeout(waking);
      busy = false;
      sendBtn.disabled = false;
      input.focus();
    }
  }

  // ---------- composer ----------
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, form.classList.contains("jd") ? 320 : 200) + "px";
  }
  function setJdMode(on) {
    form.classList.toggle("jd", on);
    jdToggle.setAttribute("aria-pressed", String(on));
    input.placeholder = on ? "Paste the full job description here, then press Send for a scored fit analysis…"
      : "Ask about Udit's experience, projects or fit for your role…";
    $("#composer-hint").textContent = on ? "JD mode · Ctrl/Cmd+Enter to send" : "Enter to send · Shift+Enter for a new line";
    autosize();
  }
  jdToggle.addEventListener("click", () => { setJdMode(!form.classList.contains("jd")); input.focus(); });
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", (e) => {
    const jd = form.classList.contains("jd");
    if (e.key === "Enter" && ((!jd && !e.shiftKey) || (jd && (e.metaKey || e.ctrlKey)))) {
      e.preventDefault();
      send(input.value);
    }
  });
  form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });

  function renderChips(list) {
    chipsEl.innerHTML = "";
    list.forEach((s) => {
      const b = el("button", "chip");
      b.type = "button";
      b.setAttribute("role", "listitem");
      b.textContent = s;
      b.addEventListener("click", () => {
        if (/paste JD/i.test(s)) { setJdMode(true); input.focus(); return; }
        send(s);
      });
      chipsEl.appendChild(b);
    });
  }

  function welcome() {
    messagesEl.innerHTML = "";
    chipsEl.hidden = false;
    const v = addAgent();
    v.replace("Hi, I'm **Udit's AI agent**. I can tell you about his work as a Generative AI Engineer: the LangGraph agents, RAG pipelines and voice AI he has shipped, how he fits a role you're hiring for, or how to reach him.\n\nWhat would you like to know?");
    v.idle();
  }

  $("#new-chat").addEventListener("click", () => {
    try { sessionStorage.removeItem("askudit.session"); } catch (_) { /* ignore */ }
    welcome();
    input.focus();
  });

  async function boot() {
    renderChips(SUGGESTIONS);
    welcome();
    try {
      const [cfg, sug] = await Promise.all([
        fetch(API + "/api/config").then((r) => r.json()),
        fetch(API + "/api/suggestions").then((r) => r.json()),
      ]);
      config = cfg;
      if (sug.suggestions) renderChips(sug.suggestions);
      const pill = $("#mode-pill");
      const names = { groq: "Groq-powered", anthropic: "Claude-powered" };
      if (pill) pill.textContent = cfg.mode === "llm" ? (names[cfg.provider] || "AI-powered") : "offline mode · retrieval-grounded";
      if (cfg.github_url) { const gh = $("#link-github"); gh.href = cfg.github_url; gh.hidden = false; }
      if (cfg.linkedin_url) $("#link-linkedin").href = cfg.linkedin_url;
    } catch (_) {
      const pill = $("#mode-pill");
      if (pill) pill.textContent = "backend unreachable";
    }
    const q = new URLSearchParams(location.search).get("q");
    if (q) send(q);
  }
  boot();
})();
