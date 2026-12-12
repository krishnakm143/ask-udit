/*! Ask Udit embeddable widget. Usage:
 *   <script src="https://YOUR-API/widget.js" data-api="https://YOUR-API" defer></script>
 * Optional: data-accent="#0e7a6a" data-position="right|left" data-open="true" data-greeting="..."
 * Renders a floating launcher + chat panel inside a Shadow DOM so host-page CSS can't leak in (or out). */
(function () {
  "use strict";
  if (window.__askUditWidget) return;
  window.__askUditWidget = true;
  const script = document.currentScript || document.querySelector('script[src*="widget.js"]');
  const ds = (script && script.dataset) || {};
  const API = (ds.api || (script ? new URL(script.src, location.href).origin : "")).replace(/\/$/, "");
  const ACCENT = /^#[0-9a-f]{3,8}$/i.test(ds.accent || "") ? ds.accent : "#0e7a6a";
  const LEFT = ds.position === "left";
  const GREETING = ds.greeting || "Hi, I'm **Udit's AI agent**. Ask me about his LangGraph agents, RAG systems, or how he fits your role.";
  const CHIPS = ["What has Udit built with LangGraph?", "Tell me about his RAG experience", "How can I contact him?"];

  // ---- minimal safe markdown (escape first) ----
  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;"); }
  function inline(t) {
    t = t.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    t = t.replace(/\[([^\]\n]{1,200})\]\((https?:\/\/[^\s)"']+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    t = t.replace(/(^|[\s(])(https?:\/\/[^\s<)"']+[^\s<).,;:!?"'])/g, '$1<a href="$2" target="_blank" rel="noopener noreferrer">$2</a>');
    t = t.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    return t;
  }
  function md(src) {
    let html = "", list = false, para = [];
    const flushP = () => { if (para.length) { html += "<p>" + inline(para.join(" ")) + "</p>"; para = []; } };
    const flushL = () => { if (list) { html += "</ul>"; list = false; } };
    esc(src || "").split("\n").forEach((line) => {
      const m = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
      if (m) { flushP(); if (!list) { html += "<ul>"; list = true; } html += "<li>" + inline(m[1]) + "</li>"; }
      else if (!line.trim()) { flushP(); flushL(); }
      else { flushL(); para.push(line.trim()); }
    });
    flushP(); flushL();
    return html;
  }

  const css = `
  :host { all: initial; }
  * { box-sizing: border-box; }
  .wrap { --accent: ${ACCENT}; --bg: #fffdf9; --ink: #16181d; --muted: #5d6370; --line: #e3dfd4; --soft: #f0ede5;
    font: 14px/1.55 ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; color: var(--ink);
    position: fixed; ${LEFT ? "left" : "right"}: 20px; bottom: 20px; z-index: 2147483000; }
  @media (prefers-color-scheme: dark) { .wrap { --bg: #161a1d; --ink: #e8ebee; --muted: #98a1ab; --line: #272d32; --soft: #1c2125; } }
  .launcher { all: unset; cursor: pointer; display: flex; align-items: center; gap: 10px; background: var(--ink); color: var(--bg);
    padding: 12px 18px 12px 12px; border-radius: 999px; box-shadow: 0 10px 30px rgba(0,0,0,.25); font-weight: 600; }
  .launcher:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
  .launcher .mark { width: 32px; height: 32px; border-radius: 50%; background: var(--accent); color: #fff; display: grid; place-items: center;
    font: 700 12px/1 Georgia, serif; }
  .panel { position: absolute; ${LEFT ? "left" : "right"}: 0; bottom: 68px; width: min(400px, calc(100vw - 32px)); height: min(620px, calc(100dvh - 110px));
    background: var(--bg); border: 1px solid var(--line); border-radius: 18px; box-shadow: 0 20px 60px rgba(0,0,0,.25);
    display: flex; flex-direction: column; overflow: hidden; }
  .panel[hidden] { display: none; }
  header { display: flex; align-items: center; gap: 10px; padding: 14px 16px; border-bottom: 1px solid var(--line); }
  header .mark { width: 34px; height: 34px; border-radius: 10px; background: var(--ink); color: var(--bg); display: grid; place-items: center; font: 600 14px Georgia, serif; }
  header .t { flex: 1; } header strong { display: block; font-size: 14px; } header small { color: var(--muted); font-size: 12px; }
  .badge { font-size: 10.5px; font-weight: 700; color: var(--accent); border: 1px solid var(--accent); padding: 1px 6px; border-radius: 999px; margin-left: 6px; }
  .x { all: unset; cursor: pointer; padding: 6px 8px; border-radius: 8px; color: var(--muted); font-size: 18px; line-height: 1; }
  .x:hover, .x:focus-visible { background: var(--soft); color: var(--ink); }
  .log { flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 12px; }
  .m { max-width: 92%; } .m.u { align-self: flex-end; background: var(--ink); color: var(--bg); padding: 8px 12px; border-radius: 14px 14px 4px 14px; white-space: pre-wrap; }
  .m.a .c { background: var(--soft); padding: 10px 12px; border-radius: 4px 14px 14px 14px; }
  .m.a p { margin: 0 0 8px; } .m.a p:last-child, .m.a ul:last-child { margin-bottom: 0; } .m.a ul { margin: 4px 0 8px; padding-left: 18px; }
  .m.a a { color: var(--accent); word-break: break-word; } .m.a code { font: 12px ui-monospace, monospace; }
  .act { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .act:empty { display: none; }
  .dots { display: inline-flex; gap: 4px; padding: 3px 0; } .dots i { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); opacity: .4; }
  @media (prefers-reduced-motion: no-preference) { .dots i { animation: b 1.2s infinite ease-in-out; } .dots i:nth-child(2) { animation-delay: .15s; } .dots i:nth-child(3) { animation-delay: .3s; }
    @keyframes b { 40% { transform: translateY(-3px); opacity: .9; } } }
  .m.a .c.err { border: 1px solid #b4532a; background: transparent; }
  .retry { all: unset; cursor: pointer; display: inline-block; margin-top: 6px; font-size: 12px; font-weight: 600; color: var(--accent); }
  .retry:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 4px; }
  .fu { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
  .tag { font-size: 10.5px; color: #b4532a; border: 1px solid currentColor; border-radius: 6px; padding: 0 5px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }
  .src { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
  .src span { font-size: 11px; border: 1px solid var(--line); border-radius: 999px; padding: 1px 8px; color: var(--muted); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; padding: 0 14px 10px; }
  .chips[hidden] { display: none; }
  .chip { all: unset; cursor: pointer; border: 1px solid var(--line); border-radius: 999px; padding: 6px 10px; font-size: 12.5px; }
  .chip:hover, .chip:focus-visible { border-color: var(--accent); }
  form.in { display: flex; gap: 8px; padding: 10px; border-top: 1px solid var(--line); }
  textarea { flex: 1; resize: none; border: 1px solid var(--line); border-radius: 12px; padding: 9px 11px; font: inherit; color: var(--ink); background: var(--bg); max-height: 120px; }
  textarea:focus { outline: none; border-color: var(--accent); }
  button.send { all: unset; cursor: pointer; background: var(--accent); color: #fff; border-radius: 12px; padding: 0 14px; font-weight: 600; }
  button.send:disabled { opacity: .5; cursor: default; }
  .lead { display: grid; gap: 6px; margin-top: 8px; padding: 10px; border: 1px solid var(--accent); border-radius: 12px; }
  .lead input, .lead textarea { border: 1px solid var(--line); border-radius: 8px; padding: 7px 9px; font: inherit; background: var(--bg); color: var(--ink); }
  .lead [aria-invalid="true"] { border-color: #b4532a; } .lead .hp { position: absolute; left: -9999px; }
  .foot { text-align: center; font-size: 10.5px; color: var(--muted); padding: 0 0 8px; }
  @media (prefers-reduced-motion: no-preference) { .panel { animation: pop .18s ease-out; } @keyframes pop { from { opacity: 0; transform: translateY(8px); } } }
  @media (max-width: 480px) {
    .wrap { ${LEFT ? "left" : "right"}: 12px; bottom: 12px; }
    .panel { position: fixed; inset: 0; width: 100vw; height: 100dvh; border-radius: 0; border: 0; }
    textarea, .lead input, .lead textarea { font-size: 16px; }
    form.in { padding-bottom: max(10px, env(safe-area-inset-bottom)); }
  }
  `;

  const host = document.createElement("div");
  host.id = "ask-udit-widget";
  const root = host.attachShadow({ mode: "open" });
  root.innerHTML = `<style>${css}</style>
  <div class="wrap">
    <div class="panel" role="dialog" aria-label="Chat with Udit's AI agent" hidden>
      <header><div class="mark" aria-hidden="true">UM</div><div class="t"><strong>Ask Udit <span class="badge">AI agent</span></strong>
        <small>Answers on Udit's behalf, from his resume</small></div><button class="x" aria-label="Close chat">×</button></header>
      <div class="log" role="log" aria-live="polite" aria-relevant="additions" aria-label="Conversation"></div>
      <p class="sr" role="status" aria-live="polite"></p>
      <div class="chips"></div>
      <form class="in"><textarea rows="1" maxlength="12000" aria-label="Message" enterkeyhint="send" placeholder="Ask about Udit…"></textarea><button class="send" type="submit">Send</button></form>
      <div class="foot">AI agent · not Udit himself</div>
    </div>
    <button class="launcher" aria-expanded="false" aria-label="Open chat with Udit's AI agent"><span class="mark">UM</span>Ask my AI agent</button>
  </div>`;
  (document.body || document.documentElement).appendChild(host);

  const panel = root.querySelector(".panel"), launcher = root.querySelector(".launcher"), log = root.querySelector(".log");
  const form = root.querySelector("form.in"), ta = root.querySelector("textarea"), sendBtn = root.querySelector(".send"), chips = root.querySelector(".chips");
  const status = root.querySelector('[role="status"]');
  const announce = (t) => { status.textContent = ""; setTimeout(() => (status.textContent = t), 30); };
  const DOTS = '<span class="dots" aria-hidden="true"><i></i><i></i><i></i></span>';
  let busy = false, sid = null;
  try { sid = sessionStorage.getItem("askudit.widget.session"); } catch (_) { /* ignore */ }
  if (!sid) { sid = "w" + Date.now().toString(36) + Math.random().toString(36).slice(2, 10); try { sessionStorage.setItem("askudit.widget.session", sid); } catch (_) { /* ignore */ } }

  function toggle(open) {
    panel.hidden = !open;
    launcher.setAttribute("aria-expanded", String(open));
    if (open) { if (!log.children.length) agentMsg().set(GREETING); ta.focus(); } else launcher.focus();
  }
  launcher.addEventListener("click", () => toggle(panel.hidden));
  root.querySelector(".x").addEventListener("click", () => toggle(false));
  root.addEventListener("keydown", (e) => { if (e.key === "Escape") toggle(false); });

  CHIPS.forEach((c) => { const b = document.createElement("button"); b.className = "chip"; b.type = "button"; b.textContent = c; b.onclick = () => send(c); chips.appendChild(b); });

  function agentMsg() {
    const m = document.createElement("div"); m.className = "m a";
    const c = document.createElement("div"); c.className = "c";
    const act = document.createElement("div"); act.className = "act";
    m.append(c, act); log.appendChild(m); log.scrollTop = log.scrollHeight;
    let raw = "";
    const paint = () => { c.innerHTML = raw ? md(raw) : DOTS; log.scrollTop = log.scrollHeight; };
    return { m, act, get text() { return raw; }, add(t) { raw += t; paint(); }, set(t) { raw = t; paint(); },
      fail(msg, retry) {
        raw = ""; c.className = "c err"; c.textContent = msg; act.textContent = "";
        if (retry) { const b = document.createElement("button"); b.type = "button"; b.className = "retry"; b.textContent = "Try again"; b.onclick = () => { m.remove(); retry(); }; c.appendChild(document.createElement("br")); c.appendChild(b); }
      } };
  }
  function leadForm(m) {
    const f = document.createElement("form"); f.className = "lead";
    f.noValidate = true;
    f.innerHTML = '<strong>Pass a message to Udit</strong><input name="name" placeholder="Name" aria-label="Name" required maxlength="100" autocomplete="name"><input name="email" type="email" placeholder="Email" aria-label="Email" required maxlength="254" autocomplete="email"><input name="company" placeholder="Company (optional)" aria-label="Company" maxlength="120" autocomplete="organization"><input name="role" placeholder="Role (optional)" aria-label="Role" maxlength="120"><input name="budget" placeholder="Budget range (optional)" aria-label="Budget range" maxlength="120"><textarea name="message" rows="2" placeholder="Message (optional)" aria-label="Message" maxlength="2000"></textarea><input class="hp" name="website" tabindex="-1" autocomplete="off" aria-hidden="true"><button class="send" type="submit" style="padding:8px 12px;text-align:center">Send</button><small class="st" role="status"></small>';
    f.onsubmit = async (e) => {
      e.preventDefault();
      const d = Object.fromEntries(new FormData(f).entries()), st = f.querySelector(".st");
      const badName = !d.name.trim(), badEmail = !/^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/.test(d.email.trim());
      f.elements.name.setAttribute("aria-invalid", String(badName)); f.elements.email.setAttribute("aria-invalid", String(badEmail));
      if (badName || badEmail) { st.textContent = "Please add your name and a valid email."; (badName ? f.elements.name : f.elements.email).focus(); return; }
      try {
        const r = await fetch(API + "/api/leads", { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: d.name.trim(), email: d.email.trim(), company: d.company || null, role: d.role || null, budget: d.budget || null,
            message: d.message || null, website: d.website || null, session_id: sid, source: "widget" }) });
        const b = await r.json().catch(() => ({}));
        if (!r.ok) throw new Error(b.detail || "Could not send");
        st.textContent = b.message; f.querySelectorAll("input,textarea,button").forEach((x) => (x.disabled = true));
      } catch (err) { st.textContent = String(err.message || err); }
    };
    m.appendChild(f);
  }

  async function send(text, retry) {
    text = (text || "").trim();
    if (!text || busy) return;
    busy = true; sendBtn.disabled = true; chips.hidden = true;
    root.querySelectorAll(".fu").forEach((n) => n.remove());
    if (!retry) { const u = document.createElement("div"); u.className = "m u"; u.textContent = text.length > 300 ? text.slice(0, 300) + "…" : text; log.appendChild(u); }
    ta.value = "";
    const view = agentMsg(); view.set(""); view.act.textContent = "Thinking…";
    log.setAttribute("aria-busy", "true");
    const waking = setTimeout(() => { view.act.textContent = "Waking up the server (free hosting, up to a minute)…"; }, 5000);
    try {
      const res = await fetch(API + "/api/chat", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, session_id: sid, channel: "widget" }) });
      if (!res.ok || !res.body) {
        const b = await res.json().catch(() => ({}));
        const e = new Error(typeof b.detail === "string" ? b.detail.replace(/^message: /, "") : "The agent is unavailable right now (" + res.status + ").");
        e.retry = res.status !== 422 && res.status !== 413; throw e;
      }
      clearTimeout(waking);
      const reader = res.body.getReader(), dec = new TextDecoder();
      let buf = "", done = null;
      for (;;) {
        const { value, done: eof } = await reader.read(); if (eof) break;
        buf += dec.decode(value, { stream: true });
        let i;
        while ((i = buf.indexOf("\n\n")) >= 0) {
          const line = buf.slice(0, i).split("\n").find((l) => l.startsWith("data:")); buf = buf.slice(i + 2);
          if (!line) continue;
          let ev; try { ev = JSON.parse(line.slice(5)); } catch (_) { continue; }
          if (ev.type === "token") view.add(ev.text);
          else if (ev.type === "replace") view.set(ev.text);
          else if (ev.type === "tool" && ev.label) view.act.textContent = ev.label;
          else if (ev.type === "node" && ev.status === "start" && ev.label && ev.node !== "respond") view.act.textContent = ev.label;
          else if (ev.type === "notice") view.act.textContent = ev.text;
          else if (ev.type === "error") { const e = new Error(ev.message || "Sorry, something went wrong."); e.retry = true; throw e; }
          else if (ev.type === "done") done = ev;
        }
      }
      if (!done) { const e = new Error("The connection dropped before the answer finished."); e.retry = true; throw e; }
      if (!view.text && done.answer) view.set(done.answer);
      view.act.textContent = "";
      if (done.mode === "offline-degraded") { const t = document.createElement("span"); t.className = "tag"; t.textContent = "offline answer"; view.act.appendChild(t); }
      if (done && done.sources && done.sources.length) {
        const s = document.createElement("div"); s.className = "src";
        done.sources.slice(0, 4).forEach((x) => { const p = document.createElement("span"); p.textContent = x.label || x.title.split("›").pop().trim(); s.appendChild(p); });
        view.m.appendChild(s);
      }
      if (done && done.needs_handoff) leadForm(view.m);
      if (done && done.follow_ups && done.follow_ups.length) {
        const fu = document.createElement("div"); fu.className = "fu";
        done.follow_ups.filter((q) => !/paste JD/i.test(q)).forEach((q) => { const b = document.createElement("button"); b.className = "chip"; b.type = "button"; b.textContent = q; b.onclick = () => send(q); fu.appendChild(b); });
        if (fu.children.length) view.m.appendChild(fu);
      }
      announce("Answer ready.");
    } catch (err) {
      const offline = err instanceof TypeError; // fetch() network failure
      view.fail(offline ? "I couldn't reach the server. Check your connection and try again." : String(err.message || err),
        offline || err.retry ? () => send(text, true) : null);
      announce("The answer failed.");
    }
    finally { clearTimeout(waking); busy = false; sendBtn.disabled = false; log.removeAttribute("aria-busy"); ta.focus(); log.scrollTop = log.scrollHeight; }
  }
  form.addEventListener("submit", (e) => { e.preventDefault(); send(ta.value); });
  ta.addEventListener("keydown", (e) => { if (e.isComposing || e.keyCode === 229) return; if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(ta.value); } });
  if (ds.open === "true") toggle(true);
})();
