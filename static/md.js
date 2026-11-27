/* Tiny, safe markdown renderer: HTML is escaped first, then a small whitelist of syntax is applied.
   Supports **bold**, *italic*, `code`, ```code blocks```, [links](https://...), bare URLs, - / 1. lists, paragraphs. */
(function (global) {
  "use strict";
  function esc(s) {
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }
  function safeUrl(u) {
    return /^https?:\/\/[^\s"'<>]+$/i.test(u) ? u : null;
  }
  function inline(text) {
    // text is already escaped
    const codes = [];
    text = text.replace(/`([^`\n]+)`/g, function (_, c) { codes.push(c); return "\u0000" + (codes.length - 1) + "\u0000"; });
    text = text.replace(/\[([^\]\n]{1,200})\]\((https?:\/\/[^\s)]+)\)/g, function (_, label, url) {
      const u = safeUrl(url.replace(/&amp;/g, "&"));
      return u ? '<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer">' + label + "</a>" : label;
    });
    text = text.replace(/(^|[\s(])((?:https?:\/\/)[^\s<)]+[^\s<).,;:!?])/g, function (_, pre, url) {
      const u = safeUrl(url.replace(/&amp;/g, "&"));
      return u ? pre + '<a href="' + esc(u) + '" target="_blank" rel="noopener noreferrer">' + url + "</a>" : pre + url;
    });
    text = text.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    text = text.replace(/(^|[^*\w])\*([^*\n]+)\*(?!\w)/g, "$1<em>$2</em>");
    text = text.replace(/\u0000(\d+)\u0000/g, function (_, i) { return "<code>" + codes[+i] + "</code>"; });
    return text;
  }
  function render(src) {
    if (!src) return "";
    const parts = String(src).split(/```/);
    let html = "";
    parts.forEach(function (part, idx) {
      if (idx % 2 === 1) {
        html += "<pre><code>" + esc(part.replace(/^[a-z0-9_-]*\n/i, "")) + "</code></pre>";
        return;
      }
      const lines = esc(part).split("\n");
      let list = null, para = [];
      function flushPara() { if (para.length) { html += "<p>" + inline(para.join(" ")) + "</p>"; para = []; } }
      function flushList() { if (list) { html += "</" + list + ">"; list = null; } }
      lines.forEach(function (line) {
        const ul = line.match(/^\s*[-*•]\s+(.*)$/);
        const ol = line.match(/^\s*\d+[.)]\s+(.*)$/);
        if (ul || ol) {
          flushPara();
          const kind = ul ? "ul" : "ol";
          if (list !== kind) { flushList(); html += "<" + kind + ">"; list = kind; }
          html += "<li>" + inline((ul || ol)[1]) + "</li>";
        } else if (!line.trim()) {
          flushPara(); flushList();
        } else {
          flushList(); para.push(line.trim());
        }
      });
      flushPara(); flushList();
    });
    return html;
  }
  global.AskMD = { render: render, escape: esc };
})(window);
