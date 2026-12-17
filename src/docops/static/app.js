"use strict";

const $ = (sel) => document.querySelector(sel);
const form = $("#ask");
const input = $("#q");
const result = $("#result");
const bar = $("#bar");
const go = $("#go");

const EXAMPLES = [
  "How do I return a 201 status code when creating an item?",
  "How do I enable CORS for a React frontend on localhost:3000?",
  "How do I protect endpoints with OAuth2 and JWT tokens?",
  "How do I run code at startup and clean it up on shutdown?",
  "How do I write a Dockerfile for a FastAPI app?",
];

// ---------- theme ----------
const root = document.documentElement;
const savedTheme = localStorage.getItem("docops-theme");
if (savedTheme) root.dataset.theme = savedTheme;
else if (window.matchMedia("(prefers-color-scheme: dark)").matches) root.dataset.theme = "dark";

$("#theme").addEventListener("click", () => {
  root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
  localStorage.setItem("docops-theme", root.dataset.theme);
});

// ---------- backend badge ----------
fetch("/health")
  .then((r) => r.json())
  .then((h) => {
    $("#backend").textContent = `${h.backend} · ${h.model}`;
  })
  .catch(() => {
    $("#backend").textContent = "offline";
  });

// ---------- example chips ----------
const nav = $("#examples");
for (const ex of EXAMPLES) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "chip";
  b.textContent = ex;
  b.addEventListener("click", () => {
    input.value = ex;
    form.requestSubmit();
  });
  nav.appendChild(b);
}

// ---------- deep links: ?theme=dark and ?q=... (shareable, auto-asks) ----------
const params = new URLSearchParams(location.search);
if (params.get("theme") === "dark" || params.get("theme") === "light") {
  root.dataset.theme = params.get("theme");
}

// ---------- keyboard: "/" or Cmd/Ctrl-K focuses the field ----------
document.addEventListener("keydown", (e) => {
  const typing = document.activeElement === input;
  if ((e.key === "/" && !typing) || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k")) {
    e.preventDefault();
    input.focus();
    input.select();
  } else if (e.key === "Escape" && typing) {
    input.blur();
  }
});

// ---------- tiny, safe renderer ----------
function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]),
  );
}

// Render answer text: fenced code blocks, inline code, paragraphs, and [n]
// markers turned into superscript links to citation n. Code fences become
// top-level <pre> blocks wherever they sit — a <pre> can't live inside a <p>.
function renderAnswer(text, citations) {
  const linkMarker = (_, n) => {
    const i = parseInt(n, 10);
    if (i >= 1 && i <= citations.length) {
      return `<sup><a href="${escapeHtml(citations[i - 1].url)}" target="_blank" rel="noopener">[${i}]</a></sup>`;
    }
    return `[${n}]`;
  };

  const renderProse = (chunk) =>
    chunk
      .split(/\n{2,}/)
      .map((block) => block.trim())
      .filter(Boolean)
      .map((block) => {
        let b = escapeHtml(block);
        b = b.replace(/`([^`]+)`/g, (_, c) => `<code>${c}</code>`);
        b = b.replace(/\[(\d+)\]/g, linkMarker);
        b = b.replace(/\n/g, "<br />");
        return `<p>${b}</p>`;
      })
      .join("");

  // Split on fenced code blocks; odd segments are the code inside the fences.
  const parts = text.split(/```[\w-]*\n?([\s\S]*?)```/g);
  return parts
    .map((part, i) =>
      i % 2 === 1
        ? `<pre><code>${escapeHtml(part.replace(/\n$/, ""))}</code></pre>`
        : renderProse(part),
    )
    .join("");
}

function citationsHtml(citations) {
  if (!citations.length) return "";
  const items = citations
    .map((c, i) => {
      const anchor = c.url.includes("#") ? c.url.split("#")[1] : "";
      const path = c.url.replace(/^https?:\/\/[^/]+/, "").split("#")[0];
      return `<a class="cite" href="${escapeHtml(c.url)}" target="_blank" rel="noopener">
        <span class="cite-num">[${i + 1}]</span>
        <span class="cite-body">
          <span class="cite-title">${escapeHtml(c.title || path)}</span>
          <div class="cite-url">${escapeHtml(path)}${anchor ? "#" + escapeHtml(anchor) : ""}</div>
        </span>
      </a>`;
    })
    .join("");
  return `<div class="cites"><div class="cites-label">Citations</div>${items}</div>`;
}

function sourcesHtml(sources) {
  if (!sources || !sources.length) return "";
  const rows = sources
    .map((s) => {
      const path = s.url.replace(/^https?:\/\/[^/]+/, "");
      return `<div class="src"><span class="src-score">${s.score.toFixed(3)}</span>
        <a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${escapeHtml(path)}</a></div>`;
    })
    .join("");
  return `<details class="srcs"><summary>Retrieved ${sources.length} sources</summary>${rows}</details>`;
}

function metaHtml(data) {
  const bits = [
    `<span><b>${data.backend}</b> · ${data.model}</span>`,
    `<span><b>${data.latency_s.toFixed(1)}</b>s</span>`,
    `<span><b>${data.input_tokens + data.output_tokens}</b> tokens</span>`,
  ];
  return `<div class="meta">${bits.join("")}</div>`;
}

function render(data) {
  let body;
  if (data.refused) {
    body = `<div class="refused">
      <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" style="flex:none;margin-top:2px">
        <circle cx="9" cy="9" r="7" /><path d="M9 5.5V10" stroke-linecap="round" /><circle cx="9" cy="12.6" r="0.4" fill="currentColor" />
      </svg>
      <div>${escapeHtml(data.text)}</div>
    </div>`;
  } else {
    body = `<div class="answer">${renderAnswer(data.text, data.citations)}</div>${citationsHtml(data.citations)}`;
  }
  result.innerHTML = body + sourcesHtml(data.sources) + metaHtml(data);
  result.hidden = false;
}

function renderError(msg) {
  result.innerHTML = `<div class="refused">
    <svg width="18" height="18" viewBox="0 0 18 18" fill="none" stroke="currentColor" stroke-width="1.5" style="flex:none;margin-top:2px">
      <circle cx="9" cy="9" r="7" /><path d="M9 5.5V10" stroke-linecap="round" /><circle cx="9" cy="12.6" r="0.4" fill="currentColor" />
    </svg><div>${escapeHtml(msg)}</div></div>`;
  result.hidden = false;
}

// ---------- submit ----------
let inFlight = false;

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (question.length < 3 || inFlight) return;

  inFlight = true;
  bar.hidden = false;
  go.disabled = true;
  go.textContent = "…";

  try {
    const res = await fetch("/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) {
      const detail = await res.json().catch(() => ({}));
      renderError(detail.detail || `Request failed (${res.status}).`);
    } else {
      render(await res.json());
    }
  } catch {
    renderError("Could not reach the server. Is the API running?");
  } finally {
    inFlight = false;
    bar.hidden = true;
    go.disabled = false;
    go.textContent = "Ask";
  }
});

// Auto-ask when the page is opened with ?q=... (shareable answer links).
const presetQuestion = params.get("q");
if (presetQuestion) {
  input.value = presetQuestion;
  form.requestSubmit();
}
