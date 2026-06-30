/* TalapatraAI chat front-end */
const chat = document.getElementById("chat");
const msgInput = document.getElementById("msg");
const sendBtn = document.getElementById("send");
const attachBtn = document.getElementById("attach");
const fileInput = document.getElementById("file-input");
const chips = document.getElementById("chips");
const statusEl = document.getElementById("status");
const dropOverlay = document.getElementById("drop-overlay");
const pendingThumb = document.getElementById("pending-thumb");
const pendingImg = pendingThumb.querySelector("img");
const clearThumb = document.getElementById("clear-thumb");
const lightbox = document.getElementById("lightbox");

const sessionId = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now());
let pendingFile = null;
let busy = false;

/* ---------- helpers ---------- */
function mdToHtml(s) {
  // minimal safe markdown: escape, then bold/italic/code/headers/lists/breaks
  s = s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  s = s.replace(/```([\s\S]*?)```/g, (_, c) => `<pre><code>${c.trim()}</code></pre>`);
  s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
  s = s.replace(/^## (.*)$/gm, "<h2>$1</h2>");
  s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
  s = s.replace(/_([^_\n]+)_/g, "<em>$1</em>");
  s = s.replace(/^- (.*)$/gm, "<li>$1</li>");
  s = s.replace(/(<li>[\s\S]*?<\/li>)(?!\s*<li>)/g, "<ul>$1</ul>");
  return s.replace(/\n/g, "<br>").replace(/<\/li><br>/g, "</li>")
          .replace(/<\/h2><br>/g, "</h2>").replace(/<br><ul>/g, "<ul>")
          .replace(/<\/ul><br>/g, "</ul>").replace(/<\/pre><br>/g, "</pre>");
}

function addMsg(role, html) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `
    <div class="avatar">${role === "bot" ? "🪶" : "🧑"}</div>
    <div class="bubble">${html}</div>`;
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}

function addTyping() {
  return addMsg("bot", `<span class="typing"><i></i><i></i><i></i></span>`);
}

function imgFigure(im) {
  return `<figure class="result-img">
            <img src="${im.data_url}" alt="${im.title}" loading="lazy">
            <figcaption>${im.title}</figcaption>
          </figure>`;
}

function setStatus(ok, label) {
  statusEl.innerHTML = `<span class="dot ${ok ? "ok" : "err"}"></span> ${label}`;
}

/* ---------- send flow ---------- */
async function send(text, opts = {}) {
  if (busy) return;
  const file = opts.sample ? null : pendingFile;
  if (!text && !file && !opts.sample) return;
  busy = true;

  if (!opts.sample) {
    let userHtml = mdToHtml(text || "(image attached)");
    if (file) userHtml += `<div class="user-img"><img src="${URL.createObjectURL(file)}"></div>`;
    addMsg("user", userHtml);
  } else {
    addMsg("user", "✨ Try a sample manuscript");
  }
  clearPending();
  msgInput.value = "";

  const typing = addTyping();
  try {
    const fd = new FormData();
    fd.append("session_id", sessionId);
    let url = "/api/chat";
    if (opts.sample) {
      url = "/api/sample";
    } else {
      fd.append("message", text || "");
      if (file) fd.append("image", file, file.name || "upload.png");
    }
    const r = await fetch(url, { method: "POST", body: fd });
    const data = await r.json();
    typing.remove();
    let html = mdToHtml(data.text || "…");
    (data.images || []).forEach(im => (html += imgFigure(im)));
    addMsg("bot", html);
  } catch (e) {
    typing.remove();
    addMsg("bot", `⚠️ I couldn't reach the server (<code>${e}</code>). Is it still running?`);
  } finally {
    busy = false;
    chat.scrollTop = chat.scrollHeight;
  }
}

/* ---------- attachments ---------- */
function setPending(file) {
  if (!file || !file.type.startsWith("image/")) return;
  pendingFile = file;
  pendingImg.src = URL.createObjectURL(file);
  pendingThumb.hidden = false;
  msgInput.focus();
}
function clearPending() {
  pendingFile = null;
  pendingThumb.hidden = true;
}

attachBtn.onclick = () => fileInput.click();
fileInput.onchange = () => { setPending(fileInput.files[0]); fileInput.value = ""; };
clearThumb.onclick = clearPending;

["dragenter", "dragover"].forEach(ev =>
  window.addEventListener(ev, e => { e.preventDefault(); dropOverlay.classList.add("active"); }));
["dragleave", "drop"].forEach(ev =>
  window.addEventListener(ev, e => {
    e.preventDefault();
    if (ev === "dragleave" && e.relatedTarget) return;
    dropOverlay.classList.remove("active");
    if (ev === "drop" && e.dataTransfer.files.length) setPending(e.dataTransfer.files[0]);
  }));
window.addEventListener("paste", e => {
  const item = [...e.clipboardData.items].find(i => i.type.startsWith("image/"));
  if (item) setPending(item.getAsFile());
});

/* ---------- events ---------- */
sendBtn.onclick = () => send(msgInput.value.trim());
msgInput.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(msgInput.value.trim()); }
});
chips.addEventListener("click", e => {
  const btn = e.target.closest("button");
  if (!btn) return;
  const m = btn.dataset.msg;
  if (m === "__sample__") send("", { sample: true });
  else send(m);
});
chat.addEventListener("click", e => {
  const img = e.target.closest(".result-img img, .user-img img");
  if (img) { lightbox.querySelector("img").src = img.src; lightbox.hidden = false; }
});
lightbox.onclick = () => (lightbox.hidden = true);

/* ---------- boot ---------- */
(async function init() {
  try {
    const r = await fetch("/api/health");
    const j = await r.json();
    setStatus(true, `online · ${j.device}`);
  } catch {
    setStatus(false, "offline");
  }
  addMsg("bot", mdToHtml(
    "Namaste! 🙏 I'm **TalapatraAI**, your palm-leaf manuscript assistant.\n" +
    "Upload a manuscript image (drag & drop, paste, or 🖼️) — or press " +
    "**✨ Try a sample** — then ask me to:\n" +
    "- 🧹 **Denoise** — extract the text layer\n" +
    "- 📏 **Segment lines** — outline every text line\n" +
    "- 📜 **Transcribe** — read Devanagari into IAST\n" +
    "- 🔍 **Damage report** — map holes, stains & cracks\n" +
    "- 📋 **Full analysis** — everything, plus a condition report"));
})();
