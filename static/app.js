const el = (id) => document.getElementById(id);
const input = el("pw");
const COLORS = ["#ef4444", "#f59e0b", "#16a34a"];
const FILL = [34, 67, 100];
const ANGLE = [-55, 0, 55];
let wait, seq = 0;

el("eye").addEventListener("click", () => {
  const hide = input.type === "password";
  input.type = hide ? "text" : "password";
  el("eye").textContent = hide ? "Hide" : "Show";
});

document.querySelectorAll(".chips button").forEach((b) =>
  b.addEventListener("click", () => { input.value = b.dataset.v; input.type = "text"; el("eye").textContent = "Hide"; run(); })
);

function setFeatures(f) {
  el("f-upper").textContent = f ? f.uppercase : "–";
  el("f-lower").textContent = f ? f.lowercase : "–";
  el("f-digit").textContent = f ? f.numeric : "–";
  el("f-special").textContent = f ? f.special : "–";
}

function idle(message) {
  el("verdict").className = "verdict idle"; el("verdict").textContent = message || "Waiting…";
  el("len").textContent = 0; el("conf").textContent = "–";
  el("arc").setAttribute("stroke-dasharray", "0 100");
  el("needle").setAttribute("transform", "rotate(-90 100 100)");
  [0, 1, 2].forEach((i) => el("s" + i).classList.remove("on"));
  setFeatures(null);
}

function showError(text) {
  el("error").textContent = text;
  el("error").hidden = !text;
}

async function run() {
  const pwd = input.value;
  const mine = ++seq;                       // purane (der se aaye) jawab ignore karne ke liye
  if (!pwd) { showError(""); return idle(); }
  try {
    const r = await fetch("/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ password: pwd }) });
    const d = await r.json();
    if (mine !== seq) return;
    if (!r.ok) { showError(d.error || "Request failed."); return idle(); }
    showError("");
    const i = d.label;
    el("verdict").className = "verdict " + d.strength.toLowerCase();
    el("verdict").textContent = d.strength;
    el("len").textContent = d.length;
    el("conf").textContent = d.confidence + "%";
    el("arc").setAttribute("stroke-dasharray", FILL[i] + " 100");
    el("arc").style.stroke = COLORS[i];
    el("needle").setAttribute("transform", `rotate(${ANGLE[i]} 100 100)`);
    [0, 1, 2].forEach((k) => el("s" + k).classList.toggle("on", k === i));
    setFeatures(d.features);
  } catch (e) {
    if (mine !== seq) return;
    showError("");
    idle("Server not running");
  }
}

input.addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(run, 150); });
