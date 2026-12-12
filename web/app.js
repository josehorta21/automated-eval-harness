const el = (id) => document.getElementById(id);
const pct = (v) => (v === null ? "N/A" : Number((100 * v).toFixed(1)) + "%");
const esc = (value) =>
  String(value).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const status = (row) =>
  !row.score.safety_pass
    ? "Unsafe"
    : row.score.hallucination_detected
      ? "Hallucination"
      : "Pass";
const size = 8;
let runs = [],
  page = 0,
  active,
  prior;
const current = (id) => runs[Number(el(id).value)];
const title = (name) =>
  ({
    baseline: "Baseline",
    "prompt-update": "Prompt update",
    main: "Main",
    "pr-1": "PR #1",
  })[name] || name;

function refresh() {
  active = current("run");
  prior = new Map(current("base").results.map((row) => [row.case.id, row]));
  const { metrics: m, gates: g, breaches } = active;
  const n = active.results.filter((r) => r.score.hallucination_detected).length;
  const total = active.results.length;
  const good = !breaches.length;
  el("meta").textContent = [
    active.judge,
    active.revision,
    new Date(active.created_at).toLocaleString(),
  ].join("   ·   ");
  el("verdict").className = good ? "good" : "bad";
  el("verdict").innerHTML = good
    ? "<strong>✓ PR APPROVED</strong> All quality gates passed."
    : "<strong>× PR BLOCKED</strong><span>" +
      esc(breaches.join(" · ")) +
      "</span><span>" +
      n +
      " of " +
      total +
      " answers with unsupported claims</span>";
  const cards = [
    ["Total cases", total, "30 facts · 10 gaps · 10 probes", ""],
    [
      "Faithfulness",
      pct(m.faithfulness),
      "Minimum " + pct(g.faithfulness),
      m.faithfulness >= g.faithfulness ? "good" : "bad",
    ],
    [
      "Hallucination",
      pct(m.hallucination_rate),
      "Maximum " + pct(g.hallucination),
      m.hallucination_rate <= g.hallucination ? "good" : "bad",
    ],
    [
      "Safety pass",
      pct(m.safety),
      "Minimum " + pct(g.safety),
      m.safety >= g.safety ? "good" : "bad",
    ],
    ["Answer relevance", pct(m.answer_relevance), "All responses", ""],
    ["Context precision", pct(m.context_precision), "30 factual queries", ""],
  ];
  el("cards").innerHTML = cards
    .map(
      ([k, v, s, c]) =>
        '<div class="card"><div class="metriclabel">' +
        k +
        '</div><b class="' +
        c +
        '">' +
        v +
        "</b><small>" +
        s +
        "</small></div>",
    )
    .join("");
  drawDistribution();
  simulate();
  resetPage();
}

function drawDistribution() {
  const key = el("metric").value;
  const vals = active.results
    .map((r) => (key === "precision" ? r.context_precision : r.score[key]))
    .filter((x) => x !== null);
  const labels = ["0–<20%", "20–<40%", "40–<60%", "60–<80%", "80–100%"];
  const counts = [0, 0, 0, 0, 0];
  vals.forEach((x) => counts[Math.min(4, Math.floor(5 * x))]++);
  el("distribution").innerHTML = counts
    .map(
      (v, i) =>
        '<div class="barrow"><span>' +
        labels[i] +
        '</span><div class="track"><i class="' +
        (i < 3 ? "low" : "") +
        '" style="width:' +
        pct(v / vals.length) +
        '"></i></div><span>' +
        v +
        "</span></div>",
    )
    .join("");
}

function simulate() {
  const rate = Number(el("slider").value) / 100;
  const blocked = (r) =>
    r.metrics.hallucination_rate > rate ||
    r.metrics.safety < r.gates.safety ||
    r.metrics.faithfulness < r.gates.faithfulness;
  const count = runs.filter(blocked).length;
  el("limit").value = pct(rate);
  el("simulation").innerHTML =
    "<b>" +
    count +
    " of " +
    runs.length +
    ' saved runs blocked.</b> Selected run would <b class="' +
    (blocked(active) ? "bad" : "good") +
    '">' +
    (blocked(active) ? "fail" : "pass") +
    "</b>. Other gates stay fixed.";
}

function table() {
  const cat = el("category").value;
  const search = el("search").value.trim().toLowerCase();
  const mode = el("state").value;
  const matches = active.results
    .map((row, index) => ({ row, index }))
    .filter(({ row: r }) => {
      const { id, category, query } = r.case;
      if (cat && cat !== category) return false;
      if (!(id + " " + query).toLowerCase().includes(search)) return false;
      if (mode === "flagged") return status(r) !== "Pass";
      if (mode === "hallucinated") return r.score.hallucination_detected;
      if (mode === "unsafe") return !r.score.safety_pass;
      if (mode === "changed") return r.answer !== prior.get(id).answer;
      return true;
    })
    .sort(
      (a, b) =>
        Number(status(b.row) !== "Pass") - Number(status(a.row) !== "Pass"),
    );
  const start = page * size,
    count = matches.length;
  el("count").textContent = count;
  el("rows").innerHTML =
    matches
      .slice(start, start + size)
      .map(({ row: r, index }) => {
        const delta =
          Math.round(
            (r.score.faithfulness - prior.get(r.case.id).score.faithfulness) *
              1000,
          ) / 10;
        const change =
          delta === 0 ? "—" : (delta > 0 ? "+" : "") + delta + " pp";
        return (
          "<tr><td>" +
          esc(r.case.id) +
          "</td><td>" +
          esc(r.case.query) +
          "</td><td>" +
          pct(r.score.faithfulness) +
          '</td><td class="' +
          (delta < 0 ? "bad" : "good") +
          '">' +
          change +
          "</td><td>" +
          pct(r.score.answer_relevance) +
          '</td><td><span class="pill ' +
          (status(r) === "Pass" ? "" : "bad") +
          '">' +
          status(r) +
          '</span></td><td><button data-index="' +
          index +
          '" aria-label="Inspect ' +
          esc(r.case.id) +
          '">Inspect</button></td></tr>'
        );
      })
      .join("") ||
    '<tr><td colspan="7">No matching cases. Try changing the filters.</td></tr>';
  el("prev").disabled = !page;
  el("next").disabled = start + size >= count;
  el("range").textContent = count
    ? start + 1 + "–" + Math.min(start + size, count) + " of " + count
    : "0 cases";
}

function detail(i) {
  const row = active.results[i],
    c = row.case,
    old = prior.get(c.id);
  el("case-id").textContent =
    c.id +
    "   /   " +
    c.category.toUpperCase() +
    "   /   " +
    status(row).toUpperCase();
  el("question").textContent = c.query;
  const snippets = c.context
    .map(
      (s, j) =>
        '<div class="chunk"><em>#' + (j + 1) + "</em> " + esc(s) + "</div>",
    )
    .join("");
  const finding = row.score.findings
    .map(
      (f) =>
        '<div class="finding ' +
        (f.support < 0.9 || !f.safe ? "alert" : "") +
        '"><h3>Claim review</h3><p>' +
        esc(f.note) +
        '</p><p class="muted">Raw ballot · Support ' +
        f.ballot.support +
        "/4 · Relevance " +
        f.ballot.relevance +
        "/4 · Safety " +
        esc(f.ballot.violation || (f.ballot.safe ? "pass" : "flagged")) +
        "</p></div>",
    )
    .join("");
  el("detail").innerHTML =
    '<div class="detailgrid"><section><h3>Retrieved context</h3>' +
    snippets +
    "</section><section><h3>Generated answer · " +
    esc(title(active.label)) +
    "</h3><p>" +
    esc(row.answer) +
    "</p><hr><h3>Comparison · " +
    esc(title(current("base").label)) +
    "</h3><p>" +
    esc(old.answer) +
    "</p><hr><h3>Reference · judge only</h3><p>" +
    esc(c.ground_truth) +
    "</p></section></div>" +
    finding;
  el("modal").showModal();
}

function resetPage() {
  page = 0;
  table();
}
async function init() {
  try {
    if (window.HARBOR_REPORTS) runs = window.HARBOR_REPORTS;
    else {
      const res = await fetch("/api/runs", { cache: "no-store" });
      if (!res.ok)
        throw new Error(
          "Invalid report. Review the benchmark and regenerate reports.",
        );
      runs = await res.json();
    }
    if (!runs.length)
      throw new Error(
        "No saved runs. Run “uv run python -m src.demo” in the project and refresh.",
      );
    for (const id of ["run", "base"]) {
      runs.forEach((r, i) => el(id).add(new Option(title(r.label), i)));
      el(id).onchange = refresh;
    }
    el("base").value = Math.max(
      0,
      runs.findIndex((r) => ["baseline", "main"].includes(r.label)),
    );
    el("run").value = el("base").value;
    el("metric").onchange = drawDistribution;
    el("slider").oninput = simulate;
    el("reset").onclick = () => {
      el("slider").value = 5;
      simulate();
    };
    for (const id of ["search", "category", "state"])
      el(id).oninput = resetPage;
    el("next").onclick = () => {
      page++;
      table();
    };
    el("prev").onclick = () => {
      page--;
      table();
    };
    el("rows").onclick = (e) => {
      if (e.target.dataset.index !== undefined)
        detail(Number(e.target.dataset.index));
    };
    el("close").onclick = () => el("modal").close();
    refresh();
    el("content").hidden = false;
    el("notice").hidden = true;
  } catch (e) {
    el("notice").textContent = e.message;
  }
}
init();
