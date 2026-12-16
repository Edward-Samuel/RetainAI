const $ = (s) => document.querySelector(s),
  main = $("main"),
  modal = $("dialog");
const icons = {
  Cases: "M3 5h18v14H3z M3 13h5l2 3h4l2-3h5",
  Customers:
    "M15 21v-2a6 5 0 0 0-12 0v2 M9 3a4 4 0 1 0 .01 0 M16 4q6 3 0 7 M18 15q4 1 3 6",
  Analytics: "M4 20V10 M11 20V4 M18 20v-7",
  add: "M12 5v14M5 12h14",
  search: "M17 17l4 4 M11 4a7 7 0 1 0 .01 0",
  ai: "M10 3Q10 12 2 13Q10 13 10 22Q11 13 19 13Q11 12 10 3 M19 2v6M16 5h6",
  trace: "M2 12h5l3-9 4 18 3-9h5",
  check: "M4 12l5 5L20 6",
  book: "M12 6Q8 3 2 5v15q5-2 10 0 5-2 10 0V5q-6-2-10 1V20",
  chat: "M4 4h16v13H9l-5 4z M8 9h8M8 13h5",
  shield: "M12 2l9 4q0 13-9 16Q3 19 3 6z M8 12l3 3 5-6",
  close: "M6 6l12 12M6 18L18 6",
};
const icon = (k) =>
  `<svg aria-hidden="true" class="icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[k]}"/></svg>`;
const esc = (s) =>
  String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const tag = (s, c = "") => `<span class="tag ${c}">${esc(s)}</span>`;
const status = (s) =>
  tag(
    s,
    {
      "Pending approval": "amber",
      Approved: "green",
      Closed: "green",
      Escalated: "red",
      "In review": "purple",
    }[s],
  );
const kv = (a, b) =>
  `<div class="row kv"><span>${esc(a)}</span><b>${esc(b)}</b></div>`;
const panel = (a, b) =>
  `<section class="panel pad"><h3 class="row">${a}</h3>${b}</section>`;
const btn = (label, fn, c = "") =>
  `<button class="${c}" onclick="${fn}">${label}</button>`;
let role = "agent",
  key = "",
  demo = false,
  tab = "Cases",
  items = [],
  people = [],
  current,
  selected,
  query = "",
  timer;
function notify(msg) {
  if (modal.open) {
    $("#error").textContent = msg;
    return;
  }
  clearTimeout(timer);
  $("#toast").hidden = false;
  $("#toast").textContent = msg;
  timer = setTimeout(() => ($("#toast").hidden = true), 4000);
}
window.onunhandledrejection = (e) => notify(e.reason.message);
async function api(path, data, id) {
  const res = await fetch("/" + path, {
    method: data ? "POST" : "GET",
    headers: {
      ...(key ? { Authorization: "Bearer " + key } : {}),
      "Content-Type": "application/json",
      ...(id ? { "Idempotency-Key": id } : {}),
    },
    body: JSON.stringify(data),
  });
  const r = await res.json();
  if (!res.ok)
    throw Error(
      typeof r.detail === "string" ? r.detail : "Check the supplied fields",
    );
  return r;
}
function popup(title, html, onSubmit) {
  modal.innerHTML = `<div class="row between"><h2>${title}</h2><button aria-label="Close" class="link" onclick="modal.close()">${icon("close")}</button></div><form>${html}<p class="gap" style="color:#b13737" id="error"></p></form>`;
  modal.showModal();
  $("form").onsubmit = async (e) => {
    e.preventDefault();
    if (!onSubmit) return;
    const button = e.submitter;
    button.disabled = true;
    try {
      await onSubmit(new FormData(e.target));
      modal.close();
      await render();
    } finally {
      button.disabled = false;
    }
  };
}
let guest;

function welcome() {
  main.innerHTML = `<section class="welcome panel">
    <div class="label">Interactive demo</div>
    <h1>Welcome to RetainAI</h1>
    <p>Explore a cancellation request, see what drives churn risk and compare recommended responses.</p>
    <div class="row">${btn("Explore live demo", "explore(this)", "primary")}${btn("Sign in", "login()")}</div>
    <small>No account needed for the demo. Use synthetic messages only. Your cases reset when you refresh or exit.</small>
  </section>`;
}

async function explore(button) {
  button.disabled = true;
  try {
    const samples = await api("guest");
    guest = samples;
    role = "guest";
    people = guest.customers;
    items = guest.cases;
    for (const item of items) item.status = item.decision?.approval_status || "Open";
    await render();
  } finally {
    button.disabled = false;
  }
}

function guestMetrics() {
  const count = (values) => {
    const counts = {};
    for (const v of values) counts[v] = (counts[v] || 0) + 1;
    return counts;
  };
  const times = items.filter(i => i.trace).map(i => i.trace.latency_ms).sort((a,b) => a-b);
  return {
    status: count(items.map(i => i.status)),
    risk: count(items.map(i => i.decision?.risk?.band).filter(Boolean)),
    outcomes: {},
    operations: {p95_ms: times[Math.ceil(times.length * .95) - 1], trace_failures: 0, tokens: 0, usd: 0},
  };
}

function login() {
  key = "";
  welcome();
  $("#account").innerHTML = "";
  popup(
    "Sign in",
    `<label>Access key<input name="key" type="password" required></label><button class="primary gap">Sign in</button>`,
    async (f) => {
      key = f.get("key");
      try {
        role = (await api("session")).role;
      } catch (error) {
        key = "";
        throw error;
      }
      selected = null;
    },
  );
}
const changeRole = async (r) => {
  role = r;
  key = "demo-" + role;
  await render();
};
function navigate(t) {
  tab = t;
  render();
}
async function render() {
  if (!key && !guest) return;
  $("nav").innerHTML = Object.keys(icons)
    .slice(0, 3)
    .map((t) => btn(icon(t) + t, `navigate('${t}')`, tab === t ? "active" : ""))
    .join("");
  $("#account").innerHTML = demo
    ? `<small class="hideSmall">Demo role</small><select aria-label="Demo role" onchange="changeRole(this.value)">${["agent", "supervisor", "admin"].map((r) => `<option value="${r}" ${r === role ? "selected" : ""}>${r[0].toUpperCase() + r.slice(1)}</option>`).join("")}</select>`
    : guest
      ? tag("Guest", "green") + btn("Exit demo", "location.reload()", "link")
      : esc(role) + btn("Sign out", "location.reload()", "link");
  if (!guest) [items, people] = await Promise.all([api("cases"), api("customers")]);
  const title = {
    Cases: "Case workspace",
    Customers: "Customers",
    Analytics: "Analytics",
  }[tab];
  main.innerHTML = `<div class="row title"><h1>${title}</h1>${tag("Synthetic data")}<div class="spacer"></div>${!guest && role !== "agent" ? btn(icon("shield") + "Offer policy", "limits()") : ""}${tab === "Customers" && role === "admin" ? btn("Import CSV", "upload()") : ""}${btn(icon("add") + "New case", "newCase()", "primary")}</div><div id="content"></div>`;
  if (tab === "Analytics") return analytics();
  if (tab === "Customers") {
    $("#content").innerHTML =
      `<section class="panel"><table><tr><th>Customer ID</th><th>Contract</th><th>Tenure</th><th>Monthly bill</th><th>Complaints</th><th>Cases</th><th></th></tr>${people
        .map(
          (c) =>
            `<tr><td><b>${c.customer_id}</b></td><td>${c.contract}</td><td>${c.tenure} mo</td><td>$${c.monthly}</td><td>${c.complaints}</td><td>${items
              .filter((i) => i.customer.customer_id === c.customer_id)
              .map((i) => btn("#" + i.id, `openCase(${i.id})`, "link"))
              .join(
                "",
              )}</td><td>${btn("New case", `newCase('${c.customer_id}')`, "link")}</td></tr>`,
        )
        .join(
          "",
        )}</table></section>${role !== "admin" ? '<p class="gap muted">CSV imports are available to admins.</p>' : ""}`;
    return;
  }
  if (!items.some((i) => i.id === selected)) selected = items[0]?.id;
  $("#content").innerHTML =
    `<div class="layout"><aside class="panel inbox"><div class="pad"><div class="row between"><h3>Case inbox</h3>${tag(items.length)}</div><div class="search">${icon("search")}<input type="search" value="${esc(query)}" placeholder="Search cases" aria-label="Search cases" oninput="query=this.value;list()"></div></div><div id="list"></div></aside><div id="detail" class="stack"></div></div>`;
  list();
  if (selected) await detail(selected);
}
function openCase(id) {
  selected = id;
  query = "";
  navigate("Cases");
}
function list() {
  $("#list").innerHTML =
    items
      .filter((i) =>
        [i.id, i.customer.customer_id, i.message, i.status]
          .join(" ")
          .toLowerCase()
          .includes(query.toLowerCase()),
      )
      .map(
        (i) =>
          `<button class="ticket ${i.id === selected ? "active" : ""}" onclick="detail(${i.id})"><div class="row between"><b>${i.customer.customer_id}</b><small>#${i.id}</small></div><p>${esc(i.message)}</p>${status(i.status)}</button>`,
      )
      .join("") || '<p class="pad">No matching cases</p>';
}
async function detail(id) {
  selected = id;
  list();
  const i = guest ? items.find(item => item.id === id) : await api("cases/" + id);
  if (guest) {
    i.history = items.filter(other => other.id < i.id && other.customer.customer_id === i.customer.customer_id);
    i.audit = [];
  }
  if (id !== selected || tab !== "Cases") return;
  current = i;
  const c = i.customer,
    d = i.decision,
    r = d?.risk,
    p = Math.round(100 * r?.probability);
  $("#detail").innerHTML = `<div class="split"><div class="stack">
 <section class="panel pad"><div class="row"><h2>Case #${id}</h2>${status(i.status)}<div class="spacer"></div>${d ? btn(icon("trace") + "View trace", "trace()", "link") : ""}</div>
 <div class="gap label">Customer message</div><p class="message">“${esc(i.message)}”</p>
 ${d ? `<div class="row">${tag(d.intent, "purple")}${tag(d.sentiment, d.sentiment === "Negative" ? "red" : "")}<small>${d.route === "keyword" ? "Keyword match" : Math.round(d.confidence * 100) + "% intent confidence"}</small></div>` : btn(icon("ai") + "Analyze case", "act('analyze')", "primary")}</section>
 ${d ? decision(i, d) : ""}</div><div class="stack">
 ${panel(icon("Customers") + "Customer profile", `<div class="row gap"><div class="avatar">${c.customer_id.slice(-2)}</div><div><b>${c.customer_id}</b><div class="sub">${i.verified ? "Identity verified" : "Identity unverified"}</div></div></div>${kv("Monthly bill", "$" + c.monthly.toFixed(2))}${kv("Contract", c.contract === "monthly" ? "Month-to-month" : "Annual")}${kv("Tenure", c.tenure + " months")}${kv("Past complaints", c.complaints)}`)}
 ${r ? panel(icon("trace") + "Churn risk", `<div class="gauge"><svg viewBox="0 0 180 100"><path d="M10 90a80 80 0 0 1 160 0" stroke="#edf1f3" stroke-width="14" fill="none" stroke-linecap="round"/><path d="M10 90a80 80 0 0 1 160 0" pathLength="100" stroke="${p >= 65 ? "#ed7661" : p >= 35 ? "#ecad48" : "#149684"}" stroke-dasharray="${p} 100" stroke-width="14" fill="none" stroke-linecap="round"/></svg><div><strong>${p}%</strong>${tag(r.band + " risk", p >= 65 ? "red" : p >= 35 ? "amber" : "green")}</div></div><div class="label gap">Top factors</div>${r.factors.map((f) => kv(f.label, (f.value > 0 ? "+" : "") + f.value.toFixed(2)) + `<div class="bar"><i style="width:${100 * Math.abs(f.value / r.factors[0].value)}%;background:${f.value > 0 ? "#ed8977" : "#149684"}"></i></div>`).join("")}<p class="sub gap">SHAP values in log odds show associations, not causes.</p>`) : d ? panel("Churn risk", "Unavailable") : ""}
 ${panel("Case history", i.history.map((x) => btn("#" + x.id + " · " + x.status, `detail(${x.id})`, "link")).join("") || '<p class="muted gap">No earlier cases</p>')}
 </div></div>`;
}

function decision(i, d) {
  const pending = ["In review", "Pending approval"].includes(i.status);
  return `<section class="panel pad recommend">
 <div class="row label">${icon("ai")}Recommended action</div>
 <h2>${d.recommendation}</h2>
 <p class="muted">${d.reason || (d.restricted ? "Eligible for one month based on churn risk, tenure and monthly spend." : "Selected from eligible actions using " + esc(d.versions.policy) + ".")}</p>
 <details class="gap"><summary>Action ranking</summary>${d.eligible_actions.map((a) => kv(a.name, a.score)).join("")}<small>${d.versions.policy} · Higher scores rank first</small></details>
 </section>
 <section class="panel pad"><h3 class="row">${icon("chat")}Response draft<div class="spacer"></div>${pending && !guest ? btn("Revise", "revise()", "link") : ""}</h3><p class="draft">${esc(d.draft)}</p>${d.citations ? '<p class="sub gap">' + d.citations.map(esc).join(" · ") + "</p>" : ""}
 ${guest ? "" : pending ? (d.restricted && role !== "supervisor" ? `<div class="row gap">${tag("Supervisor approval required", "amber")}</div>` : `<div class="actions">${btn(icon("check") + "Approve", "act('approve',true)", "primary")}${btn("Reject & escalate", "act('approve',false)")}</div>`) : `<div class="actions">${i.feedback ? tag(i.feedback.rating + " · " + i.feedback.outcome, "green") : ""}${!i.feedback || i.feedback.outcome === "Unknown" ? btn(i.feedback ? "Update outcome" : "Record feedback", "feedback()", "primary") : ""}</div>`}
 <p class="sub gap">${guest ? "Guest simulation. Approvals and feedback are disabled." : "Review only. No message or account change will be sent."}</p></section>
 ${panel(icon("book") + "Policy evidence " + tag(d.evidence.length), d.evidence.map((e) => `<details class="gap"><summary>${esc(e.source)} ${tag(e.version)}</summary><p>${esc(e.text)}</p></details>`).join("") || '<p class="gap">No matching policy. Manual review required.</p>')}`;
}
async function act(action, approve) {
  if (guest) {
    if (action !== "analyze") return;
    const item = current;
    const result = await api("guest/analyze", {
      customer_id: item.customer.customer_id, message: item.message, verified: item.verified,
    });
    Object.assign(item, result, {status: result.decision.approval_status});
    return render();
  }
  const { id, decision } = current;
  await api("cases/" + id + "/" + action, {
    decision_id: decision?.decision_id,
    approve,
  });
  await render();
}
function feedback() {
  const { id, feedback, decision } = current;
  popup(
    "Record feedback",
    `<label>Agent feedback<select name="rating">${(feedback ? [feedback.rating] : ["Accepted", "Rejected", "Resolved"]).map((v) => "<option>" + v + "</option>").join("")}</select></label><label>Eventual outcome<select name="outcome"><option>Unknown</option><option>Retained</option><option>Churned</option></select></label><button class="primary gap">Save feedback</button>`,
    (f) =>
      api("cases/" + id + "/feedback", {
        decision_id: decision.decision_id,
        ...Object.fromEntries(f),
      }),
  );
}
function newCase(id) {
  const request = crypto.randomUUID();
  popup(
    "New case",
    `<label>Customer<select name="customer_id" required>${people.map((c) => `<option ${id === c.customer_id ? "selected" : ""}>${c.customer_id}</option>`).join("")}</select></label><label>Customer message<textarea name="message" rows="5" required maxlength="2500" placeholder="Enter a synthetic support request"></textarea></label><label><input type="checkbox" name="verified"> Customer identity verified</label><button class="primary gap">Create case</button>`,
    async (f) => {
      if (guest) {
        const message = f.get("message").trim();
        if (!message) throw Error("Enter a synthetic message");
        selected = items[0].id + 1;
        items.unshift({
          id: selected, message, verified: f.has("verified"), status: "Open",
          customer: people.find(c => c.customer_id === f.get("customer_id")),
        });
      } else selected = (
        await api(
          "cases",
          { ...Object.fromEntries(f), verified: f.has("verified") },
          request,
        )
      ).id;
      tab = "Cases";
      query = "";
    },
  );
}
function upload() {
  popup(
    "Import customers",
    `<p class="gap">Use synthetic records with these columns</p><pre>customer_id,tenure,monthly,contract,complaints
TEL-1301,12,129,monthly,4</pre><input type="file" name="csv" required accept=".csv"><label>Access<select name="owner"><option value="agent">All roles</option><option value="supervisor">Supervisors and admins</option></select></label><button class="primary gap">Import</button>`,
    async (f) => {
      const r = await api("customers/import", {
        csv: await f.get("csv").text(),
        owner: f.get("owner"),
      });
      modal.close();
      notify(r.imported + " customers imported");
    },
  );
}
async function trace() {
  const i = current,
    t = guest ? i.trace : await api("traces/" + i.decision.trace_id);
  popup(
    "Analysis trace",
    `<pre>${esc(JSON.stringify(t, null, 2))}</pre>${t.url && /^https?:/.test(t.url) ? `<a href="${esc(t.url)}" target="_blank" rel="noopener">Open Langfuse</a>` : ""}<h3>Audit history</h3>${i.audit.map((a) => kv(a.event + " · " + a.actor, a.at + " UTC")).join("")}`,
  );
}
async function analytics() {
  const [m, r] = guest ? [guestMetrics(), guest.models] : await Promise.all([api("metrics"), api("models")]);
  if (tab !== "Analytics") return;
  const bars = (o) =>
    Object.entries(o)
      .map(
        ([k, v]) =>
          kv(k, v) +
          `<div class="bar"><i style="width:${(v * 100) / Math.max(1, ...Object.values(o))}%"></i></div>`,
      )
      .join("") || '<p class="gap muted">No observations yet</p>';
  $("#content").innerHTML =
    `<div class="stack"><div class="grid">${panel("Case status", bars(m.status))}${panel("Churn risk by case", bars(m.risk))}${panel("Recorded outcomes", bars(m.outcomes))}${panel("Operations", kv("Graph p95", m.operations.p95_ms == null ? "—" : m.operations.p95_ms + " ms") + kv("Trace export failures", m.operations.trace_failures) + kv("Model tokens", m.operations.tokens) + kv("Estimated cost", "$" + m.operations.usd.toFixed(4)))}</div><h2>Offline evaluation</h2><div class="grid">${panel("Average precision", bars({ Constant: r.majority_ap.toFixed(3), Logistic: r.logistic.average_precision.toFixed(3), Interaction: r.interaction.average_precision.toFixed(3) }))}${["base", "weak_offer"].map((k) => panel(k === "base" ? "Simulated net reward" : "Reduced offer effect", bars(Object.fromEntries(["bandit", "rules", "random"].map((a) => [a, r[k][a].mean[0].toFixed(3)]))))).join("")}</div><p class="muted">Model ${r.version} · Synthetic holdout and 10 simulation runs per scenario. Results do not establish real-world retention impact.</p>${experiments(r)}</div>`;
}
api("config").then((c) => {
  demo = c.demo;
  if (demo) changeRole(role);
  else welcome();
});
async function revise() {
  const { id, decision } = current;
  const choices = await api("phrasing");
  const options = (values) =>
    values
      .map((v, i) => `<option value="${i}">${esc(v || "None")}</option>`)
      .join("");
  popup(
    "Revise response",
    `<label>Opening<select name="opening">${options(choices.openings)}</select></label><p class="gap">${esc(decision.original || decision.draft)}</p><label>Closing<select name="closing">${options(choices.closings)}</select></label><button class="primary gap">Save revision</button>`,
    (f) =>
      api("cases/" + id + "/revise", {
        decision_id: decision.decision_id,
        ...Object.fromEntries(f),
      }),
  );
}
async function limits() {
  const { current: c, pending: p } = await api("policy");
  const view = (x) =>
    kv("Discount", x.discount ? "Enabled" : "Disabled") +
    kv("Plan comparison", x.plans ? "Enabled" : "Disabled") +
    kv("Maximum monthly bill", "$" + x.monthly_cap) +
    kv("Minimum tenure", x.min_tenure + " months");
  let html = `<p class="gap label">Active revision ${c.revision}</p>${view(c)}`;
  let submit;
  if (p) {
    html += `<p class="label gap">Pending revision ${c.revision + 1}</p>${view(p)}`;
    if (role === "supervisor") {
      html +=
        '<label>Decision<select name="action"><option>Reject</option><option>Approve</option></select></label><button class="primary gap">Record decision</button>';
      submit = (f) =>
        api("policy/review", {
          proposal: p,
          approve: f.get("action") === "Approve",
        });
    }
  } else if (role === "admin") {
    html += `<p class="label gap">Propose changes</p><label><input type="checkbox" name="discount" ${c.discount ? "checked" : ""}> Allow discounts</label><label><input type="checkbox" name="plans" ${c.plans ? "checked" : ""}> Allow plan comparison</label><label>Maximum monthly bill ($)<input type="number" min="0" max="150" name="cap" required value="${c.monthly_cap}"></label><label>Minimum tenure (months)<input type="number" min="6" max="240" name="tenure" required value="${c.min_tenure}"></label><button class="primary gap">Request supervisor review</button>`;
    submit = (f) =>
      api("policy", {
        revision: c.revision,
        discount: f.has("discount"),
        plans: f.has("plans"),
        monthly_cap: Number(f.get("cap")),
        min_tenure: Number(f.get("tenure")),
      });
  } else html += '<p class="gap muted">No changes awaiting review.</p>';
  popup("Offer policy", html, submit);
}
function experiments(r) {
  if (!r.ibm || !r.dqn) return "";
  return `<h2>Research models</h2><div class="grid">${panel(
    "IBM Telco · Average precision",
    Object.entries(r.ibm.models)
      .map(([name, v]) => kv(name, v.average_precision.toFixed(3)))
      .join("") + kv("Holdout records", r.ibm.sizes[2]),
  )}${panel("Three-turn simulation · Reward", ["dqn", "rules", "random"].map((k) => kv(k, r.dqn[k].mean[0].toFixed(3) + " ± " + r.dqn[k].ci95[0].toFixed(3))).join("") + '<p class="sub gap">95% intervals across ten evaluation seeds</p>')}${r.benchmark ? panel("Regression benchmark", kv("Graph p95", r.benchmark.first_50_graph_p95_ms.toFixed(1) + " ms") + kv("Source recall", Math.round(100 * r.benchmark.source_recall) + "%") + kv("Unknown abstention", Math.round(100 * r.benchmark.unknown_abstention) + "%")) : ""}</div><p class="muted">Offline experiments only. The support workspace uses the synthetic churn model and one-step bandit.</p>`;
}
