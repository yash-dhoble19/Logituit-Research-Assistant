"use strict";

const $ = (id) => document.getElementById(id);
const question = $("question");
const mode = $("mode");

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value) node.textContent = value;
  if (className) node.className = className;
  return node;
}

async function getJSON(path) {
  const result = await fetch(path);
  if (!result.ok) throw new Error("The requested information is unavailable.");
  return result.json();
}

function updateMode() {
  $("mode-hint").textContent = mode.value === "groq"
    ? "Groq receives your question and the retrieved passages."
    : "Offline mode quotes relevant excerpts from the local index.";
}

getJSON("/api/info").then((info) => {
  mode.value = info.default_mode;
  $("stats").textContent = [
    `${info.pages} indexed records`,
    `${info.chunks} passages`,
    info.source_type === "live_html_crawl" ? "HTML crawl" : "Official-source snapshot",
  ].join(" · ");
  updateMode();
}).catch(() => { $("stats").textContent = "Index status unavailable"; });

getJSON("/api/evaluation").then((report) => {
  const summary = report.retrieval_summary.hybrid;
  const percent = (value) => new Intl.NumberFormat("en", {style:"percent", maximumFractionDigits:1}).format(value);
  for (const [value, label] of [
    [percent(summary.page_recall_at_5), "Page recall@5"],
    [String(report.questions), "Benchmark questions"],
  ]) {
    const item = element("div", "", "metric");
    item.append(element("strong", value), element("span", label));
    $("metrics").append(item);
  }
}).catch(() => { $("metrics").textContent = "Run evaluate.py to generate the benchmark report."; });

mode.addEventListener("change", updateMode);
updateMode();

for (const button of $("examples").querySelectorAll("button")) {
  button.addEventListener("click", () => {
    question.value = button.textContent.trim();
    question.focus();
  });
}

function render(response) {
  $("claims").replaceChildren();
  $("sources").replaceChildren();
  $("response-meta").textContent = [
    response.model || "Offline evidence", `${response.latency_ms} ms`,
  ].join(" · ");
  if (!response.answered) $("claims").append(element("p", response.answer));

  for (const claim of response.claims) {
    const line = element("p", claim.text, "claim");
    for (const sourceId of new Set(claim.source_ids)) {
      const cite = element("a", `[${sourceId}]`, "cite");
      cite.href = `#source-${sourceId}`;
      cite.addEventListener("click", () => {
        $(`source-${sourceId}`).open = true;
      });
      line.append(cite);
    }
    $("claims").append(line);
  }

  if (response.sources.length) {
    $("sources").append(element("h2", "Retrieved passages"));
  }
  for (const source of response.sources) {
    const details = element("details");
    details.id = `source-${source.id}`;
    const label = `[${source.id}] ${source.title} · ${source.section}`;
    const opener = element("summary", label + (source.cited ? " · Cited" : ""));
    const excerpt = element("p", source.excerpt, "excerpt");
    const link = element("a", "Open official source ↗");
    link.href = source.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    details.append(opener, excerpt, link);
    $("sources").append(details);
  }
  $("result").hidden = false;
}

$("ask-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("submit").disabled = true;
  $("result").hidden = true;
  $("status").className = "";
  $("status").textContent = "Searching the Logituit sources…";
  try {
    const result = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question.value.trim(), mode: mode.value}),
    });
    const value = await result.json();
    if (!result.ok) throw new Error(typeof value.detail === "string" ? value.detail : "Enter a question between 3 and 500 characters.");
    render(value);
    $("status").textContent = "";
  } catch (error) {
    $("status").className = "error";
    $("status").textContent = error.message;
  } finally {
    $("submit").disabled = false;
  }
});
