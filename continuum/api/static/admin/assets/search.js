import { ContinuumClient, recordJson } from "/sdk/continuum.js";
import { enableReports, filterSummary, issues, metricReason, ops } from "./reports.js";

const $ = (id) => document.getElementById(id);
const form = $("search-form");
const demo = document.body.dataset.mode === "demo";
const zone = demo ? "Asia/Shanghai" : new Intl.DateTimeFormat().resolvedOptions().timeZone || "UTC";
const dayFormat = new Intl.DateTimeFormat("sv-SE", { timeZone: zone, year: "numeric", month: "2-digit", day: "2-digit" });
const timeFormat = new Intl.DateTimeFormat("sv-SE", { timeZone: zone, hour: "2-digit", minute: "2-digit" });
const sdk = new ContinuumClient({ baseUrl: location.origin, authMode: "admin", jsonCodec: recordJson });
const domains = new Map();
const demoNames = new Map([["facilities", "设施维护"], ["canteen", "制度与凭据"], ["personal", "个人记录"]]);
const states = new Map([["planned", "已安排"], ["scheduled", "已安排"], ["completed", "已完成"],
  ["cancelled", "已取消"], ["canceled", "已取消"], ["any", "不限状态"]]);
const modes = new Map([["hybrid", "混合检索"], ["lexical", "关键词检索"], ["filter", "条件筛选"], ["structured", "档案字段查询"], ["report", "跨表统计"]]);
const intentSources = new Map([["literal", "原文直接命中，跳过模型解析"], ["model", "检索模型解析"],
  ["schema", "按表定义直接查询"], ["offline", "本地语义分类，按表查询"]]);
const modesHint = new Map([["model", "从问题中识别"], ["phrase", "原文状态短语"], ["request", "手动筛选"]]);
const operators = new Map([["exists", "有记录"], ["contains", "包含"], ["eq", "等于"], ["gte", "至少"],
  ["gt", "大于"], ["lte", "至多"], ["lt", "小于"], ["in", "属于"], ["nin", "排除"], ["ne", "不等于"]]);
const matchLabels = { field: "字段名称或说明", table: "任务表", category: "分类枚举", direction: "收支方向",
  synonym: "同义词", selected: "指定来源", model: "模型匹配", model_selected: "模型匹配后指定来源" };
const changeReasons = { current_incomplete: "本期数据不足", previous_incomplete: "基期数据不足",
  no_previous: "基期无可用值", zero_previous: "基期为零", out_of_range: "变化率超出范围" };

let ready = false;
let presets = [];
let activeSearch = null;
let lastRequest = null;
let shown = null;
let selected = null;
let activeHistory = null;
let snapshot = null;
let hasTableSearch = false;
let openAnswer;

function element(tag, text = "", cls = "") {
  const item = document.createElement(tag);
  item.textContent = text;
  if (cls) item.className = cls;
  return item;
}

function button(label, handler, cls = "quiet-button") {
  const item = element("button", label, cls);
  item.type = "button";
  item.addEventListener("click", handler);
  return item;
}

function link(label, href) {
  const item = element("a", label, "quiet-button");
  item.href = href;
  return item;
}

function labelDomain(domain) {
  return domains.get(domain) || domain || "全部档案";
}

function day(iso) {
  if (!iso) return "";
  if (/^\d{4}-\d{2}-\d{2}$/u.test(iso)) return iso;
  const value = new Date(iso);
  return Number.isNaN(value.getTime()) ? "" : dayFormat.format(value);
}

function recordDate(row) {
  const date = day(row.occurred_at || row.date);
  return row.time_precision === "month" ? date.slice(0, 7) : date;
}

function stateLabel(value) {
  return states.get(value) || (typeof value === "string" ? value : "");
}

function recordName(row) {
  const title = row.data?.title;
  if (typeof title === "string" && title.trim()) return title.trim();
  const summary = row.summary || "";
  return /《([^》]+)》/u.exec(summary)?.[1] || summary.split(/[。！？\n]/u, 1)[0]?.trim() || row.entity_id;
}

function metadata(entries) {
  return entries.flatMap(([key, value]) =>
    value === "" || value == null ? [] : [element("dt", key), element("dd", String(value))]);
}

function recordMeta(row) {
  const meta = element("span", "", "record-meta");
  const status = row.data?.status ?? row.state;
  for (const value of [recordDate(row), labelDomain(row.domain)]) {
    if (value) meta.append(element("span", value));
  }
  if (stateLabel(status)) {
    const state = element("span", stateLabel(status), "state");
    state.dataset.state = status;
    meta.append(state);
  }
  return meta;
}

function toggleControls() {
  const disabled = !ready || !!activeSearch;
  for (const input of form.querySelectorAll("[data-query]")) input.disabled = disabled;
  $("run").hidden = !!activeSearch;
  $("stop").hidden = !activeSearch;
  $("latest").disabled = disabled;
  $("show-examples").disabled = disabled;
}

function updateFilters() {
  const explicit = [!!($("date-from").value || $("date-to").value), !!$("evidence").value, !!$("method").value];
  const count = explicit.filter(Boolean).length;
  $("filter-count").textContent = String(count);
  $("filter-count").hidden = !count;
  for (const item of $("scope-list").querySelectorAll("button")) {
    item.setAttribute("aria-pressed", String(item.value === $("scope").value));
  }
  $("snapshot").hidden = snapshot == null;
  $("snapshot-label").textContent = snapshot == null ? "" : "历史快照 v" + snapshot;
}

function restoreInputs(body) {
  $("query").value = body.query;
  $("scope").value = body.domains?.[0] || "";
  $("date-from").value = body.start || "";
  $("date-to").value = body.end || "";
  $("evidence").value = body.evidence || "";
  $("method").value = body.lexical_only ? "lexical" : "";
  snapshot = body.version ?? null;
  updateFilters();
}

function readInputs() {
  const query = $("query").value.trim();
  const start = $("date-from").value;
  const end = $("date-to").value;
  if (!query) {
    $("query").focus();
    throw new Error("请输入要检索的内容。");
  }
  if (start && end && start > end) {
    $("filters").open = true;
    $("date-to").focus();
    throw new Error("事件止日应在事件起日当天或之后。");
  }
  const domain = $("scope").value;
  const evidence = $("evidence").value;
  const previous = shown?.result.structured?.operation === "report" ? shown.result.search_plan : null;
  return { query, timezone: zone, top_k: 12,
    ...(previous && { previous_query: previous.topic, report_sources: previous.report_sources }),
    ...(domain && { domains: [domain] }), ...(start && { start }), ...(end && { end }),
    ...(evidence && { evidence }), ...($("method").value && { lexical_only: true }),
    ...(snapshot != null && { version: snapshot }) };
}

function rangeText({ start, end }) {
  const from = day(start);
  const to = day(end);
  const begin = from && start.includes("T") ? timeFormat.format(new Date(start)) : "00:00";
  const finish = to && end.includes("T") ? timeFormat.format(new Date(end)) : "23:59";
  if (begin !== "00:00" || finish !== "23:59") {
    if (from && from === to) return from + " " + begin + " 至 " + finish;
    if (from && to) return from + " " + begin + " 至 " + to + " " + finish;
    return from ? from + " " + begin + " 起" : "截至 " + to + " " + finish;
  }
  if (from && to) return from === to ? from : from + " 至 " + to;
  if (from) return from + " 起";
  return to ? "截至 " + to : "";
}

function orderText({ order, take = 1, offset = 0 }) {
  if (order !== "latest" && order !== "earliest") return "";
  const descending = order === "latest";
  if (offset) return `按发生时间取${descending ? "倒数" : ""}第 ${offset + 1} 条`;
  return `按发生时间取${descending ? "最近" : "最早"}${take === 1 ? "一" : take}条`;
}

const searchOperations = { list: "查看记录", count: "统计条数", sum: "求和", days: "计算日期间隔", report: "分组统计" };
const fallbackReasons = { busy: "模型正在处理另一项查询", warming: "模型正在准备", timeout: "本次查询超过了响应时限" };

function planStep(title, ...lines) {
  const step = element("li");
  step.append(element("h3", title), ...lines.filter(Boolean).map(line => element("p", line)));
  $("plan-fields").append(step);
  return step;
}

function selectionText(plan, body, reads) {
  const table = plan.kind || body.kind;
  const domain = plan.domain || body.domains?.[0];
  const scope = [domain, table].filter(Boolean).join("/") || "全部可访问档案";
  const dates = (plan.date_windows || [plan]).map(rangeText).filter(Boolean).join("、");
  return [plan.table_label, scope, dates || plan.date_expression || (plan.unresolved_time ? "日期待确认" : "时间不限"),
    plan.summary_contains && "摘要包含“" + plan.summary_contains + "”", orderText(plan),
    reads != null && "读出 " + reads + " 条"].filter(Boolean).join(" · ");
}

function traceDetails(step, title, describe) {
  const details = element("details", "", "sources");
  details.append(element("summary", title));
  details.addEventListener("toggle", () => {
    if (details.open && !details.querySelector("pre")) details.append(element("pre", describe()));
  });
  step.append(details);
}

function evidenceDetails(step, rows, answer, mode) {
  const evidence = answer.contributors || rows;
  if (!evidence.length) return;
  const label = mode === "report" ? " 条关联任务" : " 条依据及字段";
  traceDetails(step, "查看 " + evidence.length + label, () => {
    const byEvent = new Map(rows.map(row => [row.event_id, row]));
    const lines = evidence.map(item => {
      const row = byEvent.get(item.event_id);
      const parts = [item.date || (row && recordDate(row)), row && recordName(row), item.entity_id];
      if (item.value != null) parts.push(item.value + " " + answer.unit);
      if (mode === "hybrid" && item.score != null) parts.push("排序得分 " + item.score);
      const fields = row?.exercises?.map(exercise => exercise.name + " " + exercise.sets + " 组 · " + exercise.pointers.join("、"));
      return [parts.filter(Boolean).join(" · "), item.pointers?.join("、"), row?.match_quote, ...(fields || [])]
        .filter(Boolean).join("\n");
    });
    return lines.join("\n\n");
  });
}

function calculation(answer, rows) {
  if (answer.operation === "days" && answer.value != null) {
    return answer.end + " − " + answer.start + " = " + answer.value + " 个自然日";
  }
  if (answer.operation === "sum" && answer.contributors?.length > 1) {
    const values = answer.contributors.map(item => item.value);
    const terms = values.length <= 10 ? values.join(" + ") : "合计 " + values.length + " 条记录";
    return answer.label + " · " + terms + " = " + answer.value + " " + answer.unit;
  }
  if (answer.operation === "count") return "按符合条件的记录总数计数，共 " + answer.value + " 条。";
  const row = rows[0];
  if (rows.length === 1 && row.completed_sets != null && row.exercises?.length &&
      (answer.operation === "list" || answer.unit === "组")) {
    const sets = row.exercises.map(item => item.name + " " + item.sets);
    return "只计已完成的组 · " + sets.join(" + ") + " = " + row.completed_sets + " 组";
  }
  if (answer.operation === "sum" && answer.value != null) return answer.label + "取值为 " + answer.value + " " + answer.unit;
}

function renderScope(body, result) {
  const { search_plan: plan, structured: answer = {}, trace = {}, mode } = result;
  const method = modes.get(mode);
  const operation = searchOperations[answer.operation];
  const source = body.lexical_only ? "手动选择关键词" : intentSources.get(plan.intent_source);
  const sources = [...new Set([source, intentSources.get(plan.compare_with?.intent_source)].filter(Boolean))];
  $("plan-line").textContent = [method, operation, trace.search_ms != null && "检索 " + trace.search_ms + " ms"]
    .filter(Boolean).join(" · ");
  planStep("解析问题",
    [sources.join("、") || method, plan.measure].filter(Boolean).join(" · "),
    plan.topic && plan.topic !== body.query && "检索主题为“" + plan.topic + "”",
    trace.literal_probe && plan.intent_source !== "literal" && "原文未直接命中，继续解析。",
    trace.keys && "按编号限定候选记录 · " + trace.keys.join("、"),
    result.search_fallback && (fallbackReasons[result.search_fallback] || "模型暂不可用") + "，改用" + method + "。");
  const roles = { fact: "事实", entity: "实体", catalog: "目录" };
  const scope = planStep("限定检索范围",
    ["快照 v" + result.archive_version, plan.timezone, result.roles.map(role => roles[role] || role).join("、"),
      stateLabel(plan.evidence) || "状态不限", modesHint.get(plan.evidence_source), plan.evidence_phrase].filter(Boolean).join(" · "),
    plan.unresolved_time && "有日期未能解析，请核对实际范围。");
  traceDetails(scope, "查看执行参数", () => recordJson.stringify({
    archive_version: result.archive_version, roles: result.roles, top_k: body.top_k,
    search_plan: plan, filters: answer.filters, aggregation: answer.query, trace
  }, 2));
}

function renderPlan(body, result) {
  const { search_plan: plan, structured: answer = {}, trace = {}, results: rows, mode } = result;
  if (!plan) return;
  const report = answer.operation === "report";
  const unresolved = answer.operation === "unresolved";
  renderScope(body, result);
  $("plan").hidden = false;
  if (report) {
    renderReportPlan(answer);
  } else if (plan.domain || !unresolved) {
    const selections = [plan, plan.compare_with].filter(Boolean);
    const filters = (answer.filters || []).map(({ field, member, negated, op, value }) =>
      [negated ? "排除" : "保留", field, member, operators.get(op), value].filter(v => v !== "" && v != null).join(" "));
    planStep(mode === "structured" ? "按表读取记录" : "检索候选记录",
      ...selections.map((p, i) => selectionText(p, body, mode === "structured" ? trace.reads?.[i] : null)),
      trace.available != null && trace.available !== trace.reads[0] && "索引条件匹配 " + trace.available + " 条",
      ...filters, trace.required_terms && "整句未命中，改为同时匹配“" + trace.required_terms.join("”、“") + "”。",
      plan.as_of && "计算基准日为 " + plan.as_of);
    if (trace.distinct_hits != null) {
      planStep("合并关键词和向量结果",
        "各时间范围读出 " + trace.reads.join("、") + " 条 · 召回 " + trace.recalled + " 条次 · 重排 " + trace.reranked + " 条次",
        trace.retried_question && "部分候选未命中，使用完整原问重试。",
        trace.verified_documents && "已按文档内容核对候选记录。",
        "筛选并去重后剩余 " + trace.distinct_hits + " 条。");
    }
  }
  if (answer.reason) {
    const choices = plan.table_choices?.map(item => item.domain + "/" + item.kind).join("、");
    const step = planStep(unresolved && !trace.reads ? "暂停查询" : "无法完成计算",
      choices && "候选表 · " + choices, answer.unverified_records && answer.unverified_records + " 条缺少必要字段", result.answer);
    step.className = "stopped";
    evidenceDetails(step, rows, answer, mode);
    return;
  }
  const example = demo && !body.version && !body.start && !body.end && !body.evidence && !body.lexical_only &&
    presets.find(item => item.query === body.query && item.domain === body.domains?.[0]);
  const actual = new Set(rows.map(row => row.entity_id));
  const matches = example && actual.size === example.expected.length && example.expected.every(id => actual.has(id));
  const total = report ? answer.matched_groups : answer.matched_records ?? result.count;
  const outcome = report ? "符合条件 " + total + " 组，展示 " + answer.groups.length + " 组" :
    (total > rows.length ? "匹配 " + total + " 条，" : "") + "返回 " + rows.length + " 条记录";
  const step = planStep(total ? "生成回答" : "核对空结果", calculation(answer, rows),
    plan.summary_aspect && answer.operation === "list" && plan.summary_aspect + "按档案摘要展示",
    [outcome, trace.answer_ms != null && "组织回答 " + trace.answer_ms + " ms",
      example && (matches ? "与样本预期一致" : "与样本预期有差异")].filter(Boolean).join(" · "));
  evidenceDetails(step, rows, answer, mode);
}

function setResultState(title, description, action = null) {
  const content = [title && element("h3", title), description && element("p", description), action];
  $("result-state").replaceChildren(...content.filter(Boolean));
  $("result-state").hidden = false;
}

function tableActions(target, filters) {
  const actions = element("div", "", "report-actions");
  for (const query of ["最新一条记录", "最早一条记录", "全部记录", "记录总数"]) {
    actions.append(button(query, () => {
      const { domain, kind } = target();
      const { start, end, evidence, version } = filters();
      repeat({ query, domains: [domain], kind, timezone: zone, top_k: 12, start, end, evidence, version });
    }));
  }
  return actions;
}

function showFallback(body, result) {
  const reason = result.search_fallback;
  const title = fallbackReasons[reason] || "档案查询模型暂不可用";
  const method = result.mode === "hybrid" ? "关键词和向量检索" : modes.get(result.mode);
  const message = `本次先用${method}查找档案，请核对日期和状态条件。`;
  const retry = button("重试模型解析", () => repeat(body));
  setResultState(title, message, retry);
  if (demo || !["timeout", "busy", "warming"].includes(reason)) return;

  async function checkReady() {
    if (shown?.result !== result) return;
    try {
      const status = await sdk.status({ signal: AbortSignal.timeout(8000) });
      if (shown?.result !== result) return;
      if (["busy", "warming"].includes(status.intent_search)) {
        setTimeout(checkReady, 5000);
      } else if (status.intent_search === "ready") {
        setResultState("模型已就绪", message, retry);
      }
    } catch {
      // The manual retry remains available if the status request fails.
    }
  }
  setTimeout(checkReady, 3000);
}

function chooseSource({ phrase, sources }, plan, body) {
  const row = element("div", "", "report-actions");
  const picker = element("select");
  picker.setAttribute("aria-label", phrase + "的来源");
  picker.add(new Option("请选择来源", ""));
  sources.forEach(({ domain, kind, field }, index) => {
    const label = labelDomain(domain);
    const app = label === domain ? domain : label + " (" + domain + ")";
    picker.add(new Option([app, kind, field || "记录数"].join(" / "), index));
  });
  const run = button("继续统计", () => repeat({
    ...body, query: plan.topic, previous_query: undefined,
    report_sources: { ...plan.report_sources, [phrase]: sources[picker.value] }
  }));
  run.disabled = true;
  picker.onchange = () => { run.disabled = !picker.value; };
  row.append(picker, run);
  return row;
}

function resetHistory() {
  activeHistory?.abort();
  activeHistory = null;
  $("history-content").replaceChildren();
  $("history-content").hidden = true;
  $("history-toggle").setAttribute("aria-expanded", "false");
  $("history-toggle").textContent = "查看修订历史";
}

function clearDetail() {
  selected = null;
  resetHistory();
  $("inspector").hidden = true;
  $("scope-panel").hidden = !domains.size;
}

function attachment(ref) {
  if (!/^sha256:[0-9a-f]{64}$/u.test(ref?.blob_id || "")) return null;
  const path = (demo ? "/api/blobs/" : "/v1/blobs/") + encodeURIComponent(ref.blob_id);
  const details = element("details", "", "source attachment");
  const label = typeof ref.locator?.label === "string" ? ref.locator.label : "";
  const download = link("下载原件", path);
  download.download = "";
  const content = element("div");
  details.append(element("summary", label || "查看档案原件"), content, download);
  let loading = false;
  details.addEventListener("toggle", async () => {
    if (!details.open || loading || details.dataset.loaded) return;
    loading = true;
    content.textContent = "正在读取原件…";
    try {
      const response = await sdk.fetch(path, { headers: { Range: "bytes=0-32767" }, signal: AbortSignal.timeout(15_000) });
      if (!response.ok) throw new Error("Attachment unavailable");
      const size = Number(response.headers.get("Content-Length")) || Infinity;
      if (size <= 32768 && /^text\/(plain|markdown)(?:;|$)/iu.test(response.headers.get("Content-Type") || "")) {
        const excerpt = element("pre", await response.text(), "source-text");
        content.replaceChildren(excerpt);
        const total = Number(response.headers.get("Content-Range")?.split("/").at(-1));
        if (total > 32768) content.append(element("p", "已显示原件的前 32 KB。", "history-message"));
      } else {
        await response.body?.cancel();
        content.textContent = "下载原件可查看此文件格式。";
      }
      details.dataset.loaded = "true";
    } catch {
      content.textContent = "暂时无法读取原件，重新展开可重试。";
    } finally {
      loading = false;
    }
  });
  return details;
}

function renderDetail(row, item) {
  if (selected?.row.event_id !== row.event_id) {
    resetHistory();
    selected = { row, item };
    for (const entry of $("hits").querySelectorAll("button")) {
      entry.setAttribute("aria-pressed", String(entry === item));
    }

    const detail = $("record-detail");
    detail.replaceChildren(element("h3", recordName(row), "detail-title"));
    if (row.match_quote) {
      const proof = element("blockquote", "", "quote");
      proof.append(element("h3", "命中依据"), element("p", row.match_quote));
      detail.append(proof);
    }
    const lines = element("dl", "", "metadata");
    lines.append(...metadata([["档案库", labelDomain(row.domain)], ["事件日期", recordDate(row)],
      ["记录状态", stateLabel(row.data?.status)], ["来源", row.source_id], ["档案编号", row.entity_id],
      ["记录版本", row.revision != null ? "修订 " + row.revision + " / 档案 v" + row.archive_version : ""],
      ["计入合计", Number.isInteger(row.measure?.value) ? `${row.measure.value} ${shown?.result.structured?.unit || ""}` : ""]]));
    detail.append(lines);
    if (row.exercises?.length) {
      const list = element("ul");
      list.append(...row.exercises.map((exercise) => element("li", `${exercise.name}　${exercise.sets} 组`)));
      detail.append(element("h3", "完成的动作"), list);
    }
    if (row.summary && row.summary !== row.match_quote && row.summary !== recordName(row)) {
      const source = element("details", "", "source");
      source.append(element("summary", "查看原文摘要"), element("p", row.summary, "source-text"));
      detail.append(source);
    }
    for (const reference of row.evidence_refs || []) {
      const original = attachment(reference);
      if (original) detail.append(original);
    }

    $("history").hidden = !row.entity_id;
    $("scope-panel").hidden = true;
    $("inspector").hidden = false;
  }
}

function focusSection(id) {
  const item = $(id);
  item.focus({ preventScroll: true });
  item.scrollIntoView({ block: "start" });
}

function renderHits(result) {
  const list = $("hits");
  const entries = [];
  for (const row of result.results) {
    const item = button(recordName(row), () => {
      renderDetail(row, item);
      if (matchMedia("(max-width: 860px)").matches) focusSection("inspector");
    }, "record-button");
    const title = row.group_key == null ? recordName(row) : (row.group_label || row.group_key) + " · " + recordName(row);
    item.replaceChildren(element("strong", title, "record-title"), recordMeta(row));
    item.setAttribute("aria-pressed", "false");
    const line = element("li");
    line.append(item);
    entries.push(line);
  }
  list.replaceChildren(...entries);
  if (entries.length) renderDetail(result.results[0], entries[0].firstElementChild);
}

function conditionText(rule) {
  if (!rule || typeof rule !== "object") return "等于 " + String(rule);
  return Object.entries(rule).map(([op, value]) =>
    (operators.get(op) || op) + " " + (Array.isArray(value) ? value.join("、") : value)).join(" 且 ");
}

function renderReportPlan({ query, bindings, coverage, ungrouped, columns, dimension, comparison, ranking, benchmark, group_filter }) {
  const step = planStep("按" + dimension + "关联并汇总", rangeText(query) || "时间不限");
  function describe(name) {
    const metric = query.metrics[name];
    const binding = bindings[name];
    const source = metric.domain + "/" + metric.kind + "." + (metric.field || "记录数");
    const filters = Object.entries(metric.where).map(([key, rule]) => key + " " + conditionText(rule));
    const steps = metric.links.map(link => link.domain + "/" + link.kind + " [" + link.match.join("、") + "] → " + link.value);
    const stats = coverage[name];
    const counts = ["计入 " + stats.included + " 条", stats.filtered && "条件排除 " + stats.filtered + " 条",
      stats.excluded_groups && "未选分组 " + stats.excluded_groups + " 条", ungrouped[name] && "未归组 " + ungrouped[name] + " 条",
      stats.missing && "缺少数值 " + stats.missing + " 条"].filter(Boolean);
    return ["“" + binding.phrase + "” · " + matchLabels[binding.match] + " → " + source + "（表版本 " + binding.schema_version + "）",
      filters.length && "逐条筛选 " + filters.join(" 且 "),
      (binding.saved_route ? "已保存的关联 " : "按 ") + [metric.group_by, ...steps].join(" → "),
      ops[metric.op] + " · 分组筛选和排名前" + counts.join("，")].filter(Boolean).join("\n");
  }
  const entries = [["只看", query.include_groups.join("、")], ["排除", query.exclude_groups.join("、")]];
  for (const [name, column] of Object.entries(columns)) {
    const ratio = query.ratios[name];
    if (ratio) {
      entries.push([column.title, "分子 ÷ 分母 × " + ratio.factor],
        ["分子", describe(ratio.numerator)], ["分母", describe(ratio.denominator)]);
    } else {
      entries.push([column.title, describe(name)]);
    }
  }
  for (const [name, rule] of Object.entries(query.having)) {
    entries.push(["汇总后筛选", columns[name].title + " " + conditionText(rule) + " " + columns[name].unit]);
  }
  if (benchmark) {
    const method = query.relative.statistic === "median" ? "中位数" : "平均值";
    for (const [key, threshold] of Object.entries(benchmark.thresholds)) {
      entries.push([(benchmark.defaulted ? "默认" : "") + method,
        columns[key].title + " " + operators.get(query.relative.conditions[key]) + " " + threshold + columns[key].unit]);
    }
  }
  entries.push(["排除分组", filterSummary(group_filter)]);
  if (ranking) entries.push(["排名范围", columns[ranking.metric].title + (ranking.descending ? "从高到低" : "从低到高") +
    (ranking.limit ? "取前 " + ranking.limit + " 名" : "") + "，仅比较完整数据，同值并列"]);
  if (comparison) entries.push([comparison.mode + "变化率", "基期 " + rangeText(comparison) + "\n（本期值 − 基期值）÷ 基期值的绝对值 × 100%"]);
  const fields = element("dl", "", "metadata");
  fields.append(...metadata(entries));
  step.append(fields);
}

function renderReport(answer, taskCount) {
  const { groups, columns, ranking, query, comparison } = answer;
  const box = $("report-answer");
  box.hidden = false;
  const rank = ranking && columns[ranking.metric].title + (ranking.descending ? "从高到低" : "从低到高") +
    (ranking.limit ? " · 前 " + ranking.limit + " 名" : "");
  const count = groups.length < answer.matched_groups ? "，显示 " + groups.length + " 组" : "";
  const range = rangeText(query) || "全部日期";
  box.append(element("p", [range, rank, "共 " + answer.matched_groups + " 组" + count].filter(Boolean).join(" · "), "context"));
  if (answer.interpretation?.length) {
    const meanings = answer.interpretation.map(({ quote, metric }) => "“" + quote + "” → " + metric);
    box.append(element("p", "语义解析 · " + meanings.join("，"), "context"));
  } else if (answer.model_assisted) {
    const inferred = Object.entries(answer.bindings).filter(([, binding]) => binding.match.startsWith("model"));
    const sources = inferred.map(([name, binding]) => {
      const metric = query.metrics[name];
      return "“" + binding.phrase + "” → " + metric.domain + "/" + metric.kind + "." + metric.field;
    });
    box.append(element("p", "模型匹配字段 · " + [...new Set(sources)].join("，"), "context"));
  }
  if (answer.benchmark) {
    const { population, thresholds, defaulted } = answer.benchmark;
    const median = query.relative.statistic === "median";
    const method = median ? "中位数" : "平均值";
    const alternate = median ? "均值" : "中位数";
    const conditions = Object.entries(thresholds).map(([key, threshold]) =>
      columns[key].title + " " + operators.get(query.relative.conditions[key]) + " " + threshold + columns[key].unit);
    const scope = "同期 " + population + " 个数据完整的" + answer.dimension;
    const note = population < 2 ? scope + "，至少需要 2 个才能比较。" :
      scope + "，" + (defaulted ? "默认" : "") + "按" + method + "筛选，需同时满足 " + conditions.join("、");
    box.append(element("p", note, "context"));
    if (population >= 2) {
      const plan = shown.result.search_plan;
      box.append(button("改用" + alternate, () => repeat({
        ...shown.body, version: query.version, query: "改用" + alternate,
        previous_query: plan.topic, report_sources: plan.report_sources
      })));
    }
  }
  const filtered = filterSummary(answer.group_filter);
  if (filtered) box.append(element("p", filtered, "context"));
  if (ranking?.incomplete) box.append(element("p", ranking.incomplete + " 组缺少完整的排名指标，未参与排名。", "context"));
  if (ranking?.limit && answer.matched_groups > ranking.limit) box.append(element("p", "末位并列的分组一并计入。", "context"));
  if (comparison) box.append(element("p", comparison.mode + "基期 · " + rangeText(comparison), "context"));
  const labels = groups.map(group => group.label || String(group.key));
  groups.forEach((group, index) => {
    const line = element("div", "", "answer-group");
    const label = labels[index];
    const suffix = labels.indexOf(label) !== labels.lastIndexOf(label) ? " · " + sdk.jsonCodec.stringify(group.key) : "";
    line.append(element("h3", label + suffix));
    for (const [name, column] of Object.entries(columns)) {
      const cell = group.metrics[name];
      const { value, previous, change_percent: change } = cell;
      const metric = element("span", column.title);
      metric.append(element("strong", value == null ? "—" : String(value) + " " + column.unit));
      const ratio = query.ratios[name];
      const reason = metricReason(cell);
      if (reason) metric.append(element("small", reason, "incomplete"));
      if (ratio && value != null) {
        const amount = cell.numerator + answer.bindings[ratio.numerator].unit;
        const divisor = cell.denominator + answer.bindings[ratio.denominator].unit;
        metric.append(amount + " ÷ " + divisor + (ratio.factor === 1 ? "" : " × " + ratio.factor));
      } else if (!ratio && cell.count) {
        metric.append("计入 " + cell.count + " 条");
      }
      if (comparison) {
        const delta = change == null ? changeReasons[cell.change_reason] : (change > 0 ? "+" : "") + change + "%";
        metric.append(element("small", "基期 " + (previous ?? "—") + " · " + delta));
      }
      line.append(metric);
    }
    box.append(line);
  });
  for (const [period, counts] of [["本期", answer.issues], ["基期", comparison?.issues || {}]]) {
    const omitted = Object.entries(counts).map(([kind, n]) => issues[kind] + " " + n + " 条");
    if (omitted.length) box.append(element("p", period + "未归组 · " + omitted.join("，") + "。这些记录未计入统计。", "context"));
  }
  if (openAnswer) box.append(button("查看全部分组与明细", () => openAnswer(answer)));
  if (openAnswer && (filtered || answer.benchmark)) box.append(button("核对筛选前的分组", () => openAnswer({
    ...answer, query: { ...query, having: {}, relative: undefined }
  }, "筛选前的分组与明细")));
  if (openAnswer && comparison) box.append(button("查看基期明细", () => openAnswer({
    ...answer, query: { ...query, start: comparison.start, end: comparison.end, having: {}, relative: undefined }
  }, "基期分组与明细")));
  box.append(element("p", "可以追问“那上个月呢？”或“只看前三名”。", "context"));
  if (taskCount) box.append(element("h3", "关联任务 · 显示 " + taskCount + " 条"));
}

async function runSearch(body) {
  if (!ready || activeSearch) return;
  lastRequest = body;
  shown = null;
  snapshot = body.version ?? null;
  updateFilters();
  clearDetail();
  $("starter").hidden = true;
  $("show-examples").hidden = !demo && !hasTableSearch;
  $("results").hidden = false;
  $("results").setAttribute("aria-busy", "true");
  $("form-error").hidden = true;
  $("plan").hidden = true;
  $("plan-fields").replaceChildren();
  $("result-state").hidden = true;
  $("report-answer").hidden = true;
  $("report-answer").replaceChildren();
  $("hits").replaceChildren();
  $("result-context").textContent = body.query;
  $("run-status").textContent = "正在检索档案…";

  const current = { controller: new AbortController(), reason: "" };
  activeSearch = current;
  toggleControls();
  const started = performance.now();
  const tick = () => { $("elapsed").textContent = ((performance.now() - started) / 1000).toFixed(1) + " 秒"; };
  tick();
  const interval = setInterval(tick, 250);
  const deadline = setTimeout(() => {
    current.reason = "timeout";
    current.controller.abort();
  }, 95_000);

  try {
    const signal = current.controller.signal;
    const request = { ...body, include_trace: true };
    const result = await (demo ? sdk.json("/api/search", { method: "POST", body: request, signal }) : sdk.search(request, { signal }));
    if (!Array.isArray(result?.results)) throw new Error("检索服务返回的数据不完整。");
    shown = { body, result };
    const answer = result.structured;
    $("run-status").textContent = result.answer || (result.count ? "找到了相关记录。" : "没有找到匹配的记录。");
    renderPlan(body, result);
    renderHits(result);
    if (answer?.operation === "report") {
      $("result-context").textContent = result.search_plan.topic;
      renderReport(answer, result.results.length);
    } else if (answer?.reason === "report") {
      if (answer.clarification) {
        setResultState("确认指标来源", "", chooseSource(answer.clarification, result.search_plan, body));
      } else if (openAnswer) {
        setResultState("", "", button("配置跨表统计", () => $("open-report").click()));
      }
    } else if (answer?.reason === "uncertain_conditions") {
      const [target] = result.search_plan.table_choices;
      const actions = tableActions(() => target, () => ({ ...body, version: result.archive_version || undefined }));
      setResultState(`${labelDomain(target.domain)} / ${target.kind}`,
        "也可以只按手动筛选条件查询这张表。", actions);
    } else if (answer?.reason === "ambiguous_table") {
      const choices = element("div", "", "report-actions");
      for (const { domain, kind } of result.search_plan.table_choices) {
        choices.append(button(labelDomain(domain) + " / " + kind, () => repeat({
          ...body, domains: [domain], kind, version: result.archive_version || undefined
        })));
      }
      setResultState("", "选择后将按同一档案快照查询。", choices);
    } else if (answer?.operation === "unresolved") {
      const action = result.mode === "report" ? button("重试统计", () => repeat(body)) :
        button("用关键词查原始档案", () => repeat({ ...body, lexical_only: true }));
      setResultState("", "", action);
    } else if (result.search_fallback) {
      showFallback(body, result);
    } else if (answer?.unverified_records) {
      setResultState(`有 ${answer.unverified_records} 条档案缺少筛选依据`,
        result.results.length ? "下方是已经核实的记录。" : "暂时无法确认是否有匹配记录。");
    } else if (!result.results.length && !["count", "days"].includes(answer?.operation)) {
      const filtered = body.domains || body.start || body.end || body.evidence || body.version || body.lexical_only;
      setResultState("", "可以调整查询措辞、档案库或事件日期。",
        filtered ? button("清空筛选并重查", () => repeat({ query: body.query, timezone: zone, top_k: 12 })) : null);
    } else if (answer?.matched_records > result.count) {
      setResultState("", `共 ${answer.matched_records} 条依据，下方显示 ${result.count} 条。`);
    }
  } catch (error) {
    const retry = () => button("重试检索", () => repeat(body));
    if (current.reason === "stopped") {
      $("run-status").textContent = "已停止等待";
      setResultState("已结束本次等待", "可以修改问题后再检索。", retry());
    } else if (current.reason === "timeout") {
      $("run-status").textContent = "检索响应超时";
      setResultState("服务还未返回结果", "可以重试，也可以在筛选条件中选择关键词检索。", retry());
    } else if (error.status === 401) {
      ready = false;
      $("environment").textContent = "需要登录";
      $("environment").removeAttribute("data-ready");
      $("run-status").textContent = "登录已过期";
      setResultState("请重新登录", "登录后可继续访问你的档案。", link("去系统管理登录", "/"));
    } else {
      $("run-status").textContent = "检索失败";
      const detail = error.status === 403 ? "当前账号无法检索所选范围。"
        : error.status === 422 ? "请检查查询和日期条件。" : "档案服务暂时无法完成检索。";
      setResultState(detail, "可保留本次问题并重试。", retry());
    }
  } finally {
    clearInterval(interval);
    clearTimeout(deadline);
    tick();
    activeSearch = null;
    $("results").setAttribute("aria-busy", "false");
    toggleControls();
    if (current.reason === "stopped") $("query").focus();
  }
}

function repeat(body) {
  if (!ready || activeSearch) return;
  restoreInputs(body);
  runSearch(body);
  focusSection("results-heading");
}

function replay(version) {
  if (!lastRequest || activeSearch) return;
  const { version: _oldVersion, ...body } = shown?.body || lastRequest;
  repeat(version == null ? body : { ...body, version });
}

async function toggleHistory() {
  if (!selected) return;
  if (!$("history-content").hidden) {
    resetHistory();
    return;
  }
  $("history-content").hidden = false;
  $("history-toggle").setAttribute("aria-expanded", "true");
  $("history-toggle").textContent = "收起修订历史";
  const loading = element("p", "正在读取修订历史…", "history-message");
  loading.setAttribute("role", "status");
  $("history-content").replaceChildren(loading);
  const target = selected.row;
  const controller = new AbortController();
  activeHistory = controller;
  const timeout = setTimeout(() => controller.abort(), 15_000);
  try {
    const { signal } = controller;
    const path = "/api/history/" + encodeURIComponent(target.entity_id);
    const result = await (demo ? sdk.json(path, { signal }) : sdk.records.history(target.entity_id, { signal }));
    if (activeHistory !== controller) return;
    if (!Array.isArray(result?.revisions) || !result.revisions.length) {
      $("history-content").replaceChildren(element("p", "没有可读取的修订记录。", "history-message"));
      return;
    }
    const list = element("ol", "", "history-list");
    for (const revision of [...result.revisions].sort((a, b) => b.revision - a.revision)) {
      const item = element("li", "", "history-item");
      const current = revision.event_id === target.event_id;
      if (current) item.dataset.current = "";
      item.append(element("h3", "修订 " + revision.revision + " / v" + revision.archive_version));
      if (current) item.append(element("p", "本次查询命中"));
      const meta = [recordDate(revision), revision.is_tombstone ? "已删除" : stateLabel(revision.data?.status)];
      item.append(element("p", meta.filter(Boolean).join(" / ")));
      if (revision.summary) item.append(element("p", revision.summary));
      if (revision.archive_version !== shown?.result.archive_version) {
        item.append(button("按 v" + revision.archive_version + " 重查", () => replay(revision.archive_version), "text-button"));
      }
      list.append(item);
    }
    $("history-content").replaceChildren(list);
  } catch {
    if (activeHistory !== controller) return;
    $("history-content").replaceChildren(element("p", "暂时无法读取修订历史。", "history-message"),
      button("重试读取", () => { resetHistory(); toggleHistory(); }, "text-button"));
  } finally {
    clearTimeout(timeout);
    if (activeHistory === controller) activeHistory = null;
  }
}

function showScopes(names, records = []) {
  const counts = new Map();
  for (const row of records) counts.set(row.domain, (counts.get(row.domain) || 0) + 1);
  for (const domain of names) {
    const label = demo ? demoNames.get(domain) || domain : domain;
    domains.set(domain, label);
    $("scope").append(new Option(label, domain));
    const select = button(label, () => {
      if (!ready || activeSearch) return;
      $("scope").value = domain;
      $("scope").dispatchEvent(new Event("change", { bubbles: true }));
      $("query").focus();
    }, "scope-item");
    select.value = domain;
    select.setAttribute("aria-pressed", "false");
    if (counts.has(domain)) select.append(element("small", counts.get(domain) + " 条"));
    const item = element("li");
    item.append(select);
    $("scope-list").append(item);
  }
  $("scope-panel").hidden = !domains.size;
  $("scope-total").textContent = records.length ? records.length + " 条样本" : domains.size + " 个档案库";
}

function showExamples(fixture) {
  const featured = ["查正式规定", "带专名问排期", "正式材料缺失"];
  const examples = [...featured.map((title) => presets.find((item) => item.title === title)).filter(Boolean),
    ...presets.filter((item) => !featured.includes(item.title))];
  const items = examples.map((example) => {
    const choice = button("", () => {
      repeat({ query: example.query, domains: [example.domain], timezone: zone, top_k: 12 });
    }, "example");
    choice.append(element("strong", example.title), element("span", example.query));
    const line = element("li");
    line.append(choice);
    return line;
  });
  const primary = element("ul", "", "examples");
  primary.append(...items.slice(0, featured.length));
  $("starter-heading").textContent = "从示例开始";
  $("starter-content").replaceChildren(primary);
  if (items.length > featured.length) {
    const more = element("details");
    more.append(element("summary", "更多示例（" + (items.length - featured.length) + "）"));
    const others = element("ul", "", "examples");
    others.append(...items.slice(featured.length));
    more.append(others);
    $("starter-content").append(more);
  }
  for (const row of fixture.records) {
    const line = element("li");
    line.append(element("p", row.summary, "source-text"), recordMeta(row));
    $("sample-list").append(line);
  }
}

function showTableSearch(tables) {
  const starter = $("starter-content");
  hasTableSearch = tables.some(table => table.search_label);
  $("show-examples").textContent = "按表查询";
  const picker = element("select");
  picker.setAttribute("aria-label", "选择记录表");
  const actions = tableActions(() => tables[picker.value], () => ({
    start: $("date-from").value || undefined, end: $("date-to").value || undefined,
    evidence: $("evidence").value || undefined, version: snapshot ?? undefined,
  }));
  function refresh() {
    picker.replaceChildren();
    tables.forEach(({ domain, search_label }, index) => {
      if (search_label && (!$("scope").value || domain === $("scope").value)) {
        picker.add(new Option(labelDomain(domain) + " / " + search_label, index));
      }
    });
    const label = tables[picker.value]?.search_label;
    $("query").placeholder = label ? `例如：这个月有几次${label}？` : "输入想查的事情、时间或记录编号";
    $("starter-heading").textContent = label ? "按表查询" : domains.size ? "开始检索" : "档案库为空";
    if (label) starter.replaceChildren(picker, actions);
    else starter.textContent = domains.size ? "输入事项、文档名称或编号。" : "接入档案后，这里可以按时间、状态和正文检索。";
  }
  $("scope").addEventListener("change", refresh);
  picker.addEventListener("change", () => {
    $("query").placeholder = `例如：这个月有几次${tables[picker.value].search_label}？`;
  });
  refresh();
}

async function boot() {
  $("admin-link").hidden = demo;
  try {
    if (demo) {
      const fixture = await sdk.json("/api/fixture", { signal: AbortSignal.timeout(12_000) });
      presets = fixture.presets;
      showScopes([...new Set(fixture.records.map((row) => row.domain))], fixture.records);
      showExamples(fixture);
      $("fixture-clock").textContent = "样本时间 " + fixture.clock.slice(0, 10) + "（北京时间）";
      $("fixture-clock").hidden = false;
      $("view-samples").hidden = false;
      $("environment").textContent = "本机样本";
    } else {
      const me = await sdk.json("/v1/auth/me", { signal: AbortSignal.timeout(12_000) });
      sdk.setAdminSession(me);
      const catalog = await sdk.schemas({}, { signal: AbortSignal.timeout(12_000) });
      showScopes(catalog.domains || []);
      openAnswer = enableReports(catalog.tables || [], { sdk, zone, version: () => snapshot, element, button, metadata, recordName, recordMeta });
      showTableSearch(catalog.tables || []);
      $("environment").textContent = "已登录";
    }
    ready = true;
    $("environment").dataset.ready = "";
    toggleControls();
  } catch (error) {
    const auth = error.status === 401 || error.status === 403;
    $("environment").textContent = auth ? "需要登录" : "连接失败";
    $("starter-heading").textContent = auth ? "登录后检索档案" : "无法连接档案库";
    $("starter-content").replaceChildren(auth ? link("打开系统管理", "/")
      : button("重新连接", () => { $("starter-content").textContent = "正在连接…"; boot(); }));
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!ready || activeSearch) return;
  try {
    runSearch(readInputs());
  } catch (error) {
    $("form-error").textContent = error.message;
    $("form-error").hidden = false;
  }
});
form.addEventListener("change", updateFilters);
document.addEventListener("click", (event) => {
  if ($("filters").open && !$("filters").contains(event.target)) $("filters").open = false;
});
$("filters").addEventListener("keydown", (event) => {
  if (event.key === "Escape" && $("filters").open) {
    $("filters").open = false;
    $("filters").querySelector("summary").focus();
  }
});
$("query").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
$("stop").addEventListener("click", () => {
  if (!activeSearch) return;
  activeSearch.reason = "stopped";
  activeSearch.controller.abort();
});
$("latest").addEventListener("click", () => replay(null));
$("show-examples").addEventListener("click", () => {
  if (!demo) $("scope").dispatchEvent(new Event("change"));
  $("starter").hidden = false;
  $("show-examples").hidden = true;
  focusSection("starter-heading");
});
$("history-toggle").addEventListener("click", toggleHistory);
$("back-results").addEventListener("click", () => focusSection("results-heading"));
$("view-samples").addEventListener("click", () => $("samples").showModal());
$("close-samples").addEventListener("click", () => $("samples").close());
boot();
