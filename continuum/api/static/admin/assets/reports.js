const $ = id => document.getElementById(id);
export const ops = { count: "计数", sum: "合计", avg: "平均", min: "最小", max: "最大" };
export const issues = { missing_key: "缺少关联值", unmatched: "无匹配", ambiguous: "匹配多个对象" };
const scalar = ["string", "integer", "boolean"];
const comparisons = { eq: "等于", ne: "不等于", contains: "包含", gt: "大于", gte: "至少", lt: "小于", lte: "至多" };
const tableName = table => table.domain + " / " + table.kind;

export function metricReason({ reason, missing, value }) {
  if (missing) return (value == null ? "无法计算" : "仅含已知数值") + "，缺 " + missing + " 条";
  return { no_data: "无匹配记录", no_numerator: "缺少分子", no_denominator: "缺少分母",
    zero_denominator: "分母为零" }[reason] || "";
}

export function filterSummary({ incomplete, rejected }) {
  return [incomplete && incomplete + " 组数据不完整，无法判断筛选条件",
    rejected && rejected + " 组未达到筛选条件"].filter(Boolean).join("。");
}

function fields(table, types = scalar) {
  return Object.entries(table.definition.data_schema.properties).flatMap(([name, spec]) => {
    const usable = [spec?.type].flat().some(type => types.includes(type));
    return usable && name !== "$id" ? [[name, spec.title || name]] : [];
  });
}

function keyOptions(table) {
  return [new Option("记录 ID", "$id"), ...fields(table).map(([name, title]) => new Option(title, name))];
}

function selectValue(control, value) {
  control.value = value;
  if (control.selectedIndex < 0) throw new Error("方案中的表或字段已不可用，请重新配置。");
}

export function enableReports(tables, { sdk, zone, version, element, button, metadata, recordName, recordMeta }) {
  if (!tables.length) return;
  const dialog = $("report");
  const report = $("report-form");
  const list = $("metric-list");
  const entity = $("entity-table");
  const label = $("entity-label");
  const status = $("report-status");
  const output = $("report-result");
  const save = $("save-report");
  let request;
  let definition;

  function reset() {
    request?.abort();
    definition = null;
    save.hidden = true;
    status.textContent = "";
    $("library-status").textContent = "";
    output.replaceChildren();
  }

  function select(parent, title, name) {
    const wrapper = element("label", title);
    const control = element("select");
    control.name = name;
    wrapper.append(control);
    parent.append(wrapper);
    return control;
  }

  function tableOptions(control, initial) {
    tables.forEach((table, index) => control.add(new Option(tableName(table), index)));
    if (initial) selectValue(control, tables.findIndex(t => t.domain === initial.domain && t.kind === initial.kind));
  }

  function matchFields(container, table, selected = ["$id"]) {
    const options = [["$id", "记录 ID"], ...fields(table, [...scalar, "array"])];
    if (selected.some(key => !options.some(([name]) => name === key))) throw new Error("方案中的匹配字段已不可用。");
    container.replaceChildren(element("legend", "匹配任一字段"));
    for (const [name, title] of options) {
      const item = element("label");
      const input = element("input");
      input.type = "checkbox";
      input.value = name;
      input.checked = selected.includes(name);
      item.append(input, title);
      container.append(item);
    }
  }

  function addStep(path, initial) {
    const step = element("div", "", "link-step");
    const via = select(step, "中间表", "via");
    const forward = select(step, "传给下一表的字段", "forward");
    const matches = element("fieldset", "", "matches");
    tableOptions(via, initial);
    function configure(link) {
      const table = tables[via.value];
      forward.replaceChildren(...keyOptions(table));
      if (link) selectValue(forward, link.value);
      matchFields(matches, table, link?.match);
    }
    via.onchange = () => configure();
    configure(initial);
    step.append(button("移除此步", () => { step.remove(); reset(); }), matches);
    path.append(step);
  }

  function setDestination(row, link) {
    const section = row.querySelector(".relation");
    section.hidden = !entity.value;
    if (!section.hidden) matchFields(section.querySelector(".destination"), tables[entity.value], link?.match);
  }

  function changeEntity() {
    label.parentElement.hidden = !entity.value;
    if (!entity.value) return;
    const table = tables[entity.value];
    label.replaceChildren(...keyOptions(table));
    const preferred = fields(table).find(([name]) => name === "name" || name === "title");
    if (preferred) label.value = preferred[0];
  }

  function addFilter(container, table, field, op, value) {
    const line = element("div", "", "metric-filter");
    const property = select(line, "筛选字段", "property");
    const compare = select(line, "条件", "compare");
    const wrapper = element("label", "取值");
    const properties = table.definition.data_schema.properties;
    for (const [key, title] of fields(table, [...scalar, "number"])) property.add(new Option(title, key));
    if (field) selectValue(property, field);
    function configure() {
      const spec = properties[property.value];
      const type = [spec.type].flat().find(t => t !== "null");
      const numeric = type === "number" || type === "integer";
      const alternatives = type === "boolean" ? [true, false] : spec.enum?.filter(v => v != null);
      const input = element(alternatives ? "select" : "input");
      input.name = "criterion";
      input.required = true;
      input.dataset.type = type;
      if (alternatives) {
        for (const v of alternatives) input.add(new Option(String(v), String(v)));
      } else if (numeric) {
        input.type = "number";
        input.step = type === "integer" ? "1" : "any";
      }
      const extra = numeric ? ["gt", "gte", "lt", "lte"] : type === "string" ? ["contains"] : [];
      compare.replaceChildren(...["eq", "ne", ...extra].map(key => new Option(comparisons[key], key)));
      wrapper.replaceChildren("取值", input);
    }
    property.onchange = configure;
    configure();
    if (op) {
      selectValue(compare, op);
      wrapper.lastChild.value = String(value);
    }
    line.append(wrapper, button("删除条件", () => { line.remove(); reset(); }, "text-button"));
    container.append(line);
  }

  function metricRow(initial) {
    const row = element("fieldset", "", "metric-row");
    const source = select(row, "数据表", "source");
    const op = select(row, "计算方式", "op");
    const field = select(row, "指标字段", "field");
    const group = select(row, "分组字段", "group");
    const filters = element("div", "", "metric-filters");
    const filter = button("添加条件", () => { addFilter(filters, tables[source.value]); reset(); }, "text-button");
    tableOptions(source, initial);
    if (!initial) source.selectedIndex = Math.max(0, tables.findIndex(t => t.domain === $("scope").value));

    function changeSource() {
      const table = tables[source.value];
      const numeric = fields(table, ["integer", "number"]);
      filters.replaceChildren();
      filter.hidden = !numeric.length && !fields(table).length;
      field.replaceChildren(...numeric.map(([name, title]) => new Option(title, name)));
      group.replaceChildren(new Option("不分组", ""), ...keyOptions(table));
      const previous = op.value;
      op.replaceChildren();
      for (const [key, title] of Object.entries(ops)) {
        if (key === "count" || field.length) op.add(new Option(title, key));
      }
      if (previous && field.length) op.value = previous;
      field.disabled = op.value === "count";
    }
    source.onchange = changeSource;
    op.onchange = () => { field.disabled = op.value === "count"; };
    changeSource();
    if (initial) {
      selectValue(op, initial.op);
      field.disabled = op.value === "count";
      if (!field.disabled) selectValue(field, initial.field);
      selectValue(group, initial.group_by || "");
      for (const [key, condition] of Object.entries(initial.where || {})) {
        for (const [test, value] of Object.entries(condition)) addFilter(filters, tables[source.value], key, test, value);
      }
    }
    const section = element("div", "", "relation");
    const path = element("div", "", "link-path");
    const destination = element("fieldset", "", "matches destination");
    section.append(path, button("添加中间表", () => { addStep(path); reset(); }, "text-button"), destination);
    row.append(filter, button("移除", () => {
      if (list.childElementCount > 1) { row.remove(); reset(); }
      else status.textContent = "至少保留一个指标。";
    }), filters, section);
    for (const step of initial?.links?.slice(0, -1) || []) addStep(path, step);
    setDestination(row, initial?.links?.at(-1));
    return row;
  }

  function readLinks(row) {
    if (!entity.value) return [];
    return Array.from(row.querySelectorAll(".matches"), container => {
      const step = container.closest(".link-step");
      const { domain, kind } = tables[step ? step.querySelector("[name=via]").value : entity.value];
      const match = Array.from(container.querySelectorAll("input:checked"), input => input.value);
      if (!match.length) throw new Error("请为 " + domain + " / " + kind + " 选择匹配字段。");
      return { domain, kind, match, value: step ? step.querySelector("[name=forward]").value : "$id" };
    });
  }

  function readMetrics() {
    const metrics = {};
    const titles = {};
    for (const [index, row] of Array.from(list.children).entries()) {
      const { source, op, field, group } = row.elements;
      const table = tables[source.value];
      const key = "m" + index;
      const where = Object.create(null);
      const conditions = [];
      for (const line of row.querySelectorAll(".metric-filter")) {
        const property = line.querySelector("[name=property]").value;
        const test = line.querySelector("[name=compare]").value;
        const input = line.querySelector("[name=criterion]");
        let value = input.value;
        if (input.dataset.type === "boolean") value = value === "true";
        if (["number", "integer"].includes(input.dataset.type)) {
          value = /^-?\d+$/.test(value) ? BigInt(value) : Number(value);
          if (Number.isSafeInteger(Number(value))) value = Number(value);
        }
        const predicate = where[property] ??= {};
        if (test in predicate) throw new Error("请合并重复的筛选条件。");
        predicate[test] = value;
        conditions.push(property + comparisons[test] + value);
      }
      metrics[key] = { domain: table.domain, kind: table.kind, op: op.value, where, field: field.disabled ? null : field.value,
        group_by: group.value || null, links: readLinks(row) };
      const unit = table.definition.search_fields?.[field.value]?.sum_unit;
      const measure = field.disabled ? "" : field.selectedOptions[0].text + (unit ? " (" + unit + ")" : "");
      titles[key] = [tableName(table), measure + ops[op.value], ...conditions].join(" · ");
    }
    const grouped = Object.values(metrics).filter(m => m.group_by).length;
    if ((entity.value || grouped) && grouped !== list.childElementCount) {
      throw new Error("请为每个指标选择对应的分组字段。");
    }
    return { metrics, titles };
  }

  tableOptions(entity);
  entity.onchange = () => {
    changeEntity();
    for (const row of list.children) setDestination(row);
  };
  $("open-report").hidden = false;
  $("open-report").onclick = () => {
    reset();
    report.elements.start.value = $("date-from").value;
    report.elements.end.value = $("date-to").value;
    if (!list.children.length) list.append(metricRow());
    dialog.showModal();
  };
  $("add-metric").onclick = () => { reset(); list.append(metricRow()); };
  $("close-report").onclick = () => dialog.close();
  dialog.onclose = () => {
    reset();
    report.hidden = false;
    $("report-library").hidden = !saved.size;
    $("report-heading").textContent = "跨表统计";
  };
  report.oninput = reset;

  function showDetails(query, selector, title, overview, titles, signal) {
    const heading = element("div", "", "report-actions");
    const items = element("ul", "", "record-list");
    const more = button("加载更多", load);
    const back = button("返回汇总", () => { output.replaceChildren(overview); output.focus(); });
    heading.append(back, element("strong", title + " · 来源明细"));
    output.replaceChildren(heading, items, more);
    output.focus();
    let before;

    async function load() {
      more.disabled = true;
      more.textContent = "正在读取…";
      try {
        const result = await sdk.records.aggregate({ ...query, details: { ...selector, before } }, { signal });
        if (signal.aborted || !items.isConnected) return;
        for (const row of result.records) {
          const item = element("li");
          const data = element("details");
          const summary = element("summary", recordName(row));
          const info = element("dl", "", "metadata");
          info.append(...metadata([["表", row.kind], ["记录编号", row.entity_id],
            ...Object.entries(row.data).map(([k, v]) => [k, typeof v === "object" ? sdk.jsonCodec.stringify(v) : v])]));
          for (const name of row.metrics) {
            const metric = query.metrics[name];
            const path = row.links?.[name] || [];
            const steps = path.map((step, i) => {
              const forward = metric.links[i].value;
              return tableName(step) + " [" + step.matched_by + "] " + step.entity_id +
                (forward === "$id" ? "" : " (" + forward + " = " + (step.value ?? "缺失") + ")");
            });
            const failed = metric.links[path.length];
            if (failed) steps.push(tableName(failed) + " · " + issues[selector.issue]);
            const ratio = Object.entries(query.ratios || {}).find(([, r]) => r.numerator === name || r.denominator === name);
            const title = ratio ? titles[ratio[0]] + (ratio[1].numerator === name ? " · 分子" : " · 分母") : titles[name];
            const skipped = row.missing_metrics?.includes(name) ? " · 缺少有效数值，未计入" : "";
            info.append(...metadata([["指标", title + skipped], ["关联路径", steps.join(" → ")]]));
          }
          data.append(summary, info);
          item.append(recordMeta(row), data);
          items.append(item);
        }
        if (!items.children.length) items.append(element("li", "该快照下没有可见明细。"));
        before = result.next_cursor;
        more.hidden = !before;
        more.textContent = "加载更多";
      } catch (error) {
        if (!signal.aborted) more.textContent = "读取失败，点击重试";
      } finally {
        more.disabled = false;
      }
    }
    load();
  }

  function showResults(query, result, titles, signal, dimension) {
    const overview = element("div");
    const summary = filterSummary(result.group_filter);
    if (summary) overview.append(element("p", summary, "context"));
    const open = (selector, title) => showDetails(query, selector, title, overview, titles, signal);
    const problems = element("div", "", "report-issues");
    for (const [issue, count] of Object.entries(result.issues)) {
      const title = issues[issue] + " " + count + " 条";
      problems.append(button(title, () => open({ issue }, title), "text-button"));
    }
    if (problems.children.length) {
      problems.prepend(element("strong", "待核对"));
      overview.append(problems);
    }

    const table = element("table");
    const head = table.createTHead().insertRow();
    const body = table.createTBody();
    head.append(element("th", dimension || (entity.value ? entity.selectedOptions[0].text : "分组")));
    const names = Object.keys(titles);
    for (const name of names) {
      const column = element("th");
      column.append(button(titles[name], () => {
        const descending = column.getAttribute("aria-sort") !== "descending";
        for (const child of head.children) child.removeAttribute("aria-sort");
        column.setAttribute("aria-sort", descending ? "descending" : "ascending");
        result.groups.sort((left, right) => {
          const a = left.metrics[name].value;
          const b = right.metrics[name].value;
          if (a == null || b == null) return Number(a == null) - Number(b == null);
          return (Number(a > b) - Number(a < b)) * (descending ? -1 : 1);
        });
        draw();
      }, "sort-metric"));
      head.append(column);
    }
    const duplicates = new Set();
    const seen = new Set();
    const display = group => group.label || String(group.key ?? "全部");
    for (const group of result.groups) {
      if (seen.has(display(group))) duplicates.add(display(group));
      seen.add(display(group));
    }
    function draw() {
      body.replaceChildren();
      for (const group of result.groups) {
        const line = body.insertRow();
        let title = display(group);
        if (duplicates.has(title)) title += " · " + sdk.jsonCodec.stringify(group.key);
        const view = button(title, () => open({ key: group.key }, title), "text-button");
        view.title = "查看来源明细" + (group.label ? " · " + group.key : "");
        line.insertCell().append(view);
        for (const name of names) {
          const data = group.metrics[name];
          const { value, missing, count } = data;
          const cell = line.insertCell();
          const metric = query.metrics[name];
          if (value != null && ["min", "max"].includes(metric?.op)) {
            const view = button(String(value), () => {
              const where = { ...metric.where, [metric.field]: { ...metric.where[metric.field], eq: value } };
              const source = { ...query, metrics: { [name]: { ...metric, where } }, ratios: {}, having: {}, relative: undefined };
              showDetails(source, { key: group.key }, title + " · " + titles[name] + " " + value, overview, titles, signal);
            }, "text-button");
            view.title = "查看所有达到该值的记录";
            cell.append(view);
          } else {
            cell.textContent = value ?? "—";
          }
          const reason = metricReason(data);
          if (missing || (reason && query.ratios?.[name])) cell.append("（" + reason + "）");
          cell.title = reason || (metric ? "参与计算 " + count + " 条" : data.numerator + " ÷ " +
            data.denominator + " × " + query.ratios[name].factor);
        }
      }
    }
    draw();
    if (result.groups.length) overview.append(table);
    else overview.append(element("p", "当前范围内没有可汇总的记录。", "context"));
    output.replaceChildren(overview);
    status.textContent = "快照 v" + result.archive_version + " · " + result.groups.length + " 组";
    output.scrollIntoView({ block: "nearest" });
  }

  report.onsubmit = async event => {
    event.preventDefault();
    reset();
    const { start, end } = report.elements;
    if (start.value && end.value && start.value > end.value) {
      status.textContent = "请检查起止日期。";
      return;
    }
    request = new AbortController();
    const { signal } = request;
    status.textContent = "计算中…";
    try {
      const { metrics, titles } = readMetrics();
      const settings = { metrics, entity_label: entity.value ? label.value : null };
      const query = { ...settings, timezone: zone, version: version(), start: start.value || null, end: end.value || null };
      const result = await sdk.records.aggregate(query, { signal });
      if (signal.aborted) return;
      query.version = result.archive_version;
      showResults(query, result, titles, signal);
      definition = settings;
      save.hidden = false;
    } catch (error) {
      if (!signal.aborted) status.textContent = error.message;
    }
  };

  // Persist only the grouping and metrics. Dates, permissions and the archive version belong to each run.
  const picker = $("saved-report");
  const remove = $("delete-report");
  const title = save.elements.namedItem("title");
  const notice = $("library-status");
  const prefix = "report:";
  const saved = new Map();
  function refreshPicker(key) {
    picker.replaceChildren(new Option("新建统计", ""));
    for (const [id, item] of saved) picker.add(new Option(item.name, id));
    $("report-library").hidden = !saved.size;
    picker.value = key;
    remove.disabled = !key;
  }
  sdk.kv.list(prefix).then(({ items }) => {
    for (const { key, value } of items) {
      if (value?.name && value.metrics) saved.set(key, value);
    }
    refreshPicker("");
  }).catch(() => { notice.textContent = "暂时无法读取已存方案。"; });

  picker.onchange = () => {
    reset();
    const item = saved.get(picker.value);
    remove.disabled = !item;
    title.value = item?.name || "";
    const metrics = Object.values(item?.metrics || {});
    const target = metrics[0]?.links?.at(-1);
    try {
      selectValue(entity, target ? tables.findIndex(t => t.domain === target.domain && t.kind === target.kind) : "");
      changeEntity();
      if (target) selectValue(label, item.entity_label);
      list.replaceChildren(...(item ? metrics.map(metricRow) : [metricRow()]));
    } catch (error) {
      entity.value = "";
      changeEntity();
      list.replaceChildren(metricRow());
      status.textContent = error.message;
    }
  };
  save.onsubmit = async event => {
    event.preventDefault();
    const name = title.value.trim();
    if (!name || !definition) return;
    const key = prefix + encodeURIComponent(name);
    const item = { name, ...definition };
    const current = definition;
    if (saved.has(key) && !confirm("更新方案“" + name + "”？")) return;
    const submit = save.querySelector("button");
    submit.disabled = true;
    try {
      await sdk.kv.set(key, item);
      saved.set(key, item);
      refreshPicker(current === definition ? key : picker.value);
      notice.textContent = "已保存“" + name + "”，下次可重新选择日期计算。";
    } catch (error) {
      notice.textContent = error.message;
    } finally {
      submit.disabled = false;
    }
  };
  remove.onclick = async () => {
    const key = picker.value;
    if (!confirm("删除方案“" + saved.get(key).name + "”？")) return;
    remove.disabled = true;
    try {
      await sdk.kv.delete(key);
      saved.delete(key);
      if (picker.value === key) title.value = "";
      refreshPicker(picker.value === key ? "" : picker.value);
      notice.textContent = "方案已删除。";
    } catch (error) {
      notice.textContent = error.message;
      remove.disabled = !picker.value;
    }
  };

  return async function openAnswer(answer, heading = "全部分组与明细") {
    reset();
    report.hidden = true;
    $("report-library").hidden = true;
    $("report-heading").textContent = heading + " · 快照 v" + answer.query.version;
    dialog.showModal();
    request = new AbortController();
    const { signal } = request;
    const titles = Object.fromEntries(Object.entries(answer.columns).map(([name, col]) =>
      [name, col.title + (col.unit ? " (" + col.unit + ")" : "")]));
    output.textContent = "正在读取…";
    try {
      const result = await sdk.records.aggregate(answer.query, { signal });
      if (!signal.aborted) showResults(answer.query, result, titles, signal, answer.dimension);
    } catch (error) {
      if (!signal.aborted) output.textContent = error.message;
    }
  };
}
