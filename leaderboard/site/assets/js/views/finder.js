// views/finder.js — Interactive Serving Recipe Finder (#/finder).
// Helps engineers go straight from Hardware + Workload + Optimization Goal
// to concrete, accuracy-verified serving recipes and one-click --serve commands.

import { allRows, baseSuiteId, suiteMetaFor } from "../data.js";
import { buildDeployRecipe } from "../deploy-recipe.js";
import {
  FINDER_WORKLOADS,
  FINDER_GOALS,
  extractGoalMetric,
  formatTopologyBadge,
  recommendRecipes,
} from "../finder-engine.js";
import { icon, suiteIcon } from "../icons.js";
import {
  esc, fmtNum, buildHash, chipHref, shortVersion, shortModel,
  copyToClipboard, flashButtonLabel,
} from "../utils.js";

const isZh = () => typeof window._lang === "function" && window._lang() === "cn";

function currentPrefs(query) {
  const workload = FINDER_WORKLOADS.some((w) => w.id === query.workload) ? query.workload : "chat";
  const goal = FINDER_GOALS.some((g) => g.id === query.goal) ? query.goal : "sla";
  const track = ["all", "2026", "classic"].includes(query.track) ? query.track : "all";
  return {
    workload,
    vendor: query.vendor || "",
    chip: query.chip || "",
    maxChips: Number(query.chips || 0) || 0,
    goal,
    track,
    openDivision: query.division === "open",
  };
}

function finderHash(prefs, patch = {}) {
  const next = { ...prefs, ...patch };
  return buildHash("/finder", {
    workload: next.workload !== "chat" ? next.workload : undefined,
    vendor: next.vendor || undefined,
    chip: next.chip || undefined,
    chips: next.maxChips > 0 ? String(next.maxChips) : undefined,
    goal: next.goal !== "sla" ? next.goal : undefined,
    track: next.track !== "all" ? next.track : undefined,
    division: next.openDivision ? "open" : undefined,
  });
}

function fmtGoalValue(metric) {
  if (!metric || metric.value === null) return "—";
  if (metric.slaFailed) return "SLA fail";
  const v = metric.value;
  if (metric.unit === "ms") return v >= 100 ? `${Math.round(v)}` : v.toFixed(1);
  return fmtNum(Math.round(v));
}

function renderHeroMatch(row, goal) {
  const zh = isZh();
  const rid = row.run_id || row.submission || "";
  const fw = row.framework || "vLLM";
  const ver = shortVersion(row.framework_version);
  const prec = row.precision || "BF16";
  const tp = Number(row.detail?.run_tp || row.chip_count || 1) || 1;
  const mem = row.chip_memory_gb ? `${row.chip_memory_gb} GB` : "";
  const model = row.model_track_label || shortModel(row.detail?.model_id || row.model);
  const base = row.base_suite || baseSuiteId(row.suite);
  const meta = suiteMetaFor(base);
  const gm = extractGoalMetric(row, goal);
  const recipe = buildDeployRecipe(row, { mode: "serve" });
  const acc = row.accuracy_score != null ? `MMLU ${(row.accuracy_score * 100).toFixed(1)}%` : "";
  const topoBadge = formatTopologyBadge(row);
  const prefixSpeedup = row.multiturn_cache_speedup > 1 ? row.multiturn_cache_speedup : null;

  const offVal = row.offline_throughput ?? row.quant_best_throughput ?? row.sustained_throughput ?? row.primary_metric;
  const cells = [
    {
      id: "sla",
      lbl: "500ms SLA",
      val: row.online_max_qps != null ? (row.online_max_qps > 0 ? fmtNum(row.online_max_qps) : "SLA fail") : "—",
      unit: row.online_max_qps > 0 ? "QPS" : "",
    },
    {
      id: "throughput",
      lbl: zh ? "离线吞吐" : "Offline",
      val: offVal != null ? fmtNum(Math.round(offVal)) : "—",
      unit: offVal != null ? "tok/s" : "",
    },
    {
      id: "latency",
      lbl: "TTFT p50",
      val: row.interactive_ttft_p50 != null ? (row.interactive_ttft_p50 >= 100 ? Math.round(row.interactive_ttft_p50) : row.interactive_ttft_p50.toFixed(1)) : "—",
      unit: row.interactive_ttft_p50 != null ? "ms" : "",
    },
    {
      id: "value",
      lbl: zh ? "性价比" : "Value",
      val: row.cost_efficiency_toks_per_dollar_hr ? fmtNum(Math.round(row.cost_efficiency_toks_per_dollar_hr)) : "—",
      unit: row.cost_efficiency_toks_per_dollar_hr ? "tok/$/hr" : "",
    },
  ];

  return `
    <div class="rf-hero-card">
      <div class="rf-hero-left">
        <div class="rf-hero-badges">
          <span class="rf-best-tag">${zh ? "#1 最佳匹配" : "#1 BEST MATCH"}</span>
          ${meta ? `<span class="rc-pill mono">Suite ${esc(meta.letter)}</span>` : ""}
          ${row.verified ? `<span class="rc-trust is-verified">${icon("checkCircle", 12)} Verified</span>` : ""}
          ${(row.runner_tier || "reference") !== "reference" ? `<span class="rc-pill mono">${esc(row.runner_tier)}</span>` : ""}
          ${topoBadge ? `<span class="rc-pill mono">${esc(topoBadge.label)}</span>` : ""}
          ${prefixSpeedup ? `<span class="rc-pill mono">Prefix ${esc(String(prefixSpeedup))}×</span>` : ""}
          ${acc ? `<span class="rc-pill mono">${esc(acc)} ✓</span>` : ""}
        </div>

        <div class="rf-hero-title">
          <span class="rf-hero-fw">${esc(fw)}${ver ? ` ${esc(ver)}` : ""}</span>
          <span class="rc-pill mono">${esc(prec)}</span>
          ${tp > 1 ? `<span class="rc-pill mono">TP${tp}</span>` : ""}
          ${model ? `<span class="rc-pill mono">${esc(model)}</span>` : ""}
        </div>

        <div class="rf-hero-chip">
          ${zh ? "实测硬件：" : "Benchmarked on "}
          <a href="${chipHref(row)}">${esc(row.chip)}${mem ? ` · ${esc(mem)}` : ""}</a>
          ${gm.slaFailed ? `<span class="rf-delta-pill rf-fail-pill" style="margin-left:0.4rem">${zh ? "未能满足 500ms SLA" : "Fails 500ms SLA"}</span>` : ""}
        </div>

        <div class="rf-hero-metrics">
          ${cells.map((c) => `
            <div class="rf-mcell${c.id === goal ? " is-primary" : ""}">
              <div class="rf-mlbl mono">${esc(c.lbl)}</div>
              <div class="rf-mval mono tnum">${esc(String(c.val))}${c.unit ? ` <small>${esc(c.unit)}</small>` : ""}</div>
            </div>
          `).join("")}
        </div>
      </div>

      <div class="rf-hero-right">
        <pre class="rf-cmd-box mono"><code>$ ${esc(recipe.launchCmd)}</code></pre>
        <div class="rf-hero-actions">
          <button type="button" class="btn-solid rf-copy-btn" data-copy-cmd="${esc(recipe.launchCmd)}">
            ${icon("copy", 14)} <span>${zh ? "复制启动命令" : "Copy Launch Cmd"}</span>
          </button>
          <button type="button" class="btn-outline" data-open-run="${esc(rid)}" data-open-tab="deploy">
            ${icon("terminal", 14)} <span>${zh ? "完整部署配置" : "Full Deploy Recipe"}</span>
          </button>
          <button type="button" class="btn-outline" data-open-run="${esc(rid)}" data-open-tab="details">
            ${zh ? "详情" : "Details"}
          </button>
        </div>
      </div>
    </div>
  `;
}

function renderAltCard(row, rank, goal, leaderVal) {
  const zh = isZh();
  const rid = row.run_id || row.submission || "";
  const fw = row.framework || "vLLM";
  const ver = shortVersion(row.framework_version);
  const prec = row.precision || "BF16";
  const tp = Number(row.detail?.run_tp || row.chip_count || 1) || 1;
  const mem = row.chip_memory_gb ? `${row.chip_memory_gb} GB` : "";
  const model = row.model_track_label || shortModel(row.detail?.model_id || row.model);
  const gm = extractGoalMetric(row, goal);
  const meta = suiteMetaFor(row.base_suite || baseSuiteId(row.suite));
  const recipe = buildDeployRecipe(row, { mode: "serve" });
  const topoBadge = formatTopologyBadge(row);
  const prefixSpeedup = row.multiturn_cache_speedup > 1 ? row.multiturn_cache_speedup : null;

  let deltaHtml = "";
  if (gm.slaFailed) {
    deltaHtml = `<span class="rf-delta-pill rf-fail-pill mono">SLA fail</span>`;
  } else if (leaderVal && gm.value && leaderVal > 0 && gm.value > 0) {
    const pct = Math.round(((gm.value - leaderVal) / leaderVal) * 100);
    if (pct !== 0) {
      const label = gm.direction === "asc"
        ? (pct > 0 ? `+${pct}% TTFT` : `${pct}% TTFT`)
        : (pct > 0 ? `+${pct}%` : `${pct}%`);
      deltaHtml = `<span class="rf-delta-pill mono">${label}</span>`;
    }
  }

  return `
    <article class="rc-card" data-open-run="${esc(rid)}" data-open-tab="deploy">
      <div class="rc-card-top">
        <span class="rc-badge mono">#${rank}${meta ? ` · Suite ${esc(meta.letter)}` : ""}</span>
        ${deltaHtml || (row.verified ? `<span class="rc-trust is-verified">${icon("checkCircle", 12)} Verified</span>` : "")}
      </div>

      <div class="rc-head">
        <div class="rc-engine-row">
          <span class="rc-engine">${esc(fw)}</span>
          ${ver ? `<span class="rc-ver mono">${esc(ver)}</span>` : ""}
          <span class="rc-pill mono">${esc(prec)}</span>
          ${tp > 1 ? `<span class="rc-pill mono">TP${tp}</span>` : ""}
          ${topoBadge ? `<span class="rc-pill mono">${esc(topoBadge.label)}</span>` : ""}
          ${prefixSpeedup ? `<span class="rc-pill mono">Prefix ${esc(String(prefixSpeedup))}×</span>` : ""}
        </div>
        <div class="rc-hw-row">
          <span class="rc-on">${zh ? "运行于" : "on"}</span>
          <a class="rc-hw-link" href="${chipHref(row)}">${esc(row.chip)}${mem ? ` · ${esc(mem)}` : ""}</a>
        </div>
      </div>

      <div class="rc-metric-band">
        <div class="rc-kpi">
          <span class="rc-kpi-val mono tnum">${esc(fmtGoalValue(gm))}</span>
          ${gm.value !== null && !gm.slaFailed && gm.unit ? `<span class="rc-kpi-unit mono">${esc(gm.unit)}</span>` : ""}
        </div>
        <div class="rc-kpi-sub mono">
          <span>${esc(zh ? gm.labelZh : gm.labelEn)}</span>
          ${model ? `<span>· ${esc(model)}</span>` : ""}
        </div>
      </div>

      <div class="rc-cmd-preview mono" title="${esc(recipe.launchCmd)}">
        <span class="rc-prompt">$</span> ${esc(recipe.launchCmd)}
      </div>

      <div class="rc-actions">
        <button type="button" class="rc-deploy-btn" data-open-run="${esc(rid)}" data-open-tab="deploy">
          ${icon("terminal", 13)} <span>${zh ? "一键部署此方案" : "Deploy Recipe"}</span>
        </button>
        <button type="button" class="rc-detail-btn" data-open-run="${esc(rid)}" data-open-tab="details">
          ${zh ? "详情" : "Details"}
        </button>
      </div>
    </article>
  `;
}

function renderFinderView(el, query) {
  const zh = isZh();
  const prefs = currentPrefs(query);
  const rows = allRows();
  const res = recommendRecipes(rows, prefs);
  const { matches, alternatives, openExtraCount, engineDelta, submitSuggestion, facets } = res;

  const leader = matches[0] || null;
  const leaderMetric = leader ? extractGoalMetric(leader, prefs.goal) : null;
  const leaderVal = leaderMetric && !leaderMetric.slaFailed ? leaderMetric.value : null;
  const top3Ids = matches.slice(0, 3).map((r) => r.run_id).filter(Boolean);
  const wlSpec = FINDER_WORKLOADS.find((w) => w.id === prefs.workload) || FINDER_WORKLOADS[0];
  const workloadCounts = Object.fromEntries(
    FINDER_WORKLOADS.map((w) => {
      const cnt = rows.filter((r) => {
        if (r.flagged) return false;
        if (!prefs.openDivision && (r.runner_tier || "reference") !== "reference") return false;
        if (w.suites && !w.suites.includes(r.base_suite || baseSuiteId(r.suite))) return false;
        return true;
      }).length;
      return [w.id, cnt];
    })
  );
  const rankingsHref = wlSpec.suites ? buildHash("/rankings", { suite: wlSpec.suites[0] }) : "#/rankings";
  const hasActiveFilter = prefs.workload !== "chat" || prefs.vendor || prefs.chip || prefs.maxChips > 0 || prefs.goal !== "sla" || prefs.track !== "all" || prefs.openDivision;

  el.innerHTML = `
    <div class="rf-head">
      <div>
        <span class="eyebrow">${zh ? "RECIPE FINDER · 部署方案选型器" : "RECIPE FINDER"}</span>
        <h1>${zh ? "按你的硬件与业务场景，挑出实测最优部署方案" : "Find the best verified serving recipe for your hardware"}</h1>
        <p class="rf-sub">
          ${zh
            ? "选择你手头的显卡、业务负载类型与核心优化目标（SLA 并发 / 峰值吞吐 / 首字延迟 / 性价比），直接拿到经过 MMLU 检验的推理方案与一键启动命令。"
            : "Pick your accelerator, target workload, and optimization priority to jump straight to verified engine × precision × parallelism recipes and copyable --serve commands."}
        </p>
      </div>
    </div>

    <section class="rf-controls" aria-label="Recipe Finder filters">
      <div class="rf-row">
        <div class="rf-row-label mono">${zh ? "业务场景" : "Workload"}</div>
        <div class="rf-pills">
          ${FINDER_WORKLOADS.map((w) => {
            const cnt = workloadCounts[w.id] ?? 0;
            return `
            <button type="button"
                    class="rf-pill${w.id === prefs.workload ? " active" : ""}${cnt === 0 ? " is-empty" : ""}"
                    data-rf-workload="${esc(w.id)}"
                    title="${esc(zh ? w.hintZh : w.hintEn)}">
              ${suiteIcon(w.iconSuite, 13)}
              <span>${esc(zh ? w.zh : w.en)}</span>
              <span class="rf-pill-cnt mono tnum">${fmtNum(cnt)}</span>
            </button>
          `;
          }).join("")}
        </div>
      </div>

      <div class="rf-row">
        <div class="rf-row-label mono">${zh ? "硬件配置" : "Hardware"}</div>
        <div class="rf-hw-inputs">
          <button type="button" class="rf-pill${!prefs.vendor ? " active" : ""}" data-rf-vendor="">${zh ? "全部厂商" : "All vendors"}</button>
          ${facets.vendors.map((v) => `
            <button type="button" class="rf-pill${prefs.vendor === v ? " active" : ""}" data-rf-vendor="${esc(v)}">${esc(v)}</button>
          `).join("")}

          <select class="rf-select" id="rf-chip-select" aria-label="${zh ? "选择显卡芯片" : "Select chip"}">
            <option value="">${zh ? "全部型号芯片" : "All chips"}</option>
            ${facets.chips.map((c) => `<option value="${esc(c.slug)}"${c.slug === prefs.chip ? " selected" : ""}>${esc(c.label)}</option>`).join("")}
          </select>

          <select class="rf-select" id="rf-chips-max" aria-label="${zh ? "卡数预算" : "Max chips"}">
            <option value="0"${prefs.maxChips === 0 ? " selected" : ""}>${zh ? "不限卡数" : "Any chip count"}</option>
            <option value="1"${prefs.maxChips === 1 ? " selected" : ""}>${zh ? "仅单卡 (1×)" : "Single chip (1×)"}</option>
            <option value="4"${prefs.maxChips === 4 ? " selected" : ""}>${zh ? "≤ 4 卡" : "Up to 4 chips"}</option>
            <option value="8"${prefs.maxChips === 8 ? " selected" : ""}>${zh ? "≤ 8 卡" : "Up to 8 chips"}</option>
          </select>
        </div>
      </div>

      <div class="rf-row">
        <div class="rf-row-label mono">${zh ? "优化目标" : "Optimize"}</div>
        <div class="rf-pills">
          ${FINDER_GOALS.map((g) => `
            <button type="button"
                    class="rf-pill rf-pill-goal${g.id === prefs.goal ? " active" : ""}"
                    data-rf-goal="${esc(g.id)}">
              <span>${esc(zh ? g.zh : g.en)}</span>
            </button>
          `).join("")}
        </div>
      </div>

      <div class="rf-row">
        <div class="rf-row-label mono">${zh ? "轨道 / 分组" : "Track & Tier"}</div>
        <div class="rf-meta-controls">
          <button type="button" class="rf-pill${prefs.track === "all" ? " active" : ""}" data-rf-track="all">${zh ? "全部模型" : "All Models"}</button>
          <button type="button" class="rf-pill${prefs.track === "2026" ? " active" : ""}" data-rf-track="2026">${zh ? "2026 新模型轨道" : "2026 Tracks"}</button>
          <button type="button" class="rf-pill${prefs.track === "classic" ? " active" : ""}" data-rf-track="classic">${zh ? "Classic 基准" : "Classic Baselines"}</button>

          <button type="button" class="rf-pill${prefs.openDivision ? " active" : ""}" id="rf-div-toggle">
            ${prefs.openDivision ? icon("flask", 13) : icon("lock", 13)}
            <span>${prefs.openDivision ? (zh ? "含 Open 优化栈" : "Open (All)") : (zh ? "仅 Reference 栈" : "Closed (Ref)")}</span>
            ${!prefs.openDivision && openExtraCount > 0 ? `<span class="rf-div-badge mono">+${openExtraCount}</span>` : ""}
          </button>

          ${hasActiveFilter ? `
            <button type="button" class="rf-pill" id="rf-reset-btn">${icon("x", 13)} ${zh ? "重置条件" : "Reset"}</button>
          ` : ""}
        </div>
      </div>
    </section>

    ${engineDelta ? `
      <div class="rf-insight">
        <div>
          <strong>${zh ? "实测栈差提示：" : "Engine gap:"}</strong>
          ${zh
            ? `在同一 <strong>${esc(engineDelta.chip)}</strong> 上，<strong>${esc(engineDelta.bestFw)}</strong> 相比 <strong>${esc(engineDelta.otherFw)}</strong> 领先 <strong>+${engineDelta.gainPct}%</strong>。`
            : `On identical <strong>${esc(engineDelta.chip)}</strong> hardware, <strong>${esc(engineDelta.bestFw)}</strong> outperforms <strong>${esc(engineDelta.otherFw)}</strong> by <strong>+${engineDelta.gainPct}%</strong>.`}
        </div>
        <a href="${esc(rankingsHref)}">${zh ? "在榜单中细看" : "Inspect on leaderboard"} →</a>
      </div>
    ` : ""}

    <div class="rf-bar">
      <div class="rf-count">
        ${zh
          ? `共找到 <strong>${fmtNum(matches.length)}</strong> 套匹配方案`
          : `<strong>${fmtNum(matches.length)}</strong> matching recipe${matches.length === 1 ? "" : "s"}`}
      </div>
      <div class="rf-bar-actions">
        ${top3Ids.length >= 2 ? `
          <a class="btn-outline" href="#/compare?runs=${encodeURIComponent(top3Ids.join(","))}">
            ${icon("layers", 14)} ${zh ? `对比前 ${top3Ids.length} 名` : `Compare Top ${top3Ids.length}`}
          </a>
        ` : ""}
        <a class="btn-outline" href="${esc(rankingsHref)}">
          ${zh ? "查看完整排行榜" : "Full Rankings Table"} ${icon("arrowRight", 14)}
        </a>
      </div>
    </div>

    ${matches.length > 0 ? `
      ${renderHeroMatch(matches[0], prefs.goal)}
      ${matches.length > 1 ? `
        <div class="rf-grid">
          ${matches.slice(1, 13).map((r, i) => renderAltCard(r, i + 2, prefs.goal, leaderVal)).join("")}
        </div>
      ` : ""}
    ` : `
      <div class="rf-empty-box">
        <h3>${zh ? "当前精确筛选条件下暂无已提交实测" : "No exact submissions match these filters yet"}</h3>
        <p>
          ${zh
            ? "该「硬件 × 新模型/多模态场景」组合正处于征集空缺中。如果你手头正好有对应机器，运行下方命令 10 分钟即可抢占该赛道 #1 记录："
            : "This Hardware × Track combination is currently open for community submissions. Run the command below to claim the #1 verified record:"}
        </p>
        <pre class="rf-cmd-box mono"><code>$ ${esc(submitSuggestion)}</code></pre>
        <div class="rf-hero-actions" style="margin-top:0.75rem">
          <button type="button" class="btn-solid rf-copy-btn" data-copy-cmd="${esc(submitSuggestion)}">
            ${icon("copy", 14)} <span>${zh ? "复制贡献命令" : "Copy Benchmark Cmd"}</span>
          </button>
          <a class="btn-outline" href="#/submit">${zh ? "前往 Submit 向导" : "Open Submit Wizard"}</a>
          ${!prefs.openDivision && openExtraCount > 0 ? `
            <button type="button" class="btn-outline" id="rf-show-open-empty">${zh ? `包含 ${openExtraCount} 条 Open 优化栈结果` : `Include ${openExtraCount} Open-division runs`}</button>
          ` : ""}
        </div>
      </div>

      ${alternatives.length ? `
        <h3 class="rf-alt-title">${zh ? "相近替代参考方案（已放宽部分条件）" : "Closest alternative recipes (relaxed filters)"}</h3>
        <div class="rf-grid">
          ${alternatives.map((r, i) => renderAltCard(r, i + 1, prefs.goal, null)).join("")}
        </div>
      ` : ""}
    `}
  `;
}

function bindEvents(el) {
  if (el.__rfBound) return;
  el.__rfBound = true;

  el.addEventListener("click", async (ev) => {
    if (!location.hash.startsWith("#/finder")) return;
    const t = ev.target;

    const copyBtn = t.closest(".rf-copy-btn");
    if (copyBtn) {
      ev.preventDefault();
      ev.stopPropagation();
      const cmd = copyBtn.dataset.copyCmd || "";
      if (cmd) {
        await copyToClipboard(cmd);
        flashButtonLabel(copyBtn, isZh() ? "已复制 ✓" : "Copied ✓", {
          holdMs: 1400,
          labelSelector: "span",
        });
      }
      return;
    }

    const q = new URLSearchParams(location.hash.split("?")[1] || "");
    const prefs = currentPrefs(Object.fromEntries(q.entries()));

    const wlBtn = t.closest("[data-rf-workload]");
    if (wlBtn) {
      ev.preventDefault();
      location.hash = finderHash(prefs, { workload: wlBtn.dataset.rfWorkload });
      return;
    }

    const venBtn = t.closest("[data-rf-vendor]");
    if (venBtn) {
      ev.preventDefault();
      location.hash = finderHash(prefs, { vendor: venBtn.dataset.rfVendor, chip: "" });
      return;
    }

    const goalBtn = t.closest("[data-rf-goal]");
    if (goalBtn) {
      ev.preventDefault();
      location.hash = finderHash(prefs, { goal: goalBtn.dataset.rfGoal });
      return;
    }

    const trackBtn = t.closest("[data-rf-track]");
    if (trackBtn) {
      ev.preventDefault();
      location.hash = finderHash(prefs, { track: trackBtn.dataset.rfTrack });
      return;
    }

    if (t.closest("#rf-div-toggle") || t.closest("#rf-show-open-empty")) {
      ev.preventDefault();
      location.hash = finderHash(prefs, { openDivision: !prefs.openDivision });
      return;
    }

    if (t.closest("#rf-reset-btn")) {
      ev.preventDefault();
      location.hash = "#/finder";
      return;
    }
  });

  el.addEventListener("change", (ev) => {
    if (!location.hash.startsWith("#/finder")) return;
    const t = ev.target;
    const q = new URLSearchParams(location.hash.split("?")[1] || "");
    const prefs = currentPrefs(Object.fromEntries(q.entries()));

    if (t.id === "rf-chip-select") {
      location.hash = finderHash(prefs, { chip: t.value });
    } else if (t.id === "rf-chips-max") {
      location.hash = finderHash(prefs, { maxChips: Number(t.value || 0) });
    }
  });
}

export function render({ el, query }) {
  renderFinderView(el, query);
  bindEvents(el);
}
