// finder-engine.js — Pure hardware × workload × goal recipe recommender.
// Powers #/finder and is unit-testable directly under node:test.

import { baseSuiteId, modelTrackId, VENDOR_ORDER, suiteMetaFor } from "./data.js";

export const FINDER_WORKLOADS = [
  {
    id: "chat",
    suites: ["suite_A"],
    iconSuite: "suite_A",
    en: "Chat / API (8B–27B)",
    zh: "常规对话 / API (8B–27B)",
    hintEn: "Balanced ShareGPT traffic & 500ms SLA",
    hintZh: "常见单机对话服务与 500ms SLA",
  },
  {
    id: "longctx",
    suites: ["suite_D"],
    iconSuite: "suite_D",
    en: "28K Long Context",
    zh: "28K 长上下文 / RAG",
    hintEn: "Compute-bound ~28K token prefill",
    hintZh: "长文本预填充算力受限负载",
  },
  {
    id: "large",
    suites: ["suite_B"],
    iconSuite: "suite_B",
    en: "70B+ Multi-Chip",
    zh: "70B+ 大模型多卡",
    hintEn: "Multi-GPU tensor parallelism & NVLink/HCCS",
    hintZh: "多卡张量并行与高容量显存场景",
  },
  {
    id: "moe",
    suites: ["suite_G"],
    iconSuite: "suite_G",
    en: "Sparse MoE",
    zh: "稀疏 MoE 架构",
    hintEn: "Mixtral / Qwen3-30B-A3B bandwidth & EP routing",
    hintZh: "混合专家带宽与路由效率测试",
  },
  {
    id: "quant",
    suites: ["suite_C"],
    iconSuite: "suite_C",
    en: "Quantization (FP8 / INT4)",
    zh: "量化部署 (FP8 / W4A16)",
    hintEn: "BF16 vs FP8 / W8A8 / W4A16 quality-speedup",
    hintZh: "原生低精度路径与 MMLU 精度平衡",
  },
  {
    id: "edge",
    suites: ["suite_F"],
    iconSuite: "suite_F",
    en: "Edge & Compact (0.5B–1B)",
    zh: "边缘与端侧小模型",
    hintEn: "Memory bandwidth & consumer GPU $/tok",
    hintZh: "消费级单卡与极致 Tokens/美元性价比",
  },
  {
    id: "vlm",
    suites: ["suite_I"],
    iconSuite: "suite_I",
    en: "Multimodal VLM",
    zh: "多模态视觉语言 (VLM)",
    hintEn: "Mixed-resolution image + text serving (Suite I)",
    hintZh: "混合分辨率图文混合推理 (Suite I)",
  },
  {
    id: "any",
    suites: null,
    iconSuite: "suite_E",
    en: "All Workloads",
    zh: "全部场景",
    hintEn: "Search across every benchmark suite",
    hintZh: "跨全部分类检索所有实测部署方案",
  },
];

export const FINDER_GOALS = [
  { id: "sla",        en: "500ms SLA Max QPS", zh: "500ms SLA 最大并发", unit: "QPS",      direction: "desc" },
  { id: "throughput", en: "Peak Throughput",   zh: "最高吞吐量",         unit: "tok/s",    direction: "desc" },
  { id: "latency",    en: "Lowest TTFT",       zh: "最低首字延迟",       unit: "ms",       direction: "asc" },
  { id: "value",      en: "Best Tok/$ Value",  zh: "最优性价比",         unit: "tok/$/hr", direction: "desc" },
];

function chipSlugOf(row) {
  if (row._chip_slug) return row._chip_slug;
  return String(row.chip || "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

function isTrack2026(row) {
  const base = row.base_suite || baseSuiteId(row.suite);
  const track = row.model_track || modelTrackId(row.suite);
  return base === "suite_I" || (track && track !== "default");
}

function rawThroughput(row) {
  const base = row.base_suite || baseSuiteId(row.suite);
  if (base === "suite_C") {
    return row.quant_best_throughput ?? row.offline_throughput ?? row.primary_metric ?? null;
  }
  if (base === "suite_G") {
    return row.offline_throughput ?? row.sustained_throughput ?? row.primary_metric ?? null;
  }
  return row.offline_throughput ?? row.primary_metric ?? null;
}

export function extractGoalMetric(row, goal = "sla") {
  if (!row) return { value: null, key: "", unit: "", direction: "desc", slaFailed: false };

  if (goal === "sla") {
    const qps = row.online_max_qps;
    if (qps !== null && qps !== undefined && Number.isFinite(Number(qps))) {
      const num = Number(qps);
      return {
        value: num,
        key: "online_max_qps",
        unit: "QPS",
        direction: "desc",
        labelEn: "500ms SLA Max QPS",
        labelZh: "500ms SLA 并发",
        slaFailed: num <= 0,
      };
    }
    return { value: null, key: "online_max_qps", unit: "QPS", direction: "desc", labelEn: "500ms SLA Max QPS", labelZh: "500ms SLA 并发", slaFailed: false };
  }

  if (goal === "latency") {
    const ttft = row.interactive_ttft_p50;
    const valid = ttft !== null && ttft !== undefined && Number.isFinite(Number(ttft)) && Number(ttft) > 0;
    return {
      value: valid ? Number(ttft) : null,
      key: "interactive_ttft_p50",
      unit: "ms",
      direction: "asc",
      labelEn: "Interactive TTFT p50",
      labelZh: "单流首字延迟 p50",
      slaFailed: false,
    };
  }

  if (goal === "value") {
    const val = row.cost_efficiency_toks_per_dollar_hr;
    const valid = val !== null && val !== undefined && Number.isFinite(Number(val)) && Number(val) > 0;
    return {
      value: valid ? Number(val) : null,
      key: "cost_efficiency_toks_per_dollar_hr",
      unit: "tok/$/hr",
      direction: "desc",
      labelEn: "Cost Efficiency",
      labelZh: "每美元吞吐",
      slaFailed: false,
    };
  }

  // Default: "throughput"
  const tp = rawThroughput(row);
  const valid = tp !== null && tp !== undefined && Number.isFinite(Number(tp)) && Number(tp) > 0;
  return {
    value: valid ? Number(tp) : null,
    key: "offline_throughput",
    unit: "tok/s",
    direction: "desc",
    labelEn: "Peak Throughput",
    labelZh: "峰值吞吐",
    slaFailed: false,
  };
}

function compareByGoal(a, b, goal) {
  const ma = extractGoalMetric(a, goal);
  const mb = extractGoalMetric(b, goal);

  if (goal === "sla") {
    const aPass = ma.value !== null && !ma.slaFailed ? 1 : 0;
    const bPass = mb.value !== null && !mb.slaFailed ? 1 : 0;
    if (aPass !== bPass) return bPass - aPass;
    if (aPass && bPass && ma.value !== mb.value) return mb.value - ma.value;
    const aFail = ma.slaFailed ? 1 : 0;
    const bFail = mb.slaFailed ? 1 : 0;
    if (aFail !== bFail) return bFail - aFail;
  } else {
    const aValid = ma.value !== null ? 1 : 0;
    const bValid = mb.value !== null ? 1 : 0;
    if (aValid !== bValid) return bValid - aValid;
    if (aValid && bValid && ma.value !== mb.value) {
      return ma.direction === "asc" ? ma.value - mb.value : mb.value - ma.value;
    }
  }

  // Deterministic tie-breaker / fallback: raw throughput descending
  const ta = Number(rawThroughput(a) || a.primary_metric || 0);
  const tb = Number(rawThroughput(b) || b.primary_metric || 0);
  if (ta !== tb) return tb - ta;
  return (b.verified ? 1 : 0) - (a.verified ? 1 : 0);
}

function filterPool(clean, { workload, vendor, chip, maxChips, track, openDivision }) {
  const wlSpec = FINDER_WORKLOADS.find((w) => w.id === workload) || FINDER_WORKLOADS[0];
  return clean.filter((r) => {
    const tier = r.runner_tier || "reference";
    if (!openDivision && tier !== "reference") return false;
    const base = r.base_suite || baseSuiteId(r.suite);
    if (wlSpec.suites && !wlSpec.suites.includes(base)) return false;
    if (vendor && r.vendor !== vendor) return false;
    if (chip && chipSlugOf(r) !== chip) return false;
    if (maxChips > 0 && (Number(r.chip_count || 1) > maxChips)) return false;
    if (track === "2026" && !isTrack2026(r)) return false;
    if (track === "classic" && isTrack2026(r)) return false;
    return true;
  });
}

function computeEngineDelta(matches, goal) {
  if (!matches || matches.length < 2) return null;
  const groups = new Map();
  for (const r of matches) {
    const key = `${chipSlugOf(r)}::${r.suite}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(r);
  }
  for (const grp of groups.values()) {
    const byFw = new Map();
    for (const r of grp) {
      const m = extractGoalMetric(r, goal);
      const val = m.value !== null && m.value > 0 ? m.value : Number(rawThroughput(r) || 0);
      const dir = m.value !== null && m.value > 0 ? m.direction : "desc";
      if (!val || val <= 0) continue;
      const cur = byFw.get(r.framework);
      if (!cur || (dir === "asc" ? val < cur.val : val > cur.val)) {
        byFw.set(r.framework, { row: r, val, dir, unit: m.value !== null && m.value > 0 ? m.unit : "tok/s" });
      }
    }
    if (byFw.size < 2) continue;
    const sorted = Array.from(byFw.values()).sort((a, b) => (a.dir === "asc" ? a.val - b.val : b.val - a.val));
    const best = sorted[0];
    const other = sorted[sorted.length - 1];
    const gainPct = best.dir === "asc"
      ? Math.round(((other.val - best.val) / other.val) * 100)
      : Math.round(((best.val - other.val) / other.val) * 100);
    if (gainPct >= 3) {
      return {
        chip: best.row.chip,
        suite: best.row.suite,
        bestFw: best.row.framework,
        otherFw: other.row.framework,
        bestVal: best.val,
        otherVal: other.val,
        unit: best.unit,
        direction: best.dir,
        gainPct,
      };
    }
  }
  return null;
}

function buildSubmitCommand(workload, track) {
  const runnerMap = {
    vlm: "runners/nvidia_vllm_vlm_75a7e4e5/runner.py",
  };
  const script = runnerMap[workload] || "runners/nvidia_vllm_47f5d58e/runner.py";
  const suiteMap = {
    chat:    track === "2026" ? "--suite suite_A --model-track qwen3_8b" : "--suite suite_A",
    longctx: track === "2026" ? "--suite suite_D --model-track qwen3_32b" : "--suite suite_D",
    large:   track === "2026" ? "--suite suite_B --model-track glm45_air" : "--suite suite_B",
    moe:     track === "2026" ? "--suite suite_G --model-track qwen3_30b_a3b" : "--suite suite_G",
    quant:   track === "2026" ? "--suite suite_C --model-track gpt_oss_20b" : "--suite suite_C",
    edge:    track === "2026" ? "--suite suite_F --model-track qwen35_08b" : "--suite suite_F",
    vlm:     "--suite suite_I",
    any:     "--suite suite_A --model-track qwen3_8b",
  };
  const flags = suiteMap[workload] || "--suite suite_A";
  return `python3 ${script} ${flags} --scenario default`;
}

export function recommendRecipes(rows, prefs = {}) {
  const workload = prefs.workload || "chat";
  const vendor = prefs.vendor || "";
  const chip = prefs.chip || "";
  const maxChips = Number(prefs.maxChips || 0) || 0;
  const goal = prefs.goal || "sla";
  const track = prefs.track || "all";
  const openDivision = Boolean(prefs.openDivision);

  const clean = (rows || []).filter((r) => !r.flagged);

  // Compute facets from unflagged rows (filtered by vendor if chosen for chip select)
  const vendorSet = new Set();
  const chipMap = new Map();
  for (const r of clean) {
    if (r.vendor) vendorSet.add(r.vendor);
    if (vendor && r.vendor !== vendor) continue;
    const slug = chipSlugOf(r);
    if (slug && !chipMap.has(slug)) {
      chipMap.set(slug, { slug, label: r.chip || slug, vendor: r.vendor || "", memory: r.chip_memory_gb || null });
    }
  }
  const vendors = Array.from(vendorSet).sort((a, b) => {
    const ia = VENDOR_ORDER.indexOf(a);
    const ib = VENDOR_ORDER.indexOf(b);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.localeCompare(b);
  });
  const chips = Array.from(chipMap.values()).sort((a, b) => a.label.localeCompare(b.label));

  const closedMatches = filterPool(clean, { workload, vendor, chip, maxChips, track, openDivision: false });
  const allDivMatches = filterPool(clean, { workload, vendor, chip, maxChips, track, openDivision: true });
  const openExtraCount = Math.max(0, allDivMatches.length - closedMatches.length);

  const matches = (openDivision ? allDivMatches : closedMatches)
    .slice()
    .sort((a, b) => compareByGoal(a, b, goal));

  let alternatives = [];
  if (matches.length === 0) {
    const seen = new Set();
    const pushUnique = (list) => {
      for (const r of list.slice().sort((a, b) => compareByGoal(a, b, goal))) {
        const key = r.run_id || `${r.suite}-${r.chip}-${r.framework}`;
        if (!seen.has(key)) {
          seen.add(key);
          alternatives.push(r);
        }
      }
    };
    // 1. Relax 2026/classic track while keeping exact hardware + workload
    if (track !== "all") {
      pushUnique(filterPool(clean, { workload, vendor, chip, maxChips, track: "all", openDivision: true }));
    }
    // 2. Keep exact chip across other workloads
    if (chip && alternatives.length < 3) {
      pushUnique(filterPool(clean, { workload: "any", vendor, chip, maxChips, track: "all", openDivision: true }));
    }
    // 3. Keep workload across other hardware
    if (alternatives.length < 3) {
      pushUnique(filterPool(clean, { workload, vendor: "", chip: "", maxChips, track: "all", openDivision: true }));
    }
    alternatives = alternatives.slice(0, 6);
  }

  return {
    matches,
    alternatives,
    openExtraCount,
    engineDelta: computeEngineDelta(matches, goal),
    submitSuggestion: buildSubmitCommand(workload, track),
    facets: { vendors, chips },
  };
}

const TOPOLOGY_LABELS = {
  pd_disaggregated: "PD Disagg",
  cpu_gpu_hybrid: "CPU+GPU Hybrid",
  kv_tiered: "KV Tiered",
  external_endpoint: "External Endpoint",
};

export function formatTopologyBadge(row) {
  const topo = row?.deployment_topology;
  if (!topo || topo === "colocated") return null;
  const base = TOPOLOGY_LABELS[topo] || topo;
  const det = row?.topology_detail || {};
  const extraParts = [];
  if (det.pd_ratio) extraParts.push(String(det.pd_ratio));
  if (det.kv_cache_backend) extraParts.push(String(det.kv_cache_backend));
  if (det.cpu_isa) extraParts.push(String(det.cpu_isa));
  if (det.host_ram_gb) extraParts.push(`${det.host_ram_gb}GB RAM`);
  const detail = extraParts.join(" · ");
  return {
    topology: topo,
    label: detail ? `${base} (${detail})` : base,
    shortLabel: base,
    detail,
  };
}
