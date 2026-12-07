import test from "node:test";
import assert from "node:assert/strict";
import { recommendRecipes, extractGoalMetric, formatTopologyBadge } from "../assets/js/finder-engine.js";
import { computeParetoFrontier, getInteractivityTps, getThroughputPerChip } from "../assets/js/components/landscape.js";
import { VENDORS } from "../assets/js/hardware-catalog.js";

const SAMPLE_ROWS = [
  {
    run_id: "r_h100_sg",
    suite: "suite_A",
    base_suite: "suite_A",
    model_track: "default",
    chip: "NVIDIA H100 80GB",
    _chip_slug: "nvidia-h100-80gb",
    vendor: "NVIDIA",
    chip_count: 1,
    framework: "SGLang",
    precision: "BF16",
    runner_tier: "reference",
    offline_throughput: 4100,
    online_max_qps: 25,
    interactive_ttft_p50: 18,
    cost_efficiency_toks_per_dollar_hr: 1200000,
  },
  {
    run_id: "r_h100_vl",
    suite: "suite_A",
    base_suite: "suite_A",
    model_track: "default",
    chip: "NVIDIA H100 80GB",
    _chip_slug: "nvidia-h100-80gb",
    vendor: "NVIDIA",
    chip_count: 1,
    framework: "vLLM",
    precision: "BF16",
    runner_tier: "reference",
    offline_throughput: 3400,
    online_max_qps: 15,
    interactive_ttft_p50: 25,
    cost_efficiency_toks_per_dollar_hr: 990000,
  },
  {
    run_id: "r_5090_vl",
    suite: "suite_A",
    base_suite: "suite_A",
    model_track: "default",
    chip: "NVIDIA GeForce RTX 5090",
    _chip_slug: "nvidia-geforce-rtx-5090",
    vendor: "NVIDIA",
    chip_count: 1,
    framework: "vLLM",
    precision: "BF16",
    runner_tier: "reference",
    offline_throughput: 4600,
    online_max_qps: 0,
    interactive_ttft_p50: 14,
    cost_efficiency_toks_per_dollar_hr: 4200000,
  },
  {
    run_id: "r_2026_opt",
    suite: "suite_A_qwen3_8b",
    base_suite: "suite_A",
    model_track: "qwen3_8b",
    model_track_label: "Qwen3-8B",
    chip: "NVIDIA RTX 6000D",
    _chip_slug: "nvidia-rtx-6000d",
    vendor: "NVIDIA",
    chip_count: 1,
    framework: "SGLang",
    precision: "BF16",
    runner_tier: "optimized",
    offline_throughput: 5100,
    online_max_qps: 12,
    interactive_ttft_p50: 19,
    cost_efficiency_toks_per_dollar_hr: 3100000,
  },
  {
    run_id: "r_moe_tp8",
    suite: "suite_G_qwen3_30b_a3b",
    base_suite: "suite_G",
    model_track: "qwen3_30b_a3b",
    chip: "Huawei Ascend 910B2",
    _chip_slug: "huawei-ascend-910b2",
    vendor: "Huawei",
    chip_count: 8,
    framework: "vllm-ascend",
    precision: "BF16",
    runner_tier: "reference",
    sustained_throughput: 1850,
    online_max_qps: 4,
    interactive_ttft_p50: 42,
    cost_efficiency_toks_per_dollar_hr: 500000,
  },
  {
    run_id: "r_flagged",
    suite: "suite_A",
    chip: "Fake GPU",
    vendor: "NVIDIA",
    chip_count: 1,
    framework: "vLLM",
    runner_tier: "reference",
    flagged: true,
    online_max_qps: 999,
  },
];

test("recommendRecipes ranks by SLA, throughput, latency, and value correctly", () => {
  // SLA demotes online_max_qps === 0 (RTX 5090 fails 500ms SLA despite highest throughput)
  const slaRes = recommendRecipes(SAMPLE_ROWS, { workload: "chat", goal: "sla" });
  assert.equal(slaRes.matches[0].run_id, "r_h100_sg");
  assert.equal(slaRes.matches[slaRes.matches.length - 1].run_id, "r_5090_vl");
  assert.equal(extractGoalMetric(slaRes.matches[slaRes.matches.length - 1], "sla").slaFailed, true);
  assert.equal(slaRes.openExtraCount, 1);

  // Peak throughput picks RTX 5090 (reference tier)
  const tpRes = recommendRecipes(SAMPLE_ROWS, { workload: "chat", goal: "throughput" });
  assert.equal(tpRes.matches[0].run_id, "r_5090_vl");

  // Lowest TTFT latency picks ascending TTFT (14ms < 18ms < 25ms)
  const latRes = recommendRecipes(SAMPLE_ROWS, { workload: "chat", goal: "latency" });
  assert.equal(latRes.matches[0].run_id, "r_5090_vl");

  // Best Tok/$ picks RTX 5090
  const valRes = recommendRecipes(SAMPLE_ROWS, { workload: "chat", goal: "value" });
  assert.equal(valRes.matches[0].run_id, "r_5090_vl");
});

test("recommendRecipes filters track, vendor, chip, maxChips, and computes engineDelta", () => {
  const closed = recommendRecipes(SAMPLE_ROWS, { workload: "chat", track: "2026" });
  assert.equal(closed.matches.length, 0);
  assert.equal(closed.openExtraCount, 1);
  assert.ok(closed.alternatives.length > 0);

  const open = recommendRecipes(SAMPLE_ROWS, { workload: "chat", track: "2026", openDivision: true });
  assert.equal(open.matches.length, 1);
  assert.equal(open.matches[0].run_id, "r_2026_opt");

  const moe1x = recommendRecipes(SAMPLE_ROWS, { workload: "moe", maxChips: 4 });
  assert.equal(moe1x.matches.length, 0);
  const moe8x = recommendRecipes(SAMPLE_ROWS, { workload: "moe", maxChips: 8, vendor: "Huawei" });
  assert.equal(moe8x.matches.length, 1);
  assert.equal(extractGoalMetric(moe8x.matches[0], "throughput").value, 1850);

  const h100 = recommendRecipes(SAMPLE_ROWS, { workload: "chat", chip: "nvidia-h100-80gb", goal: "sla" });
  assert.ok(h100.engineDelta);
  assert.equal(h100.engineDelta.bestFw, "SGLang");
  assert.equal(h100.engineDelta.otherFw, "vLLM");
  assert.equal(h100.engineDelta.gainPct, 67);
});

test("recommendRecipes returns submitSuggestion when VLM Suite I has 0 runs yet", () => {
  const vlmRes = recommendRecipes(SAMPLE_ROWS, { workload: "vlm" });
  assert.equal(vlmRes.matches.length, 0);
  assert.match(vlmRes.submitSuggestion, /nvidia_vllm_vlm_75a7e4e5/);
  assert.match(vlmRes.submitSuggestion, /--suite suite_I/);
});

test("computeParetoFrontier filters dominated points and sorts ascending on X", () => {
  const pts = [
    { id: "d1", x: 15, y: 300 },
    { id: "p1", x: 10, y: 500 },
    { id: "p2", x: 20, y: 400 },
    { id: "d2", x: 20, y: 350 },
    { id: "p3", x: 30, y: 220 },
  ];
  const frontier = computeParetoFrontier(pts);
  assert.deepEqual(frontier.map((p) => p.id), ["p1", "p2", "p3"]);
  assert.deepEqual(computeParetoFrontier([]), []);
});

test("getInteractivityTps & getThroughputPerChip fall back cleanly to viz fields", () => {
  assert.equal(getInteractivityTps({ interactivity_tps: 45.5 }), 45.5);
  assert.equal(getInteractivityTps({ viz: { interactive: { tpot_p50: 25 } } }), 40);
  assert.equal(getInteractivityTps({ viz: { online: { tpot_p50: [0, 20] } } }), 50);
  assert.equal(getInteractivityTps({}), null);

  assert.equal(getThroughputPerChip({ offline_throughput: 1000, chip_count: 4 }), 250);
  assert.equal(getThroughputPerChip({ tokens_per_sec_per_chip: 310 }), 310);
});

test("formatTopologyBadge renders disaggregated and hybrid badges while omitting colocated", () => {
  assert.equal(formatTopologyBadge({ deployment_topology: "colocated" }), null);
  assert.equal(formatTopologyBadge({}), null);
  const pd = formatTopologyBadge({
    deployment_topology: "pd_disaggregated",
    topology_detail: { pd_ratio: "2P:4D", kv_cache_backend: "nixl" },
  });
  assert.equal(pd.shortLabel, "PD Disagg");
  assert.match(pd.label, /2P:4D/);
  assert.match(pd.label, /nixl/);
  const hy = formatTopologyBadge({
    deployment_topology: "cpu_gpu_hybrid",
    topology_detail: { cpu_isa: "AMX", host_ram_gb: 512 },
  });
  assert.equal(hy.shortLabel, "CPU+GPU Hybrid");
  assert.match(hy.label, /AMX/);
});

test("hardware catalog maps Hygon to hygon_vllm_dcu_8fd8047e", () => {
  const hygon = VENDORS.find((v) => v.id === "Hygon");
  assert.ok(hygon);
  assert.equal(hygon.runner, "hygon_vllm_dcu_8fd8047e");
});
