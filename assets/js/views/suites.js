// views/suites.js — Suites explainer.
import {
  SUITE_ORDER, SUITE_META, suiteFacts, bestRowByMetric, tracksForSuite,
} from "../data.js";
import { esc, fmtNum, buildHash, shortModel } from "../utils.js";
const _i = (k, r) => (window._i ? window._i(k, r) : k);

const GH_BASE = "https://github.com/FreedomIntelligence/AccelMark";

// One concrete finding per suite, distilled from the paper.  Kept short
// enough to fit inside a single card but specific enough to be useful.
const SUITE_FINDINGS = {
  suite_A: {
    headline: "Offline winner is not the SLA winner",
    body:
      "H200 leads Suite A offline at 5,731 tokens/sec, but under the 500 ms " +
      "p99 TTFT SLA it sustains only 5 queries/sec while H100 sustains 25 " +
      "on the same vLLM stack. The latency SLA binds well before the " +
      "throughput ceiling, so the chip that leads offline loses the production tier.",
  },
  suite_B: {
    headline: "Bottom tier is decided by software stack, not VRAM",
    body:
      "With 8 chips serving 70B BF16, aggregate VRAM is no longer binding. " +
      "Ascend 910C ×16 supplies 1,024 GB and still delivers only 723 tokens/sec, " +
      "below Ascend 910B2 ×8 at 770 tokens/sec. Doubling the hardware buys " +
      "nothing once vllm-ascend's 70B path is the binding constraint.",
  },
  suite_C: {
    headline: "Speed without quality is meaningless",
    body:
      "Quality efficiency multiplies throughput by accuracy. On A100, W8A8 " +
      "wins at 3,776 (1.20× speedup, +2 pts accuracy) because INT8 tensor " +
      "cores engage. FP8 shows zero speedup on A100 because the hardware " +
      "path is absent and compute falls back to BF16. On H100 the same FP8 " +
      "column flips to roughly 1.5 to 1.8× speedup.",
  },
  suite_D: {
    headline: "Long context inverts the bandwidth-bound ranking",
    body:
      "Suite D pushes arithmetic intensity past the roofline knee with " +
      "~28K-token prefill, making the workload compute-bound rather than " +
      "memory-bandwidth-bound. Rankings invert relative to Suite A: chips " +
      "that win on short-prompt decode lose to chips with higher raw FLOPS.",
  },
  suite_E: {
    headline: "Newest flagship has the worst 2× efficiency",
    body:
      "RTX 4090 D tops the Suite E 2× efficiency leaderboard because its " +
      "lower per-die throughput keeps the communication share small. H200, " +
      "the newest flagship, shows the worst NVIDIA 2× efficiency because " +
      "per-chip throughput grew faster than NVLink 4.0 bandwidth did.",
  },
  suite_F: {
    headline: "Edge isolates the pure HBM bandwidth ceiling",
    body:
      "Suite F uses Qwen2.5-0.5B with ~95-token prompts. Stripping residual " +
      "compute-path interference exposes raw memory-bandwidth headroom; " +
      "this is where commodity hardware (RTX 4090, A6000) is most " +
      "competitive on a per-dollar basis.",
  },
  suite_G: {
    headline: "Sparse routing rewards bandwidth over FLOPS",
    body:
      "Mixtral activates only 2 of 8 experts per token, keeping arithmetic " +
      "intensity below dense 8B inference even at 8-chip scale. H20-3e " +
      "trails A100-40G by ~5% on dense Suite A but beats A100-40G ×8 by " +
      "17% on Suite G; its 4,000 GB/s aggregate bandwidth pays off more " +
      "than its compute.",
  },
  suite_H: {
    headline: "SWA's memory win depends on the software stack",
    body:
      "Mistral-7B's 4,096-token sliding window caps KV-cache growth at 10K " +
      "context, but only if the serving framework honors SWA-aware KV " +
      "allocation. vLLM 0.7.3 applies the window in attention while sizing " +
      "the KV cache as if it were full attention — the theoretical memory " +
      "advantage never reaches the concurrency ceiling. Suite H makes the " +
      "architecture-to-software gap measurable.",
  },
  suite_I: {
    headline: "Vision encoder overhead shifts single-stream & SLA limits",
    body:
      "Multimodal serving mixes vision-encoder compute with high-token image " +
      "prefill (512×512 to 1536×1024 PNGs). Engines that pipeline vision encoding " +
      "and text prefill cleanly sustain far more queries under the 500 ms p99 " +
      "TTFT SLA than batch-only VLM wrappers.",
  },
};

// Three cross-suite ranking inversions distilled from the paper.
const INVERSION_CARDS = [
  {
    eyebrow: "Offline vs Online",
    title: "The throughput winner loses the SLA tier",
    body:
      "Suite A: H200 leads offline at 5,731 tokens/sec, but caps at 5 queries/sec " +
      "once the 500 ms p99 TTFT SLA is enforced. H100 sustains " +
      "25 queries/sec on the same vLLM stack. Offline and online are not the " +
      "same race.",
    suite: "A",
  },
  {
    eyebrow: "Dense vs MoE",
    title: "H20-3e: minus 5% on dense, plus 17% on MoE",
    body:
      "On dense Suite A, H20-3e trails A100-40G by ~5%. On Suite G's " +
      "sparse Mixtral routing the same chip leads A100-40G ×8 by 17%. " +
      "Sparse activation holds arithmetic intensity below dense 8B, so " +
      "bandwidth (not FLOPS) sets the ceiling.",
    suite: "G",
  },
  {
    eyebrow: "Multi-chip Amdahl",
    title: "Newest flagship has the worst 2× scaling",
    body:
      "RTX 4090 D tops the Suite E 2× efficiency table precisely because " +
      "its per-die throughput is low; communication occupies a small share " +
      "of wall time. H200's per-chip throughput outgrew NVLink 4.0 " +
      "bandwidth, so its 2× scaling sits at the bottom of NVIDIA's range.",
    suite: "E",
  },
];

// Shared scenarios catalog.  Each card has:
//   icon         — small SVG illustrating the load shape
//   role         — uppercase tagline (what the scenario reveals)
//   description  — 2 sentences in plain prose
//   spec         — key/value rows (metric / direction / setting)
//   appliesTo    — which suite letters use it (default vs. extra)
const SCENARIO_CATALOG = [
  {
    name: "accuracy",
    icon: "gate",
    role: "Quality gate",
    description:
      "MMLU subset score against the suite's baseline model. Runs before any throughput scenario; a chip that drops accuracy beyond the threshold has every other number on this suite invalidated.",
    spec: [
      { k: "Metric",    v: "MMLU score (0-100)" },
      { k: "Direction", v: "Higher is better" },
      { k: "Threshold", v: "Suite-specific baseline" },
      { k: "Cost",      v: "~5 min / chip" },
    ],
    appliesTo: { default: ["A", "B", "C", "D", "F", "G", "H", "I"], extra: [] },
  },
  {
    name: "offline",
    icon: "batch",
    role: "Peak throughput",
    description:
      "All requests submitted at once, no SLA, no concurrency cap. The pure capability number that establishes the chip's ceiling on this workload.",
    spec: [
      { k: "Metric",    v: "Aggregate tokens/sec" },
      { k: "Direction", v: "Higher is better" },
      { k: "Concurrency", v: "Unbounded (vendor-tuned)" },
      { k: "Cost",      v: "~10 to 15 min / chip" },
    ],
    appliesTo: { default: ["A", "B", "C", "D", "E", "F", "G", "H", "I"], extra: [] },
  },
  {
    name: "online",
    icon: "poisson",
    role: "SLA-bound capacity & Goodput",
    description:
      "Sweeps offered load under Poisson arrivals and reports max valid QPS (500 ms p99 TTFT), max joint-SLA QPS (TTFT + TPOT ≤ 50 ms), and Goodput tok/s.",
    spec: [
      { k: "Metric",    v: "Max QPS & Goodput tok/s" },
      { k: "Direction", v: "Higher is better" },
      { k: "SLA",       v: "TTFT p99 ≤ 500 ms · TPOT p99 ≤ 50 ms" },
      { k: "Arrivals",  v: "Poisson, vendor sweep" },
    ],
    appliesTo: { default: ["A", "B", "F", "G", "H", "I"], extra: ["C", "D"] },
  },
  {
    name: "interactive",
    icon: "single",
    role: "Single-stream latency",
    description:
      "One request in-flight at a time, no concurrency. Measures minimum TTFT and per-user interactivity (tok/s/user) powering the Landscape Pareto Frontier.",
    spec: [
      { k: "Metric",    v: "TTFT p99 & tok/s/user" },
      { k: "Direction", v: "Lower TTFT · higher tok/s/user" },
      { k: "Concurrency", v: "1 stream" },
      { k: "Streams",   v: "Many short conversations" },
    ],
    appliesTo: { default: ["F"], extra: ["A", "B", "D", "G", "H", "I"] },
  },
  {
    name: "sustained",
    icon: "longblock",
    role: "Stability under load",
    description:
      "Fixed-concurrency load held for 15 to 30 minutes. Reports the throttle ratio between the first and last 60 s windows so thermal throttling and memory fragmentation surface.",
    spec: [
      { k: "Metric",    v: "Throttle ratio (peak → end)" },
      { k: "Direction", v: "Smaller drop is better" },
      { k: "Duration",  v: "15 to 30 minutes" },
      { k: "Load",      v: "Fixed concurrency" },
    ],
    appliesTo: { default: [], extra: ["A", "B", "C", "D", "F", "G", "H"] },
  },
  {
    name: "speculative",
    icon: "spec",
    role: "Draft-assisted decode",
    description:
      "Offline workload with a 1B draft model loaded alongside the target. Reports speculative decoding acceptance rate and end-to-end speedup; tells you whether spec-decode is worth the VRAM cost.",
    spec: [
      { k: "Metric",    v: "tokens/sec + acceptance rate" },
      { k: "Direction", v: "Higher is better" },
      { k: "Draft model", v: "1B (fits beside target)" },
      { k: "Mode",      v: "Offline (no SLA)" },
    ],
    appliesTo: { default: [], extra: ["A", "D"] },
  },
  {
    name: "burst",
    icon: "burst",
    role: "KV pressure",
    description:
      "Alternates 5× steady arrival rate (short windows) with steady traffic and reports TTFT p99 during the burst. Stresses the KV cache, admission control, and warm-up paths.",
    spec: [
      { k: "Metric",    v: "TTFT p99 during burst" },
      { k: "Direction", v: "Lower is better" },
      { k: "Burst",     v: "5× steady traffic" },
      { k: "Window",    v: "Short pulses + recovery" },
    ],
    appliesTo: { default: [], extra: ["A", "B", "H"] },
  },
  {
    name: "multiturn",
    icon: "poisson",
    role: "Agent prefix caching",
    description:
      "Runs 30 coding/tool conversations × 4 sequential turns (agent_multiturn_v1) concurrently across sessions and compares Turn-0 cold TTFT vs warm cached-turn TTFT.",
    spec: [
      { k: "Metric",    v: "Prefix cache speedup (×)" },
      { k: "Direction", v: "Higher speedup is better" },
      { k: "Dataset",   v: "agent_multiturn_v1 (120 turns)" },
      { k: "Prefix",    v: "~1,200+ shared tokens/session" },
    ],
    appliesTo: { default: [], extra: ["A", "D"] },
  },
];

const DATASETS = [
  {
    name: "sharegpt_standard_v1",
    used: "A · B · C · E · G",
    prompts: "500",
    inputP50: "~280 tok",
    outputP50: "~310 tok",
    notes: "Curated to match production LLM-API traffic; token-length p99 ≈ 2,100.",
  },
  {
    name: "sharegpt_longctx_v1",
    used: "D",
    prompts: "200",
    inputP50: "~28,650 tok",
    outputP50: "≤256 tok",
    notes: "Multi-turn dialogues concatenated to push prefill past the roofline knee.",
  },
  {
    name: "sharegpt_edge_v1",
    used: "F",
    prompts: "500",
    inputP50: "~95 tok",
    outputP50: "~150 tok",
    notes: "Short single-turn prompts; keeps the edge suite bandwidth-isolated.",
  },
  {
    name: "sharegpt_swa_v1",
    used: "H",
    prompts: "100",
    inputP50: "~10,000 tok",
    outputP50: "≤256 tok",
    notes: "Tail 10K tokens of long dialogues — long enough to exceed the 4,096-token SWA window and trigger windowed attention.",
  },
  {
    name: "vlm_standard_v1",
    used: "I",
    prompts: "60",
    inputP50: "~860 tok (img+txt)",
    outputP50: "~180 tok",
    notes: "Deterministic mixed-resolution PNG + visual prompt set (40% 512×512, 40% 1024×768, 20% 1536×1024) paired with a 30-item VQA gate.",
  },
  {
    name: "agent_multiturn_v1",
    used: "A · D (multiturn)",
    prompts: "120 (30×4 turns)",
    inputP50: "~900 → 1,140 tok",
    outputP50: "≤256 tok",
    notes: "Deterministic multi-turn coding/tool sessions with shared ~1,200-token prefix context to benchmark KV prefix reuse.",
  },
];

// Tiny SVG icons keyed by scenario.icon — drawn with currentColor so they
// inherit the surrounding text colour and stay legible in both themes.
const SCN_ICONS = {
  gate: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <path d="M14 3 L23 6 L23 14 C23 19.5 19.2 23.5 14 25.5 C8.8 23.5 5 19.5 5 14 L5 6 Z"
            fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/>
      <path d="M9.5 14.5 L13 18 L19 11" fill="none" stroke="currentColor"
            stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>`,
  batch: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <rect x="4"  y="6"  width="20" height="2.6" rx="1" fill="currentColor"/>
      <rect x="4"  y="11" width="20" height="2.6" rx="1" fill="currentColor"/>
      <rect x="4"  y="16" width="20" height="2.6" rx="1" fill="currentColor"/>
      <rect x="4"  y="21" width="20" height="2.6" rx="1" fill="currentColor"/>
    </svg>`,
  poisson: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <line x1="4"  y1="22" x2="4"  y2="14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="8"  y1="22" x2="8"  y2="11" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="13" y1="22" x2="13" y2="16" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="17" y1="22" x2="17" y2="10" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="21" y1="22" x2="21" y2="14" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="25" y1="22" x2="25" y2="18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="3" y1="23" x2="26" y2="23" stroke="currentColor" stroke-width="1" opacity="0.4"/>
    </svg>`,
  single: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <line x1="3" y1="22" x2="25" y2="22" stroke="currentColor" stroke-width="1" opacity="0.4"/>
      <line x1="14" y1="22" x2="14" y2="8" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <circle cx="14" cy="6" r="2" fill="currentColor"/>
    </svg>`,
  longblock: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <rect x="3"  y="10" width="18" height="8" rx="1.5" fill="currentColor"/>
      <rect x="22" y="13" width="4"  height="5" rx="1"   fill="currentColor" opacity="0.55"/>
    </svg>`,
  spec: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <path d="M3 9 L17 9 L17 6 L25 12 L17 18 L17 15 L3 15 Z"
            fill="currentColor" opacity="0.45"/>
      <path d="M3 17 L21 17 L21 14 L26 18 L21 22 L21 20 L3 20 Z"
            fill="currentColor"/>
    </svg>`,
  burst: `
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <line x1="3"  y1="22" x2="25" y2="22" stroke="currentColor" stroke-width="1" opacity="0.4"/>
      <line x1="3"  y1="22" x2="3"  y2="18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="7"  y1="22" x2="7"  y2="18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="11" y1="22" x2="11" y2="6"  stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="15" y1="22" x2="15" y2="8"  stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="19" y1="22" x2="19" y2="18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="23" y1="22" x2="23" y2="18" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>
    </svg>`,
};

// Roofline mini-diagram.  Coordinates are hand-tuned so the eight dots
// land at roughly the right region of the spectrum for each suite.
const ROOFLINE_POINTS = [
  { letter: "F", x:  68, y: 168, label: "right" },  // far left, bandwidth-bound, smallest model
  { letter: "A", x: 102, y: 132, label: "right" },  // bandwidth-bound, 8B decode
  { letter: "G", x: 118, y: 122, label: "right" },  // MoE, similar region as A
  { letter: "B", x: 138, y:  96, label: "left"  },  // 70B multi-chip
  { letter: "C", x: 168, y:  68, label: "left"  },  // quantization, transition
  { letter: "E", x: 192, y:  56, label: "right" },  // scaling, near the knee
  { letter: "H", x: 220, y:  62, label: "right" },  // SWA long-context, KV capped
  { letter: "D", x: 268, y:  56, label: "left"  },  // compute-bound long context
];

export function render({ el }) {
  el.innerHTML = `
    <section class="hero suites-hero">
      <h1>${_i('suites.hero.title')}</h1>
      <p class="hero-sub">${_i('suites.hero.sub')}</p>
      <div class="hero-cta">
        <a class="btn primary" href="#/rankings">${_i('suites.hero.cta1')}</a>
        <a class="btn" href="${GH_BASE}/tree/main/suites" target="_blank" rel="noopener">${_i('suites.hero.cta2')}</a>
      </div>
    </section>

    <section class="section">
      <div class="section-header section-header--stacked">
        <div class="section-title">
          <span class="eyebrow">${_i('suites.s1.eyebrow')}</span>
          <h2>${_i('suites.s1.title')}</h2>
        </div>
      </div>

      <div class="why-grid">
        <div class="why-prose">
          <p class="why-lead">
            <strong>${_i('suites.s1.lead')}</strong>
          </p>
          <p>${_i('suites.s1.body')}</p>
          <details class="why-prose-more">
            <summary>
              <span class="why-more-show">${_i('suites.readMore')}</span>
              <span class="why-more-hide">${_i('suites.showLess')}</span>
            </summary>
            <p>${_i('suites.rooflineDetails1')}</p>
            <p>${_i('suites.rooflineDetails2')}</p>
          </details>
        </div>
        ${renderRoofline()}
      </div>

      <div class="inversion-grid">
        ${INVERSION_CARDS.map(renderInversion).join("")}
      </div>
    </section>

    <section class="section">
      <div class="section-header section-header--stacked">
        <div class="section-title">
          <span class="eyebrow">${_i('suites.s2.eyebrow')}</span>
          <h2>${_i('suites.s2.title')}</h2>
        </div>
      </div>
      <p class="section-lede">${_i('suites.s2.lede')}</p>
      <ul class="scn-catalog">
        ${SCENARIO_CATALOG.map(renderScenarioCard).join("")}
      </ul>
    </section>

    <section class="section">
      <div class="section-header section-header--stacked">
        <div class="section-title">
          <span class="eyebrow">${_i('suites.s3.eyebrow')}</span>
          <h2>${_i('suites.s3.title')}</h2>
        </div>
      </div>
      <p class="section-lede">
        ${_i('suites.s3.lede')}
      </p>
      <div class="suite-tracks-note" style="margin:0 0 1.25rem;padding:0.9rem 1.1rem;border-radius:10px;border:1px solid var(--border);background:var(--bg-subtle);font-size:0.86rem;line-height:1.6;color:var(--fg-muted);">
        ${(typeof window._lang === "function" && window._lang() === "cn")
          ? `<strong style="color:var(--fg-strong)">固定 8 套负载 × 模型代际轨道（Model Tracks）：</strong>每个 Suite 锁定一套负载特征（提示词分布、并发梯度与 500ms SLA），而模型会随社区演进在 Suite 内划分轨道——<strong style="color:var(--fg)">经典轨（Classic）</strong>保留 Llama-3-8B / Qwen2.5-0.5B 等历史跨芯片可比基线，<strong style="color:var(--accent)">2026 新轨</strong>引入 Qwen3.8-27B / Qwen3-0.6B 等新模型，各轨道独立排榜、绝不混比。`
          : `<strong style="color:var(--fg-strong)">8 Fixed Workload Regimes × Model Tracks:</strong> Each suite pins a workload contract (prompt shape, concurrency sweep, and 500 ms SLA) while evolving models via tracks inside the suite — <strong style="color:var(--fg)">Classic</strong> tracks preserve longitudinal cross-hardware baselines (Llama-3-8B, Qwen2.5-0.5B) and <strong style="color:var(--accent)">2026</strong> tracks evaluate newer models (Qwen3.8-27B, Qwen3-0.6B) on separate, never-mixed leaderboards.`}
      </div>
      <div class="suite-spec-list">
        ${SUITE_ORDER.map(renderSuiteSpec).join("")}
      </div>
    </section>

    <section class="section">
      <div class="section-header section-header--stacked">
        <div class="section-title">
          <span class="eyebrow">${_i('suites.s4.eyebrow')}</span>
          <h2>${_i('suites.s4.title')}</h2>
        </div>
      </div>
      <p class="section-lede">${_i('suites.s4.lede')}</p>
      <div class="dataset-table">
        <div class="dataset-row dataset-row--head">
          <span>${_i('suites.dataset')}</span>
          <span>${_i('suites.usedBy')}</span>
          <span>${_i('suites.prompts')}</span>
          <span>${_i('suites.inputP50')}</span>
          <span>${_i('suites.outputP50')}</span>
          <span class="dt-notes">${_i('suites.why')}</span>
        </div>
        ${DATASETS.map(renderDataset).join("")}
      </div>
    </section>

    <section class="section submit-section">
      <div class="submit-card">
        <span class="eyebrow">${_i('suites.s5.eyebrow')}</span>
        <h2 class="submit-title">${_i('suites.s5.title')}</h2>
        <p class="submit-body">${_i('suites.s5.body')}</p>
        <div class="submit-cta">
          <a class="btn primary" href="${GH_BASE}/discussions/new?category=ideas"
             target="_blank" rel="noopener">${_i('suites.s5.cta')}</a>
          <a class="btn" href="${GH_BASE}/blob/main/CONTRIBUTING.md"
             target="_blank" rel="noopener">${_i('contribute.guide')}</a>
        </div>
      </div>
    </section>
  `;

  // Wire up smooth scroll for the scenario catalog's "Used by" suite-letter
  // chips.  These use #suite-X anchors, but the SPA hash router would
  // otherwise interpret the click as a route change.  Intercept here and
  // scroll the matching <article id="suite-X"> into view.
  //
  // Use a once-attach guard: the router rebuilds the view's innerHTML on
  // each visit, but the listener is on `el` itself and would accumulate
  // across re-renders without this flag.
  if (!el.__suitesScrollAttached) {
    el.addEventListener("click", (ev) => {
      const a = ev.target.closest(".scn-suite-letter");
      if (!a) return;
      const href = a.getAttribute("href") || "";
      if (!href.startsWith("#suite-")) return;
      ev.preventDefault();
      const id = href.slice(1);
      const target = el.querySelector(`#${CSS.escape(id)}`);
      if (!target) return;
      target.scrollIntoView({ behavior: "smooth", block: "start" });
      // Brief highlight so the user sees which card they landed on.
      target.classList.remove("suite-spec--flash");
      // Force reflow so the animation restarts when re-clicked.
      void target.offsetWidth;
      target.classList.add("suite-spec--flash");
    });
    el.__suitesScrollAttached = true;
  }

  // Default the methodology "${_i('suites.readMore')}" disclosure based
  // on viewport width: desktop readers see the whole essay up front,
  // mobile readers see the opening paragraph + an opt-in expander so
  // the rest of the page stays reachable without a long scroll.  Pure
  // mount-time decision — we don't react to viewport changes since
  // toggling `open` mid-read would yank the user's scroll position.
  for (const det of el.querySelectorAll(".why-prose-more")) {
    const isDesktop = typeof window.matchMedia === "function"
      && window.matchMedia("(min-width: 880px)").matches;
    det.open = isDesktop;
  }
}

function renderRoofline() {
  const dots = ROOFLINE_POINTS.map((p) => {
    const labelDx = p.label === "left" ? -10 : 10;
    const textAnchor = p.label === "left" ? "end" : "start";
    return `
      <g class="rfl-dot" data-suite="${esc(p.letter)}">
        <circle cx="${p.x}" cy="${p.y}" r="7"/>
        <text x="${p.x + labelDx}" y="${p.y + 3.5}" class="rfl-letter" text-anchor="${textAnchor}">${esc(p.letter)}</text>
      </g>
    `;
  }).join("");
  return `
    <aside class="roofline-diagram" aria-label="Roofline diagram of AccelMark suites">
      <span class="eyebrow roofline-eyebrow">Roofline</span>
      <svg class="roofline-svg" viewBox="0 0 340 220" xmlns="http://www.w3.org/2000/svg" role="img">
        <!-- axes -->
        <line x1="40" y1="190" x2="320" y2="190" class="rfl-axis"/>
        <line x1="40" y1="20"  x2="40"  y2="190" class="rfl-axis"/>

        <!-- roofline (bandwidth-bound slope → compute-bound ceiling) -->
        <path d="M 40 178 L 190 50 L 320 50" class="rfl-roof"/>

        <!-- region annotations -->
        <text x="58"  y="116" class="rfl-region rfl-region--bw">bandwidth-bound</text>
        <text x="200" y="42"  class="rfl-region rfl-region--cp">compute-bound</text>

        <!-- knee marker -->
        <line x1="190" y1="50" x2="190" y2="190" class="rfl-knee"/>
        <text x="194" y="200" class="rfl-knee-label">roofline knee</text>

        ${dots}

        <!-- axis labels -->
        <text x="42"  y="14"  class="rfl-axis-label">throughput</text>
        <text x="320" y="208" class="rfl-axis-label" text-anchor="end">arithmetic intensity →</text>
      </svg>
      <p class="roofline-caption">
        ${_i('suites.rooflineCaption')}
      </p>
    </aside>
  `;
}

function renderInversion(card) {
  return `
    <article class="inversion-card" data-suite="${esc(card.suite)}">
      <span class="eyebrow">${esc(_i('suites.inversion.' + card.suite + '.eyebrow'))}</span>
      <h3>${esc(_i('suites.inversion.' + card.suite + '.title'))}</h3>
      <p>${esc(_i('suites.inversion.' + card.suite + '.body'))}</p>
    </article>
  `;
}

function renderScenarioCard(scn) {
  const defaults = scn.appliesTo.default || [];
  const extras   = scn.appliesTo.extra   || [];
  const icon = SCN_ICONS[scn.icon] || "";
  return `
    <li class="scn-card">
      <header class="scn-card-head">
        <span class="scn-icon" aria-hidden="true">${icon}</span>
        <div class="scn-card-id">
          <h3 class="scn-card-name">${esc(scn.name)}</h3>
          <span class="scn-card-role">${esc(_i('suites.scenario.' + scn.name + '.role', scn.role))}</span>
        </div>
      </header>
      <p class="scn-card-desc">${esc(_i('suites.scenario.' + scn.name + '.desc'))}</p>
      <dl class="scn-card-spec">
        ${scn.spec.map((row) => `
          <div class="scn-spec-row">
            <dt>${esc(_i('suites.spec.' + row.k, row.k))}</dt>
            <dd>${esc(row.k === 'Direction' ? _i('suites.spec.Direction.' + row.v) : row.v)}</dd>
          </div>
        `).join("")}
      </dl>
      <div class="scn-card-applies">
        <span class="scn-applies-label">${_i('suites.usedBy')}</span>
        <span class="scn-applies-letters">
          ${defaults.map((l) => `<a class="scn-suite-letter" data-suite="${esc(l)}" href="#suite-${esc(l)}">${esc(l)}</a>`).join("")}
          ${extras.length && defaults.length ? `<span class="scn-applies-sep">·</span>` : ""}
          ${extras.map((l) => `<a class="scn-suite-letter scn-suite-letter--extra" data-suite="${esc(l)}" href="#suite-${esc(l)}">${esc(l)}</a>`).join("")}
        </span>
        ${extras.length ? `<span class="scn-applies-note">${defaults.length ? "extras" : "all extra"}</span>` : ""}
      </div>
    </li>
  `;
}

function renderSuiteSpec(suiteId) {
  const meta = SUITE_META[suiteId];
  if (!meta) return "";
  const facts = suiteFacts(suiteId);
  const finding = SUITE_FINDINGS[suiteId];
  const wl = meta.workload || {};
  const scenarios = meta.scenarios || [];

  const directionLabel = meta.primary.direction === "asc"
    ? "Lower is better"
    : "Higher is better";

  const leaderScenarios = scenarios.filter((s) => s.metric);
  const tracks = tracksForSuite(suiteId);
  const zh = typeof window._lang === "function" && window._lang() === "cn";

  return `
    <article class="suite-spec" data-suite="${esc(meta.letter)}" id="suite-${esc(meta.letter)}">
      <header class="suite-spec-head">
        <span class="suite-spec-letter">${esc(meta.letter)}</span>
        <div class="suite-spec-title">
          <span class="eyebrow">Suite ${esc(meta.letter)}</span>
          <h3>${esc(_i('suite.' + suiteId + '.title', meta.title))}</h3>
          <p class="suite-spec-tagline">${esc(_i('suite.' + suiteId + '.tagline', meta.tagline))}</p>
        </div>
        <span class="suite-spec-metric">
          <span class="metric-label">${esc(meta.primary.label)}</span>
          <span class="metric-direction">${esc(directionLabel)}</span>
        </span>
      </header>

      <div class="suite-spec-body">
        <div class="suite-intro-row">
          ${meta.description ? `<p class="suite-spec-intro">${esc(_i('suite.' + suiteId + '.desc'))}</p>` : `<div></div>`}
          ${finding ? `
            <aside class="suite-finding suite-finding--side">
              <span class="finding-eyebrow">${_i('suites.concreteFinding')}</span>
              <p class="finding-headline">${esc(_i('suite.' + suiteId + '.finding.headline', finding.headline))}</p>
              <p class="finding-body">${esc(_i('suite.' + suiteId + '.finding', finding.body))}</p>
            </aside>
          ` : ""}
        </div>

        <ul class="spec-strip">
          <li><span class="strip-k">${_i('suites.wlModel')}</span><span class="strip-v">${esc(shortModel(wl.model) || "-")}</span></li>
          <li><span class="strip-k">${_i('suites.wlChips')}</span><span class="strip-v">${esc(wl.chips || "-")}</span></li>
          <li><span class="strip-k">${_i('suites.wlPrecision')}</span><span class="strip-v">${esc(wl.precision || "-")}</span></li>
          <li><span class="strip-k">${_i('suites.wlDataset')}</span><span class="strip-v"><code>${esc(wl.dataset || "-")}</code></span></li>
          <li><span class="strip-k">${_i('suites.wlTokens')}</span><span class="strip-v tnum">${esc(wl.inputTokens || "-")} / ${esc(wl.outputTokens || "-")}</span></li>
          <li><span class="strip-k">${_i('suites.coverage')}</span><span class="strip-v tnum">${fmtNum(facts.submissions)} results &middot; ${fmtNum(facts.chips)} chips</span></li>
        </ul>

        ${tracks.length > 1 ? `
          <div class="suite-scns" style="margin-top:0.65rem;">
            <span class="suite-scns-label">${zh ? "模型轨道" : "Model Tracks"}</span>
            <ul class="suite-scns-list">
              ${tracks.map((tr) => `
                <li>
                  <a class="scn-pill ${tr.track_id !== "default" ? "scn-default" : "scn-extra"}"
                     href="${esc(buildHash("/rankings", { suite: tr.suite_id }))}"
                     style="text-decoration:none;">
                    ${esc(tr.label)}
                    <span class="scn-extra-tag">${tr.track_id !== "default" ? (zh ? "2026 新轨" : "2026") : (zh ? "经典" : "Classic")} · ${fmtNum(tr.count)}</span>
                  </a>
                </li>
              `).join("")}
            </ul>
          </div>
        ` : ""}

        <div class="suite-scns">
          <span class="suite-scns-label">${_i('suites.protocols')}</span>
          <ul class="suite-scns-list">
            ${scenarios.map((s) => `
              <li class="scn-pill ${s.isExtra ? "scn-extra" : "scn-default"}" title="${esc(s.isExtra ? _i('suites.extraProtocol') : _i('suites.defaultProtocol'))}">
                ${esc(s.name)}${s.isExtra ? `<span class="scn-extra-tag">${_i('suites.extra')}</span>` : ""}
              </li>
            `).join("")}
          </ul>
        </div>

        ${leaderScenarios.length ? `
          <div class="suite-leaders">
            <span class="suite-leaders-label">${_i('suites.currentLeaders')}</span>
            <ul class="leader-list">
              ${leaderScenarios.map((s) => renderLeaderRow(suiteId, s)).join("")}
            </ul>
          </div>
        ` : ""}

        <div class="suite-spec-cta">
          <a class="btn primary small"
             href="${esc(buildHash("/rankings", { suite: suiteId }))}">
            ${_i('suites.openResults')}
          </a>
          <a class="btn small"
             href="${GH_BASE}/blob/main/suites/${esc(suiteId)}/suite.json"
             target="_blank" rel="noopener">
            ${_i('suites.viewJson')}
          </a>
        </div>
      </div>
    </article>
  `;
}

function renderLeaderRow(suiteId, scn) {
  const row = bestRowByMetric(suiteId, scn.metric.key, scn.metric.direction);
  const pillClass = scn.isExtra ? "scn-extra" : "scn-default";
  if (!row) {
    return `
      <li class="leader-row leader-row--empty">
        <span class="scn-pill ${pillClass}">${esc(scn.name)}</span>
        <span class="leader-empty">${_i('suites.noSubmissions')}</span>
      </li>
    `;
  }
  const val = formatScnMetric(row[scn.metric.key], scn.metric);
  return `
    <li class="leader-row">
      <span class="scn-pill ${pillClass}">${esc(scn.name)}</span>
      <a class="leader-chip"
         href="${esc(buildHash("/rankings", { suite: suiteId }))}"
         title="View ${esc(scn.name)} results">
        <span class="leader-vendor" data-vendor="${esc(row.vendor)}"></span>
        <span class="leader-chip-name">${esc(row._chip_label)}</span>
      </a>
      <span class="leader-val tnum">${esc(val)}</span>
    </li>
  `;
}

function formatScnMetric(value, m) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "-";
  const scale = m.scale || 1;
  const decimals = m.decimals != null
    ? m.decimals
    : Math.abs(value * scale) >= 100 ? 0 : 1;
  const num = (value * scale).toLocaleString("en-US", {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
  return m.unit ? `${num} ${m.unit}` : num;
}

function renderDataset(d) {
  return `
    <div class="dataset-row">
      <span class="dt-name"><code>${esc(d.name)}</code></span>
      <span class="dt-used">${esc(d.used)}</span>
      <span class="dt-count tnum">${esc(d.prompts)}</span>
      <span class="dt-in tnum">${esc(d.inputP50)}</span>
      <span class="dt-out tnum">${esc(d.outputP50)}</span>
      <span class="dt-notes">${esc(_i('suites.dataset.' + d.name + '.notes'))}</span>
    </div>
  `;
}
