"use client";
import { useState, useRef, useCallback } from "react";
import type { SimulationData } from "@/lib/types";

// algo descs
const ALGORITHMS = [
  {
    id: "single_rover",
    label: "Single Rover",
    tag: "Tier 1 · Baseline",
    desc: "One ground rover executes a systematic boustrophedon zigzag sweep; all other agents wait. True single-robot deterministic baseline — serial, no coordination.",
  },
  {
    id: "greedy_nearest",
    label: "Greedy Nearest",
    tag: "Tier 1 · Baseline",
    desc: "Every rover Dijkstra-targets its nearest science cell or frontier independently. Scouts fan out to unexplored frontiers and broadcast discoveries. Relays bridge connectivity. Honest N-agent greedy lower bound.",
  },
  {
    id: "aco",
    label: "ACO",
    tag: "Tier 2 · Pheromone",
    desc: "Scout-directed two-pheromone ACO. Scouts deposit attraction pheromone at unexplored cells (fast decay). Rovers probabilistically follow attraction and avoid visited-trail pheromone. Relays amplify snapshots beyond comms range.",
  },
  {
    id: "market",
    label: "Market",
    tag: "Tier 2 · Auction",
    desc: "Role-differentiated auction: science tasks bid by rovers only; frontier tasks compete between scouts (3× speed bonus) and rovers. Spatial exclusion zones (r=6) prevent clumping. Re-auctions every 25 steps or on failure.",
  },
  {
    id: "ares",
    label: "ARES",
    tag: "Tier 3 · Novel",
    desc: "Adaptive Role-aware Exploration Strategy. Voronoi territory partitioning, Jaccard-triggered replanning (δ=0.25), science urgency weighting, entropy-augmented information gain Î=I+λH, and targeted unicast scout→rover recruitment.",
  },
  {
    id: "hermes",
    label: "HERMES",
    tag: "Tier 3 · Novel",
    desc: "Heterogeneous Exploration with Reinforcement-Modified Evaluation Strategy. Soft Q-value blending over 10 profiles, 7-dim state, composite shaped reward, prioritised experience replay with TD-error priorities, adaptive temperature annealing τ: 0.5→0.1.",
  },
] as const;

const TERRAINS = [
  {
    id: "open_plain",
    label: "Open Plain",
    tag: "Easy",
    desc: "Elysium Planitia-inspired. ~75% flat regolith, sparse rocks, 2 shallow craters.",
  },
  {
    id: "rocky_highland",
    label: "Rocky Highland",
    tag: "Medium",
    desc: "Jezero Crater-inspired. ~40% rocky/boulder fields, 4 craters, moderate slopes.",
  },
  {
    id: "crater_complex",
    label: "Crater Complex",
    tag: "Hard",
    desc: "Southern Highlands-inspired. ~35% impassable, 8 large craters, steep escarpments.",
  },
] as const;

type AlgorithmId = (typeof ALGORITHMS)[number]["id"];
type TerrainId = (typeof TERRAINS)[number]["id"];

// Command tokeniser
type Token = { text: string; cls: string };

function tokeniseCommand(
  algo: AlgorithmId,
  terrain: TerrainId,
  nAgents: number,
  failRate: number,
  seed: number,
  maxSteps: number,
): Token[][] {
  const lines: Token[][] = [];
  lines.push([
    { text: "python ", cls: "text-white/30" },
    { text: "swarm-core/src/experiments/export_viz_data.py", cls: "text-white/80" },
    { text: " \\", cls: "text-white/10" },
  ]);
  const args: [string, string][] = [
    ["--algorithm", algo],
    ["--terrain", terrain],
    ["--n-agents", String(nAgents)],
    ["--failure-rate", failRate.toFixed(2)],
    ["--seed", String(seed)],
    ["--max-steps", String(maxSteps)],
  ];
  args.forEach(([flag, val], i) => {
    const last = i === args.length - 1;
    lines.push([
      { text: "  ", cls: "text-white/10" },
      { text: flag, cls: "text-teal-400" },
      { text: " ", cls: "text-white/10" },
      { text: val, cls: "text-yellow-300" },
      ...(last ? [] : [{ text: " \\", cls: "text-white/10" }]),
    ]);
  });
  return lines;
}

function SectionLabel({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-3 mb-3">
      <span className="font-mono text-[10px] text-white/10 whitespace-nowrap">{children}</span>
      <span className="flex-1 h-px bg-white/[0.07]" />
    </div>
  );
}

function Chip({
  label,
  sub,
  selected,
  onClick,
}: {
  label: string;
  sub: string;
  selected: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={[
        "flex flex-col gap-1 p-3.5 rounded-md text-left transition-all duration-150 cursor-pointer",
        "border",
        selected
          ? "border-teal-400/30 bg-teal-400/[0.04]"
          : "border-white/[0.05] hover:border-white/[0.1] hover:bg-white/[0.02]",
      ].join(" ")}
    >
      <span
        className={`font-sans text-xs tracking-tight transition-colors duration-150 ${selected ? "text-white/80" : "text-white/30"}`}
      >
        {label}
      </span>
      <span
        className={`font-mono text-[10px] transition-colors duration-150 ${selected ? "text-teal-400" : "text-white/10"}`}
      >
        {sub}
      </span>
    </button>
  );
}

// Stepper

function StepBtn({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      className="w-6 h-6 flex items-center justify-center font-mono text-base text-white/30 hover:text-white/80 transition-colors duration-100 cursor-pointer shrink-0"
    >
      {children}
    </button>
  );
}

function Stepper({
  label,
  value,
  min,
  max,
  step,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
}) {
  const [foc, setFoc] = useState(false);
  return (
    <div className="flex items-center justify-between py-2.5 border-b border-white/[0.07]">
      <span className="font-sans text-[11px] text-white/30 tracking-wide">{label}</span>
      <div className="flex items-center gap-1.5">
        <StepBtn onClick={() => onChange(Math.max(min, +(value - step).toFixed(4)))}>−</StepBtn>
        <input
          type="number"
          value={value}
          min={min}
          max={max}
          step={step}
          onFocus={() => setFoc(true)}
          onBlur={() => setFoc(false)}
          onChange={(e) => {
            const v = parseFloat(e.target.value);
            if (!isNaN(v)) onChange(Math.min(max, Math.max(min, v)));
          }}
          className={[
            "bg-transparent rounded font-mono text-xs text-white/80 text-right outline-none",
            "w-[72px] py-1 px-2 border transition-colors duration-150",
            "lp-no-spin",
            foc ? "border-teal-400/40" : "border-white/[0.07]",
          ].join(" ")}
        />
        <StepBtn onClick={() => onChange(Math.min(max, +(value + step).toFixed(4)))}>+</StepBtn>
      </div>
    </div>
  );
}

// Mission summary pre start
function MissionSummary({
  algo,
  terrain,
  nAgents,
  failRate,
  seed,
  maxSteps,
}: {
  algo: AlgorithmId;
  terrain: TerrainId;
  nAgents: number;
  failRate: number;
  seed: number;
  maxSteps: number;
}) {
  const algoData = ALGORITHMS.find((a) => a.id === algo)!;
  const terrainData = TERRAINS.find((t) => t.id === terrain)!;

  const params = [
    { label: "Terrain", value: terrainData.label },
    { label: "Agents", value: String(nAgents) },
    {
      label: "Failure",
      value: `${(failRate * 100).toFixed(0)}%`,
      accent: failRate > 0 ? "text-red-400" : "text-white/60",
    },
    { label: "Seed", value: String(seed) },
    { label: "Steps", value: String(maxSteps) },
  ];

  return (
    <div className="rounded-md border border-white/[0.07] bg-white/[0.015] p-5 flex flex-col gap-5">
      <div className="flex flex-col gap-1.5">
        <div className="flex items-baseline gap-3">
          <span
            className="font-sans text-2xl text-white/80 tracking-tight leading-none"
            style={{ fontWeight: 300 }}
          >
            {algoData.label}
          </span>
          <span className="font-mono text-[10px] text-teal-400 ">{algoData.tag}</span>
        </div>
        <p className="font-sans text-[12px] text-white/30 leading-relaxed">{algoData.desc}</p>
      </div>

      <div className="h-px bg-white/[0.07]" />

      <div className="grid grid-cols-5 gap-x-4 gap-y-0">
        {params.map(({ label, value, accent }) => (
          <div key={label} className="flex flex-col gap-1.5">
            <span className="font-mono text-[9px] text-white/20 ">{label}</span>
            <span
              className={`font-sans text-lg leading-none tracking-tight ${accent ?? "text-white/60"}`}
              style={{ fontWeight: 300 }}
            >
              {value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function GhostBtn({
  onClick,
  children,
  active,
}: {
  onClick: () => void;
  children: React.ReactNode;
  active?: boolean;
}) {
  return (
    <button
      onClick={onClick}
      className={[
        "flex items-center gap-1.5 px-4 py-2 rounded font-sans text-[11px] border transition-all duration-150 cursor-pointer",
        active
          ? "border-teal-400/30 text-teal-400"
          : "border-white/[0.07] text-white/30 hover:border-white/[0.15] hover:text-white/70",
      ].join(" ")}
    >
      {children}
    </button>
  );
}

function AccentBtn({ onClick, children }: { onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      className="flex items-center gap-1.5 px-4 py-2 rounded font-sans text-[11px] border border-teal-400/25 text-teal-400 hover:border-teal-400/50 hover:bg-teal-400/[0.06] transition-all duration-150 cursor-pointer"
    >
      {children}
    </button>
  );
}

// SVG icons
const ArrowIcon = () => (
  <svg
    width="11"
    height="11"
    viewBox="0 0 16 16"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.6"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <path d="M3 8h10M9 4l4 4-4 4" />
  </svg>
);
const CopyIcon = () => (
  <svg
    width="12"
    height="12"
    viewBox="0 0 16 16"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.5"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <rect x="5" y="5" width="9" height="9" rx="1.5" />
    <path d="M11 5V3.5A1.5 1.5 0 0 0 9.5 2h-6A1.5 1.5 0 0 0 2 3.5v6A1.5 1.5 0 0 0 3.5 11H5" />
  </svg>
);
const CheckIcon = () => (
  <svg
    width="12"
    height="12"
    viewBox="0 0 16 16"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <path d="M3 8l3.5 3.5L13 4.5" />
  </svg>
);

export default function LandingPage({
  onDataLoaded,
}: {
  onDataLoaded: (d: SimulationData) => void;
}) {
  const [algo, setAlgo] = useState<AlgorithmId>("ares");
  const [terrain, setTerrain] = useState<TerrainId>("rocky_highland");
  const [nAgents, setNAgents] = useState(20);
  const [failRate, setFailRate] = useState(0.0);
  const [seed, setSeed] = useState(42);
  const [maxSteps, setMaxSteps] = useState(300);
  const [copied, setCopied] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const cmdLines = tokeniseCommand(algo, terrain, nAgents, failRate, seed, maxSteps);

  const handleCopy = useCallback(async () => {
    const flat = cmdLines
      .map((l) => l.map((t) => t.text).join(""))
      .join("\n")
      .replace(/ \\\n  /g, " ");
    await navigator.clipboard.writeText(flat);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }, [cmdLines]);

  const handleFile = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        try {
          onDataLoaded(JSON.parse(ev.target?.result as string) as SimulationData);
        } catch {
          alert("Invalid simulation JSON.");
        }
      };
      reader.readAsText(file);
    },
    [onDataLoaded],
  );

  return (
    <>
      <style>{`
        .lp-no-spin::-webkit-inner-spin-button,
        .lp-no-spin::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }
        .lp-no-spin { -moz-appearance: textfield; }
      `}</style>

      <div className="w-screen h-screen bg-[#050709] grid grid-cols-1 lg:grid-cols-2 overflow-hidden lg:overflow-hidden">
        {/* Left panel*/}
        <div
          className="
          flex flex-col justify-start lg:justify-end
          px-7 pt-12 pb-10
          lg:px-14 lg:pt-0 lg:pb-13
          border-b lg:border-b-0 lg:border-r border-white/[0.07]
          overflow-hidden
        "
        >
          <div>
            <p className="font-mono text-[10px] text-white/40 mb-5">By Charlie Piper</p>
            <h1
              className="font-sans font-light text-white/80 leading-[1.05] tracking-[-0.04em] mb-10"
              style={{ fontSize: "clamp(36px, 4.5vw, 64px)" }}
            >
              Swarm
              <br />
              simulator.
            </h1>

            <div className="grid grid-cols-2 gap-x-8">
              {[
                { label: "Algorithms", value: "6 policies" },
                { label: "Terrains", value: "3 profiles" },
                { label: "Framework", value: "Python / Next.js" },
                { label: "Year", value: "2025 / 2026" },
                { label: "Agents", value: "Up to 100 rovers" },
                { label: "Metrics", value: "Coverage · Comm · Efficiency" },
              ].map(({ label, value }) => (
                <div key={label} className="py-3 border-t border-white/[0.07]">
                  <div className="font-mono text-[9px] text-white/10  mb-1">{label}</div>
                  <div className="font-sans text-xs text-white/30">{value}</div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Right panel */}
        <div className="overflow-y-auto px-7 py-10 lg:px-12 lg:py-13 flex flex-col gap-9">
          {/* algo selection */}
          <section>
            <SectionLabel>Algorithm</SectionLabel>
            <div className="grid grid-cols-2 gap-1.5">
              {ALGORITHMS.map((a) => (
                <Chip
                  key={a.id}
                  label={a.label}
                  sub={a.tag}
                  selected={algo === a.id}
                  onClick={() => setAlgo(a.id)}
                />
              ))}
            </div>
          </section>

          {/* terrain selection */}
          <section>
            <SectionLabel>Terrain</SectionLabel>
            <div className="grid grid-cols-3 gap-1.5 sm:grid-cols-3">
              {TERRAINS.map((t) => (
                <Chip
                  key={t.id}
                  label={t.label}
                  sub={t.tag}
                  selected={terrain === t.id}
                  onClick={() => setTerrain(t.id)}
                />
              ))}
            </div>
          </section>

          {/* Parameter selection */}
          <section>
            <SectionLabel>Parameters</SectionLabel>
            <Stepper
              label="Agents"
              value={nAgents}
              min={1}
              max={100}
              step={1}
              onChange={setNAgents}
            />
            <Stepper
              label="Failure rate"
              value={failRate}
              min={0}
              max={1}
              step={0.05}
              onChange={setFailRate}
            />
            <Stepper label="Seed" value={seed} min={0} max={9999} step={1} onChange={setSeed} />
            <Stepper
              label="Max steps"
              value={maxSteps}
              min={50}
              max={2000}
              step={50}
              onChange={setMaxSteps}
            />
          </section>

          {/* Command to copy paste */}
          <section className="mt-auto -mx-7 lg:-mx-12 -mb-10 lg:-mb-13 px-7 lg:px-12 pt-8 pb-10 lg:pb-13 bg-white/3 border-t border-white/6">
            {/* mission summary */}
            <section className="mb-20">
              <SectionLabel>Mission profile</SectionLabel>
              <MissionSummary
                algo={algo}
                terrain={terrain}
                nAgents={nAgents}
                failRate={failRate}
                seed={seed}
                maxSteps={maxSteps}
              />
            </section>
            <SectionLabel>Command</SectionLabel>
            <pre className="font-mono text-[11px] leading-[1.85] rounded-md border border-white/[0.07] bg-white/[0.02] p-4 mb-3 whitespace-pre-wrap break-all">
              {cmdLines.map((tokens, li) => (
                <span key={li} className="block">
                  {tokens.map((tok, ti) => (
                    <span key={ti} className={tok.cls}>
                      {tok.text}
                    </span>
                  ))}
                </span>
              ))}
            </pre>
            <div className="flex gap-2 flex-wrap">
              <GhostBtn onClick={handleCopy} active={copied}>
                {copied ? <CheckIcon /> : <CopyIcon />}
                {copied ? "Copied" : "Copy"}
              </GhostBtn>
              <AccentBtn onClick={() => fileRef.current?.click()}>
                Load result JSON <ArrowIcon />
              </AccentBtn>
            </div>
          </section>
        </div>
      </div>

      <input ref={fileRef} type="file" accept=".json" className="hidden" onChange={handleFile} />
    </>
  );
}
