"use client";

interface ColumnChartProps {
  data: number[];
  currentIdx: number;
  color?: string;
  currentColor?: string;
  futureColor?: string;
  height?: number;
  zoned?: boolean;
}

function zoneColor(ratio: number): string {
  if (ratio < 0.35) return "#2dd4bf";
  if (ratio < 0.6) return "#86efac";
  if (ratio < 0.82) return "#fbbf24";
  return "#f87171";
}

export default function ColumnChart({
  data,
  currentIdx,
  color = "#2dd4bf",
  currentColor = "#ffffff",
  futureColor = "rgba(255,255,255,0.09)",
  height = 56,
  zoned = false,
}: ColumnChartProps) {
  if (!data.length) return null;

  // at most 120 bars so the chart stays legible
  const MAX = 120;
  let bars = data;
  let idx = currentIdx;
  if (data.length > MAX) {
    const step = data.length / MAX;
    bars = Array.from({ length: MAX }, (_, i) => {
      const lo = Math.floor(i * step);
      const hi = Math.min(Math.floor((i + 1) * step), data.length);
      let sum = 0;
      for (let j = lo; j < hi; j++) sum += data[j];
      return sum / (hi - lo);
    });
    idx = Math.round((currentIdx / data.length) * MAX);
  }

  const maxVal = Math.max(...bars, 0.001);
  const n = bars.length;
  const BW = 3;
  const GAP = 1;
  const W = n * (BW + GAP);

  return (
    <div style={{ width: "100%", height, overflow: "hidden" }}>
      <svg
        width="100%"
        height="100%"
        viewBox={`0 0 ${W} ${height}`}
        preserveAspectRatio="none"
        style={{ display: "block" }}
      >
        {bars.map((v, i) => {
          const bh = Math.max(2, (v / maxVal) * (height - 3));
          const x = i * (BW + GAP);
          const y = height - bh;
          const isFuture = i > idx;
          const isCurrent = i === idx;
          const ratio = v / maxVal;

          let fill: string;
          if (isFuture) fill = futureColor;
          else if (isCurrent) fill = currentColor;
          else if (zoned) fill = zoneColor(ratio);
          else fill = color;

          return (
            <rect
              key={i}
              x={x + 0.5}
              y={y}
              width={BW - 1}
              height={bh}
              rx={1}
              fill={fill}
              opacity={isFuture ? 1 : isCurrent ? 1 : 0.72}
            />
          );
        })}
      </svg>
    </div>
  );
}
