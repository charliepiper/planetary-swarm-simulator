"use client";
import { ReactNode, CSSProperties } from "react";

interface GlassPanelProps {
  children: ReactNode;
  className?: string;
  title?: string;
  label?: string;
  style?: CSSProperties;
  noPad?: boolean;
}

export const GLASS_STYLE: CSSProperties = {
  background: "rgba(6, 9, 16, 0.65)",
  backdropFilter: "blur(18px)",
  WebkitBackdropFilter: "blur(18px)",
  border: "1px solid rgba(255,255,255,0.08)",
};

// gives see through effect to panels
export default function GlassPanel({
  children,
  className = "",
  title,
  label,
  style,
  noPad,
}: GlassPanelProps) {
  const heading = label ?? title;
  return (
    <div className={`rounded-lg overflow-hidden ${className}`} style={{ ...GLASS_STYLE, ...style }}>
      {heading && (
        <div
          className="px-3 py-1.5 font-sans text-xs uppercase"
          style={{
            color: "rgba(255,255,255,0.22)",
            borderBottom: "1px solid rgba(255,255,255,0.06)",
            letterSpacing: "0.14em",
          }}
        >
          {heading}
        </div>
      )}
      <div className={noPad ? "" : "p-3"}>{children}</div>
    </div>
  );
}
