export type Theme = "dark" | "light";

export function getTokens(theme: Theme) {
  const d = theme === "dark";
  return {
    theme,
    BG: d ? "#050709" : "#e4e8f2",
    GLASS: d ? "rgba(6,9,16,0.65)" : "rgba(228,232,244,0.74)",
    BORDER: d ? "rgba(255,255,255,0.08)" : "rgba(0,0,0,0.09)",
    T1: d ? "rgba(255,255,255,0.82)" : "rgba(8,12,28,0.88)",
    T2: d ? "rgba(255,255,255,0.28)" : "rgba(8,12,28,0.42)",
    T3: d ? "rgba(255,255,255,0.10)" : "rgba(8,12,28,0.12)",
    RULE: d ? "rgba(255,255,255,0.07)" : "rgba(0,0,0,0.07)",
    ACCENT: d ? "#2dd4bf" : "#0891b2",
    ACCENT_DIM: d ? "rgba(45,212,191,0.45)" : "rgba(8,145,178,0.45)",
    TOOLTIP_BG: d ? "rgba(5,7,9,0.95)" : "rgba(234,238,248,0.97)",
    CARD_BG: d ? "rgba(255,255,255,0.03)" : "rgba(0,0,0,0.04)",
    CARD_BORDER: d ? "rgba(255,255,255,0.05)" : "rgba(0,0,0,0.08)",
    HANDLE: d ? "rgba(255,255,255,0.12)" : "rgba(0,0,0,0.14)",
    HANDLE_ACTIVE: d ? "rgba(45,212,191,0.55)" : "rgba(8,145,178,0.55)",
    FAILURE: "#f87171",
    SCIENCE: "#fde047",
    RELAY_COLOR: "#f59e0b",
    SCOUT_COLOR: "#94a3b8",
  };
}

export type Tokens = ReturnType<typeof getTokens>;
