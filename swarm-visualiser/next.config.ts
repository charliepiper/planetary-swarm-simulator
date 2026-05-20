import type { NextConfig } from "next";
import path from "path";

const visualiserRoot = path.resolve(__dirname);

const nextConfig: NextConfig = {
  transpilePackages: ["three", "@react-three/fiber", "@react-three/drei"],
  turbopack: {
    root: visualiserRoot,
    resolveAlias: {
      // Fix: Turbopack mis-detects workspace root as ~/  because there's a
      // package.json in $HOME. Explicitly point 'tailwindcss' to the local
      // node_modules so CSS @import "tailwindcss" resolves correctly.
      tailwindcss: path.resolve(visualiserRoot, "node_modules/tailwindcss"),
    },
  },
};

export default nextConfig;
