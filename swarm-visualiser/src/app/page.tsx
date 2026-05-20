"use client";
import { useState } from "react";
import LandingPage from "@/components/LandingPage";
import Dashboard from "@/components/Dashboard";
import type { SimulationData } from "@/lib/types";

export default function Home() {
  const [data, setData] = useState<SimulationData | null>(null);

  if (data) {
    return <Dashboard initialData={data} onBack={() => setData(null)} />;
  }

  return <LandingPage onDataLoaded={setData} />;
}
