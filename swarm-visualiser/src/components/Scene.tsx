"use client";
import { Suspense, useRef, useEffect } from "react";
import { Canvas } from "@react-three/fiber";
import { OrbitControls, Stars } from "@react-three/drei";
import * as THREE from "three";
import TerrainMesh from "./TerrainMesh";
import AgentLayer from "./AgentLayer";
import CommLinksLayer from "./CommLinksLayer";
import type { SimulationData, SimFrame } from "@/lib/types";

interface Props {
  data: SimulationData;
  frame: SimFrame | null;
}

function SceneContents({ data, frame }: Props) {
  const { terrain } = data;
  const cx = terrain.width / 2;
  const cz = terrain.height / 2;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const controlsRef = useRef<any>(null);

  // default: left-drag = pan. shift held: left-drag = rotate.
  useEffect(() => {
    const apply = (shift: boolean) => {
      const c = controlsRef.current;
      if (!c) return;
      c.mouseButtons = {
        LEFT: shift ? THREE.MOUSE.ROTATE : THREE.MOUSE.PAN,
        MIDDLE: THREE.MOUSE.DOLLY,
        RIGHT: THREE.MOUSE.ROTATE,
      };
      c.touches = {
        ONE: shift ? THREE.TOUCH.ROTATE : THREE.TOUCH.PAN,
        TWO: THREE.TOUCH.DOLLY_PAN,
      };
    };
    const onDown = (e: KeyboardEvent) => {
      if (e.key === "Shift") apply(true);
    };
    const onUp = (e: KeyboardEvent) => {
      if (e.key === "Shift") apply(false);
    };
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
    };
  }, []);

  return (
    <>
      <color attach="background" args={["#050709"]} />
      <fog attach="fog" args={["#050709", 180, 500]} />

      <Stars radius={90} depth={40} count={2000} factor={2.5} saturation={0} fade speed={0.15} />

      <ambientLight intensity={0.22} color="#c8d8f0" />
      <directionalLight
        position={[cx + 25, 35, cz - 15]}
        intensity={1.1}
        color="#e8eefc"
        castShadow
        shadow-mapSize={[1024, 1024]}
        shadow-camera-left={-80}
        shadow-camera-right={80}
        shadow-camera-top={80}
        shadow-camera-bottom={-80}
      />
      <directionalLight position={[-cx * 0.6, 10, cz + 30]} intensity={0.18} color="#2dd4bf" />

      <group position={[-cx, 0, -cz]}>
        <TerrainMesh terrain={terrain} frame={frame} />
        {frame && <CommLinksLayer frame={frame} terrain={terrain} />}
        {frame && <AgentLayer frame={frame} terrain={terrain} />}
      </group>

      <OrbitControls
        ref={controlsRef}
        makeDefault
        target={[0, 1, 0]}
        minDistance={8}
        maxDistance={130}
        maxPolarAngle={Math.PI / 2.05}
        enableDamping
        dampingFactor={0.07}
        mouseButtons={{
          LEFT: THREE.MOUSE.PAN,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.ROTATE,
        }}
      />
    </>
  );
}

export default function Scene({ data, frame }: Props) {
  const { terrain } = data;
  const cx = terrain.width / 2;
  const cz = terrain.height / 2;

  return (
    <Canvas
      shadows
      dpr={[1, 1.5]}
      camera={{
        position: [cx * 0.75, cx * 0.65, cz + cx * 0.85],
        fov: 44,
        near: 0.1,
        far: 320,
      }}
      gl={{
        antialias: true,
        toneMapping: THREE.ACESFilmicToneMapping,
        toneMappingExposure: 0.95,
      }}
      style={{ width: "100%", height: "100%" }}
    >
      <Suspense fallback={null}>
        <SceneContents data={data} frame={frame} />
      </Suspense>
    </Canvas>
  );
}
