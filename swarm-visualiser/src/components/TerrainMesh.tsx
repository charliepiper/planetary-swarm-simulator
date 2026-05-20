"use client";
import { useMemo, useEffect } from "react";
import * as THREE from "three";
import { buildTerrainGeometry } from "@/lib/terrain";
import type { TerrainData, SimFrame } from "@/lib/types";

interface Props {
  terrain: TerrainData;
  frame: SimFrame | null;
}

const TERRAIN_Y_SCALE = 3.5;

function writeCellQuad(
  pos: Float32Array,
  ptr: number,
  terrain: TerrainData,
  gx: number,
  gy: number,
  offset: number,
) {
  const { width, heights } = terrain;
  const y00 = (heights[gy * width + gx] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y10 = (heights[gy * width + gx + 1] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y11 = (heights[(gy + 1) * width + gx + 1] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y01 = (heights[(gy + 1) * width + gx] ?? 0) * TERRAIN_Y_SCALE + offset;

  pos[ptr++] = gx;
  pos[ptr++] = y00;
  pos[ptr++] = gy;
  pos[ptr++] = gx + 1;
  pos[ptr++] = y10;
  pos[ptr++] = gy;
  pos[ptr++] = gx + 1;
  pos[ptr++] = y11;
  pos[ptr++] = gy + 1;
  pos[ptr++] = gx;
  pos[ptr++] = y00;
  pos[ptr++] = gy;
  pos[ptr++] = gx + 1;
  pos[ptr++] = y11;
  pos[ptr++] = gy + 1;
  pos[ptr++] = gx;
  pos[ptr++] = y01;
  pos[ptr++] = gy + 1;

  return ptr;
}

function pushCellQuad(
  positions: number[],
  terrain: TerrainData,
  gx: number,
  gy: number,
  offset: number,
) {
  const { width, heights } = terrain;
  const y00 = (heights[gy * width + gx] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y10 = (heights[gy * width + gx + 1] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y11 = (heights[(gy + 1) * width + gx + 1] ?? 0) * TERRAIN_Y_SCALE + offset;
  const y01 = (heights[(gy + 1) * width + gx] ?? 0) * TERRAIN_Y_SCALE + offset;

  positions.push(
    gx,
    y00,
    gy,
    gx + 1,
    y10,
    gy,
    gx + 1,
    y11,
    gy + 1,
    gx,
    y00,
    gy,
    gx + 1,
    y11,
    gy + 1,
    gx,
    y01,
    gy + 1,
  );
}

export default function TerrainMesh({ terrain, frame }: Props) {
  const geometry = useMemo(() => buildTerrainGeometry(terrain), [terrain]);

  // pre-allocate a single dynamic buffer for the explored overlay — reused every frame
  const exploredGeo = useMemo(() => {
    const maxVerts = terrain.width * terrain.height * 6;
    const geo = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(new Float32Array(maxVerts * 3), 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", attr);
    geo.setDrawRange(0, 0);
    return geo;
  }, [terrain]);

  // fog-of-war — unexplored cells get a dark overlay.
  const fogGeo = useMemo(() => {
    const maxVerts = terrain.width * terrain.height * 6;
    const geo = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(new Float32Array(maxVerts * 3), 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", attr);
    geo.setDrawRange(0, 0);
    return geo;
  }, [terrain]);

  // seperate buffer for frontier cells (unexplored cells adjacent to explored ones)
  const frontierGeo = useMemo(() => {
    const maxVerts = terrain.width * terrain.height * 6;
    const geo = new THREE.BufferGeometry();
    const attr = new THREE.BufferAttribute(new Float32Array(maxVerts * 3), 3);
    attr.setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute("position", attr);
    geo.setDrawRange(0, 0);
    return geo;
  }, [terrain]);

  // Static radio-shadow overlay — per-cell occlusion class creates a red tint on terrain where comms degrade. Built once per terrain, with vertex alpha so SIGNIFICANT/SEVERE/TOTAL all layer at different strengths.
  const occlusionGeo = useMemo(() => {
    const occ = terrain.occlusion;
    const { width, height } = terrain;
    if (!occ) return null;
    const positions: number[] = [];
    const alphas: number[] = [];
    const offset = 0.04;
    // NONE/MINOR are ignored — only SIGNIFICANT(2) / SEVERE(3) / TOTAL(4) shade.
    const alphaFor = (c: number) => (c === 2 ? 0.18 : c === 3 ? 0.32 : c === 4 ? 0.55 : 0);
    for (let gy = 0; gy < height - 1; gy++) {
      for (let gx = 0; gx < width - 1; gx++) {
        const idx = gy * width + gx;
        const a = alphaFor(occ[idx] ?? 0);
        if (a === 0) continue;
        pushCellQuad(positions, terrain, gx, gy, offset);
        for (let i = 0; i < 6; i++) alphas.push(a);
      }
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(positions), 3));
    geo.setAttribute("alpha", new THREE.BufferAttribute(new Float32Array(alphas), 1));
    return geo;
  }, [terrain]);

  const occlusionMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: { uColor: { value: new THREE.Color("#d696b9") } },
        vertexShader: `
      attribute float alpha;
      varying float vAlpha;
      void main() {
        vAlpha = alpha;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
        fragmentShader: `
      uniform vec3 uColor;
      varying float vAlpha;
      void main() { gl_FragColor = vec4(uColor, vAlpha); }
    `,
        transparent: true,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: -1,
        polygonOffsetUnits: -1,
        side: THREE.DoubleSide,
      }),
    [],
  );

  useEffect(() => {
    const attr = exploredGeo.getAttribute("position") as THREE.BufferAttribute;
    const pos = attr.array as Float32Array;

    if (!frame) {
      exploredGeo.setDrawRange(0, 0);
      attr.needsUpdate = true;
      return;
    }

    const { width, height } = terrain;
    const explored = frame.explored;
    const offset = 0.03;
    let ptr = 0;

    for (let gy = 0; gy < height - 1; gy++) {
      for (let gx = 0; gx < width - 1; gx++) {
        if (!explored[gy * width + gx]) continue;
        ptr = writeCellQuad(pos, ptr, terrain, gx, gy, offset);
      }
    }

    exploredGeo.setDrawRange(0, ptr / 3);
    attr.needsUpdate = true;
  }, [frame, terrain, exploredGeo]);

  useEffect(() => {
    const attr = fogGeo.getAttribute("position") as THREE.BufferAttribute;
    const pos = attr.array as Float32Array;

    if (!frame) {
      fogGeo.setDrawRange(0, 0);
      attr.needsUpdate = true;
      return;
    }

    const { width, height } = terrain;
    const explored = frame.explored;
    const offset = 0.02;
    let ptr = 0;

    for (let gy = 0; gy < height - 1; gy++) {
      for (let gx = 0; gx < width - 1; gx++) {
        if (explored[gy * width + gx]) continue;
        ptr = writeCellQuad(pos, ptr, terrain, gx, gy, offset);
      }
    }

    fogGeo.setDrawRange(0, ptr / 3);
    attr.needsUpdate = true;
  }, [frame, terrain, fogGeo]);

  // update frontier geometry
  useEffect(() => {
    const attr = frontierGeo.getAttribute("position") as THREE.BufferAttribute;
    const pos = attr.array as Float32Array;

    if (!frame) {
      frontierGeo.setDrawRange(0, 0);
      attr.needsUpdate = true;
      return;
    }

    const { width, height } = terrain;
    const explored = frame.explored;
    const offset = 0.06; // just above the explored overlay
    let ptr = 0;

    for (let gy = 0; gy < height - 1; gy++) {
      for (let gx = 0; gx < width - 1; gx++) {
        const idx = gy * width + gx;
        if (explored[idx]) continue;
        const frontier =
          (gx > 0 && explored[idx - 1]) ||
          (gx < width - 1 && explored[idx + 1]) ||
          (gy > 0 && explored[(gy - 1) * width + gx]) ||
          (gy < height - 1 && explored[(gy + 1) * width + gx]);
        if (!frontier) continue;
        ptr = writeCellQuad(pos, ptr, terrain, gx, gy, offset);
      }
    }

    frontierGeo.setDrawRange(0, ptr / 3);
    attr.needsUpdate = true;
  }, [frame, terrain, frontierGeo]);

  // Science target positions + per-target state.
  // state: 0=undiscovered (hidden by fog), 1=flagged by sensor, 2=collected.
  const scienceTargets = useMemo(() => {
    return terrain.science_targets.map((st, i) => {
      const h = (terrain.heights[st.y * terrain.width + st.x] ?? 0) * 3.5 + 0.2;
      // Prefer the authoritative per-frame state; fall back to explored mask.
      const stateFromFrame = frame?.sci_states?.[i];
      const visitedFallback = !!frame?.explored[st.y * terrain.width + st.x];
      const state = stateFromFrame !== undefined ? stateFromFrame : visitedFallback ? 2 : 0;
      return { pos: new THREE.Vector3(st.x, h, st.y), state };
    });
  }, [terrain, frame]);

  // Colour profile per science-target state.
  // 0 = undiscovered: dim grey-blue, almost hidden under fog.
  // 1 = flagged: gold, glowing — swarm knows about it, not yet collected.
  // 2 = collected: muted teal, no glow — target consumed.
  const SCIENCE_STYLE: Record<
    number,
    {
      color: string;
      emissive: string;
      intensity: number;
      metalness: number;
      roughness: number;
    }
  > = {
    0: { color: "#475569", emissive: "#000000", intensity: 0, metalness: 0.2, roughness: 0.9 },
    1: { color: "#ffdd44", emissive: "#ffaa00", intensity: 1.4, metalness: 0.6, roughness: 0.2 },
    2: { color: "#1e4f4a", emissive: "#0d9488", intensity: 0.15, metalness: 0.3, roughness: 0.8 },
  };

  return (
    <group>
      {/* base terrain */}
      <mesh geometry={geometry} receiveShadow castShadow>
        <meshStandardMaterial
          vertexColors
          side={THREE.DoubleSide}
          roughness={0.9}
          metalness={0.05}
        />
      </mesh>

      {/* radio-shadow static redish tint over terrain classes that occlude comms (boulder field, slopes, crater interior, impassable). */}
      {occlusionGeo && (
        <mesh
          geometry={occlusionGeo}
          material={occlusionMaterial}
          renderOrder={1}
          frustumCulled={false}
        />
      )}

      {/* fog-of-war — dark overlay on cells the swarm has never sensed. */}
      <mesh geometry={fogGeo} renderOrder={2} frustumCulled={false}>
        <meshBasicMaterial
          color="#02070c"
          transparent
          opacity={0.43}
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-1}
          polygonOffsetUnits={-1}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* explored overlay — teal shimmer, matches accent colour */}
      <mesh geometry={exploredGeo} renderOrder={3} frustumCulled={false}>
        <meshBasicMaterial
          color="#2dd4bf"
          transparent
          opacity={0.09}
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-2}
          polygonOffsetUnits={-2}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* frontier overlay — orange band marking the unexplored edge */}
      <mesh geometry={frontierGeo} renderOrder={4} frustumCulled={false}>
        <meshBasicMaterial
          color="#fb923c"
          transparent
          opacity={0.38}
          depthWrite={false}
          polygonOffset
          polygonOffsetFactor={-3}
          polygonOffsetUnits={-3}
          side={THREE.DoubleSide}
        />
      </mesh>

      {/* sci targets — colour carries sensor/collection state. */}
      {scienceTargets.map(({ pos, state }, i) => {
        const s = SCIENCE_STYLE[state] ?? SCIENCE_STYLE[0];
        return (
          <mesh key={i} position={pos} castShadow>
            <sphereGeometry args={[0.18, 8, 8]} />
            <meshStandardMaterial
              color={s.color}
              emissive={s.emissive}
              emissiveIntensity={s.intensity}
              roughness={s.roughness}
              metalness={s.metalness}
            />
          </mesh>
        );
      })}
    </group>
  );
}
