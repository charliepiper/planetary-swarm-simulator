"use client";
import { useRef, useMemo } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { AGENT_TYPE, AGENT_STATUS } from "@/lib/types";
import { terrainHeightAt } from "@/lib/terrain";
import type { AgentFrame, SimFrame, TerrainData } from "@/lib/types";

// teal for rovers, red for scouts, amber for relays
const TYPE_COLOR = {
  [AGENT_TYPE.ROVER]: "#2dd4bf",
  [AGENT_TYPE.SCOUT]: "#c084fc",
  [AGENT_TYPE.RELAY]: "#f59e0b",
};
const TYPE_EMISSIVE = {
  [AGENT_TYPE.ROVER]: "#0d9488",
  [AGENT_TYPE.SCOUT]: "#9333ea",
  [AGENT_TYPE.RELAY]: "#b45309",
};

const STATUS_OPACITY = {
  [AGENT_STATUS.ACTIVE]: 1.0,
  [AGENT_STATUS.INACTIVE]: 0.55,
  [AGENT_STATUS.FAILED]: 0.2,
};
const STATUS_EMISSIVE_MULT = {
  [AGENT_STATUS.ACTIVE]: 0.7,
  [AGENT_STATUS.INACTIVE]: 0.15,
  [AGENT_STATUS.FAILED]: 0.0,
};

// scout drones cruise above the terrain surface to make them more distinct
const SCOUT_CRUISE_ALTITUDE = 3.5;

// download facing scan cone, a translucent search-light projected from the drone to the ground, rotates slowlyt.
function ScanCone({ active, altitude }: { active: boolean; altitude: number }) {
  const meshRef = useRef<THREE.Mesh>(null!);

  useFrame((state) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    mesh.visible = active;
    if (active) mesh.rotation.y = state.clock.elapsedTime * 0.35;
  });

  return (
    <mesh ref={meshRef} position={[0, -(altitude / 2), 0]}>
      <coneGeometry args={[altitude * 0.38, altitude, 20, 1, true]} />
      <meshBasicMaterial
        color="#c084fc"
        transparent
        opacity={0.1}
        depthWrite={false}
        side={THREE.DoubleSide}
      />
    </mesh>
  );
}

interface SharedProps {
  color: string;
  emissive: string;
  opacity: number;
  emissiveIntensity: number;
}

// Rover: ground vehicle that hugs terrain
function RoverMesh({
  agent,
  terrain,
  color,
  emissive,
  opacity,
  emissiveIntensity,
}: { agent: AgentFrame; terrain: TerrainData } & SharedProps) {
  const y = terrainHeightAt(terrain, agent.x, agent.y) + 0.1;

  return (
    <mesh position={[agent.x, y, agent.y]} castShadow>
      {/* Low, wide body — classic ground rover silhouette */}
      <boxGeometry args={[0.42, 0.16, 0.56]} />
      <meshStandardMaterial
        color={color}
        emissive={emissive}
        emissiveIntensity={emissiveIntensity}
        roughness={0.45}
        metalness={0.6}
        transparent={opacity < 1}
        opacity={opacity}
      />
    </mesh>
  );
}

// Scout: aerial drone that flies at fixed altitude
function ScoutMesh({
  agent,
  terrain,
  color,
  emissive,
  opacity,
  emissiveIntensity,
}: { agent: AgentFrame; terrain: TerrainData } & SharedProps) {
  const groupRef = useRef<THREE.Group>(null!);
  const rotorRef = useRef<THREE.Mesh>(null!);

  // only recompute when agent position or terrain changes
  const groundY = useMemo(
    () => terrainHeightAt(terrain, agent.x, agent.y),
    [terrain, agent.x, agent.y],
  );

  useFrame((state) => {
    if (!groupRef.current || agent.status !== AGENT_STATUS.ACTIVE) return;
    // hover at the set altitude with a gentle vertical oscillation
    groupRef.current.position.y =
      groundY +
      SCOUT_CRUISE_ALTITUDE +
      Math.sin(state.clock.elapsedTime * 1.4 + agent.id * 0.9) * 0.09;
    // add a spin to the rotor disc
    if (rotorRef.current) rotorRef.current.rotation.y += 0.22;
  });

  return (
    <group ref={groupRef} position={[agent.x, groundY + SCOUT_CRUISE_ALTITUDE, agent.y]}>
      {/* downward facing scan cone — translucent search-light showing the drone scanning below */}
      <ScanCone active={agent.status === AGENT_STATUS.ACTIVE} altitude={SCOUT_CRUISE_ALTITUDE} />

      {/* central drone body*/}
      <mesh castShadow>
        <cylinderGeometry args={[0.22, 0.22, 0.1, 8]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={emissiveIntensity}
          roughness={0.15}
          metalness={0.9}
          transparent={opacity < 1}
          opacity={opacity}
        />
      </mesh>

      {/* rotor disc  */}
      <mesh ref={rotorRef} position={[0, 0.09, 0]}>
        <cylinderGeometry args={[0.42, 0.42, 0.018, 6]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={emissiveIntensity * 0.5}
          roughness={0.1}
          metalness={0.95}
          transparent
          opacity={opacity * 0.5}
        />
      </mesh>

      {/* tether that spans from drone body down to ground */}
      <mesh position={[0, -(SCOUT_CRUISE_ALTITUDE / 2 + 0.05), 0]}>
        <cylinderGeometry args={[0.018, 0.018, SCOUT_CRUISE_ALTITUDE, 4]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={emissiveIntensity * 0.3}
          transparent
          opacity={opacity * 0.35}
        />
      </mesh>
    </group>
  );
}

// Relay: static ground-anchored beacon
function RelayMesh({
  agent,
  terrain,
  color,
  emissive,
  opacity,
  emissiveIntensity,
  queueDepth = 0,
}: { agent: AgentFrame; terrain: TerrainData; queueDepth?: number } & SharedProps) {
  const meshRef = useRef<THREE.Mesh>(null!);
  const ringRef = useRef<THREE.Mesh>(null!);

  const y = terrainHeightAt(terrain, agent.x, agent.y) + 0.21;

  // so the viewer can see which relays are actively shuttling messages.
  useFrame((state) => {
    if (!ringRef.current) return;
    ringRef.current.visible = queueDepth > 0;
    if (queueDepth > 0) {
      const t = (state.clock.elapsedTime * 1.4) % 1;
      const scale = 1 + t * 1.8;
      ringRef.current.scale.set(scale, scale, scale);
      const mat = ringRef.current.material as THREE.MeshBasicMaterial;
      mat.opacity = (1 - t) * 0.55;
    }
  });

  return (
    <group position={[agent.x, y, agent.y]}>
      <mesh ref={meshRef} castShadow>
        <cylinderGeometry args={[0.1, 0.16, 0.42, 8]} />
        <meshStandardMaterial
          color={color}
          emissive={emissive}
          emissiveIntensity={emissiveIntensity + (queueDepth > 0 ? 0.5 : 0)}
          roughness={0.25}
          metalness={0.75}
          transparent={opacity < 1}
          opacity={opacity}
        />
      </mesh>
      <mesh ref={ringRef} position={[0, -0.18, 0]} rotation={[-Math.PI / 2, 0, 0]}>
        <ringGeometry args={[0.45, 0.55, 24]} />
        <meshBasicMaterial
          color={color}
          transparent
          opacity={0}
          depthWrite={false}
          side={THREE.DoubleSide}
        />
      </mesh>
    </group>
  );
}

// Dispatcher: chooses which mesh to render based on agent type, passes down common props
function AgentMesh({
  agent,
  terrain,
  queueDepth = 0,
}: {
  agent: AgentFrame;
  terrain: TerrainData;
  queueDepth?: number;
}) {
  const color = TYPE_COLOR[agent.type] ?? "#ffffff";
  const emissive = TYPE_EMISSIVE[agent.type] ?? "#000000";
  const opacity = STATUS_OPACITY[agent.status] ?? 1;
  const emissiveIntensity = STATUS_EMISSIVE_MULT[agent.status] ?? 0;

  const props = { agent, terrain, color, emissive, opacity, emissiveIntensity };

  if (agent.type === AGENT_TYPE.SCOUT) return <ScoutMesh {...props} />;
  if (agent.type === AGENT_TYPE.RELAY) return <RelayMesh {...props} queueDepth={queueDepth} />;
  return <RoverMesh {...props} />;
}

interface Props {
  frame: SimFrame;
  terrain: TerrainData;
}

export default function AgentLayer({ frame, terrain }: Props) {
  // Flatten relay_buf id -> depth map once per frame
  const queueByRelay = new Map<number, number>();
  for (const [rid, n] of frame.relay_buf ?? []) queueByRelay.set(rid, n);

  return (
    <group>
      {frame.agents.map((agent) => (
        <AgentMesh
          key={agent.id}
          agent={agent}
          terrain={terrain}
          queueDepth={queueByRelay.get(agent.id) ?? 0}
        />
      ))}
    </group>
  );
}
