import * as THREE from "three";
import type { TerrainData } from "./types";

export const TERRAIN_LABELS = [
  "Flat Regolith",
  "Rocky Field",
  "Boulder Field",
  "Moderate Slope",
  "Steep Slope",
  "Crater Interior",
  "Crater Rim",
  "Impassable",
];

export const TERRAIN_COLORS_HEX = [
  "#C2A16C",
  "#9B7B55",
  "#7A5C3A",
  "#A08060",
  "#6B4E35",
  "#8A6040",
  "#B8906A",
  "#2D1A0E",
];

/** build a THREE.BufferGeometry terrain mesh from exported data. */
export function buildTerrainGeometry(terrain: TerrainData): THREE.BufferGeometry {
  const { width, height, heights, colors } = terrain;
  // Each cell = 2 triangles, 6 vertices (unindexed for simplicity)
  const numCells = (width - 1) * (height - 1);
  const positions = new Float32Array(numCells * 6 * 3);
  const vertColors = new Float32Array(numCells * 6 * 3);

  let ptr = 0;
  let cptr = 0;

  const getH = (x: number, y: number) => heights[y * width + x] ?? 0;
  const getC = (x: number, y: number): [number, number, number] =>
    colors[y * width + x] ?? [0.5, 0.4, 0.3];

  // scale so terrain fits nicely in view
  const scaleX = 1;
  const scaleY = 3.5; // height exaggeration
  const scaleZ = 1;

  for (let gy = 0; gy < height - 1; gy++) {
    for (let gx = 0; gx < width - 1; gx++) {
      // cornerrs: bl, br, tr, tl
      const corners = [
        [gx, gy],
        [gx + 1, gy],
        [gx + 1, gy + 1],
        [gx, gy + 1],
      ] as [number, number][];

      const pts = corners.map(([x, y]) => [x * scaleX, getH(x, y) * scaleY, y * scaleZ]);

      const cols = corners.map(([x, y]) => getC(x, y));

      // average colour for the cell quad
      const avgC: [number, number, number] = [
        (cols[0][0] + cols[1][0] + cols[2][0] + cols[3][0]) / 4,
        (cols[0][1] + cols[1][1] + cols[2][1] + cols[3][1]) / 4,
        (cols[0][2] + cols[1][2] + cols[2][2] + cols[3][2]) / 4,
      ];

      // triangle 1: bl, br, tr
      for (const i of [0, 1, 2]) {
        positions[ptr++] = pts[i][0];
        positions[ptr++] = pts[i][1];
        positions[ptr++] = pts[i][2];
        vertColors[cptr++] = avgC[0];
        vertColors[cptr++] = avgC[1];
        vertColors[cptr++] = avgC[2];
      }
      // trianngle 2: bl, tr, tl
      for (const i of [0, 2, 3]) {
        positions[ptr++] = pts[i][0];
        positions[ptr++] = pts[i][1];
        positions[ptr++] = pts[i][2];
        vertColors[cptr++] = avgC[0];
        vertColors[cptr++] = avgC[1];
        vertColors[cptr++] = avgC[2];
      }
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.BufferAttribute(vertColors, 3));
  geo.computeVertexNormals();
  return geo;
}

/** get world-space Y (height) at grid position x,y */
export function terrainHeightAt(terrain: TerrainData, gx: number, gy: number): number {
  const h = terrain.heights[gy * terrain.width + gx] ?? 0;
  return h * 3.5 + 0.15; // scaleY + small offset so agent floats above ground rather than clipping into it
}
