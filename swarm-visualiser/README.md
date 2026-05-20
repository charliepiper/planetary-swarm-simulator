# Swarm Visualiser

Next.js replay dashboard for simulations exported from `swarm-core`.

It loads a JSON export, renders the terrain in 3D, replays agent movement and communication links, and shows the main mission KPIs frame by frame.

![Visualiser dashboard](../docs/images/simulator.jpeg)

## Layout

```text
swarm-visualiser/
  src/
    app/
    components/
    lib/
  public/
```

## Prerequisites

- Node.js 20+ and npm.
- A JSON export from the Python simulator.

## Getting Started

From the repository root, create a visualiser export:

```bash
python -m experiments.export_viz_data \
  --algorithm ares \
  --terrain open_plain \
  --n-agents 20
```

Then start the app:

```bash
cd swarm-visualiser
npm install
npm run dev
```

Open `http://localhost:3000`. The default export is written to `public/data/latest.json`.

## Commands

```bash
npm run dev           # local development server
npm run build         # production build
npm run lint          # eslint
npm run format        # prettier
npm run format:check  # prettier check
```

## Data

The visualiser expects the JSON produced by `python -m experiments.export_viz_data`. The important top-level fields are `config`, `terrain`, `frames`, and `summary`; the TypeScript shape lives in [`src/lib/types.ts`](src/lib/types.ts).

![Close-up of explored terrain and agent links](../docs/images/visualiser-closeup.jpeg)
