// Times every analysis on real ground, as CPU seconds (the least of the runs asked for).
//   node bench/jobs.mjs [path to an engine's src/index.mjs] [31|61] [runs]
// Inputs: the same Survey streams as network.mjs, with stand ages on the drafted corridors,
// milestone years, and twelve placed test woodlots (a 4 by 3 grid, every other one with covering
// consent). The ages, cores and woodlots are placed for timing; none is a real place or owner.
// The printed hash is of the whole result, so two engines can be compared for the same answer.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [engine = '', size = '61', runs = '2'] = process.argv.slice(2);
const core = await import(engine || new URL('../src/index.mjs', import.meta.url).href);
const input = JSON.parse(readFileSync(new URL(`./mad-river-moretown-${size}-lines-full.json`, import.meta.url)));
const jobs = {
  check: () => core.checkConnectivitySync(input),
  network: () => core.spineNetwork(input, {cuts: true, cutBudget: 20000}),
  outlook: () => core.projectSpine(input),
  climate: () => core.climateRoutes(input),
  frontier: () => core.buildOutFrontier(input),
  loops: () => core.placeLoops({...input, treatments: []}, {maxLinks: 1, maxTrials: 2, coveredOnly: false}),
};
for (const [kind, run] of Object.entries(jobs)) {
  let best = Infinity, wall = Infinity, hash;
  for (let i = 0; i < Number(runs); i++) {
    const t0 = process.cpuUsage(), w0 = Date.now(), r = run(), u = process.cpuUsage(t0);
    best = Math.min(best, (u.user + u.system) / 1e6); wall = Math.min(wall, (Date.now() - w0) / 1000);
    hash = `${r.status} ${createHash('sha256').update(JSON.stringify(r)).digest('hex').slice(0, 12)}`;
  }
  console.log(`${size} lines ${kind}: ${wall.toFixed(1)} s (cpu ${best.toFixed(1)} s), ${hash}`);
}
