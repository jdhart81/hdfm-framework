// Times the network analysis (weak-point search included) on real ground.
//   node bench/network.mjs [path to an engine's src/index.mjs] [31|61 ...]
// Inputs: the US Geological Survey's streams (NHDPlus HR, public domain) for about 7 km of the
// Mad River valley at Moretown, Vermont, as VergeCommon fetches them: 31 lines of stream order 5,
// or 61 lines of order 3 and up; corridors drafted along them; and six circles placed on stream
// ends as test cores. The cores are not real places and no ownership is in these files.
// The printed hash is of the whole result, so two engines can be compared for the same answer.
import {readFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
const [engine = new URL('../src/index.mjs', import.meta.url).href, ...sizes] = process.argv.slice(2);
const core = await import(engine);
for (const n of sizes.length ? sizes : ['31', '61']) {
  const input = JSON.parse(readFileSync(new URL(`./mad-river-moretown-${n}-lines.json`, import.meta.url)));
  const t0 = Date.now();
  const r = core.spineNetwork(input, {cuts: true, cutBudget: 20000});
  console.log(`${n} lines: ${((Date.now() - t0) / 1000).toFixed(1)} s, ${r.status}, ${r.summary?.cutsTested} disturbances tested, robust pairs ${r.summary?.robustPairs} of ${r.summary?.totalPairs}, result ${createHash('sha256').update(JSON.stringify(r)).digest('hex').slice(0, 16)}`);
}
