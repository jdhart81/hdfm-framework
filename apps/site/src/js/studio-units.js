// Candidate harvest units for the Design Studio, on the fictional watershed. Drawing units
// (560 x 520, 5 m per unit, y down), like packages/dfm-core/fixtures/watershed.mjs.
// `where` says what the unit touches, so a person can predict the check before running it.
export const UNITS = [
  {id: 'north-bench', name: 'North bench', where: 'Upland, clear of the spine', ring: [[372, 28], [428, 26], [430, 72], [374, 76]]},
  {id: 'northwest-flat', name: 'Northwest flat', where: 'Upland, clear of the spine', ring: [[120, 20], [190, 18], [192, 52], [122, 55]]},
  {id: 'west-upland', name: 'West upland', where: 'Upland, clear of the spine', ring: [[70, 225], [150, 222], [152, 285], [72, 288]]},
  {id: 'east-upland', name: 'East upland', where: 'Upland, clear of the spine', ring: [[420, 214], [462, 210], [466, 250], [424, 254]]},
  {id: 'southwest-upland', name: 'Southwest upland', where: 'Upland, clear of the spine', ring: [[90, 410], [180, 415], [182, 470], [92, 468]]},
  {id: 'southeast-upland', name: 'Southeast upland', where: 'Upland, clear of the spine', ring: [[430, 422], [500, 412], [505, 462], [435, 470]]},
  {id: 'main-stem', name: 'Main-stem block', where: 'Lies across the main river corridor', ring: [[268, 262], [330, 262], [330, 284], [268, 284]]},
  {id: 'saddle', name: 'Saddle block', where: 'Lies across the northwest ridge link', ring: [[150, 60], [190, 58], [192, 105], [152, 108]]},
  {id: 'west-brook', name: 'West brook stand', where: 'Lies across the west brook corridor', ring: [[150, 346], [200, 348], [200, 390], [150, 388]]},
];
/** What a unit can be in a plan. `light` is a recorded light treatment that may stay inside a corridor. */
export const MODES = ['off', 'harvest', 'light'];
export const MODE_LABEL = {off: 'Not in the plan', harvest: 'Harvest', light: 'Light thinning, permitted'};
export const PRESETS = {
  pass: {label: 'A plan that passes', units: {'north-bench': 'harvest', 'west-upland': 'harvest', 'east-upland': 'harvest', 'southeast-upland': 'harvest'}},
  fail: {label: 'A plan that breaks a link', units: {'west-upland': 'harvest', 'main-stem': 'harvest'}},
  light: {label: 'Thinning inside a corridor', units: {'north-bench': 'harvest', 'west-brook': 'light'}},
};
