// The six-step tour on /system/. Without this script the page shows the finished picture and
// every caption. With it, the picture follows the selected step, and plays through the steps
// unless the visitor has asked for reduced motion, pauses it, or takes the controls.
const tour = document.getElementById('tour');
const steps = [...document.querySelectorAll('#tour-steps li')];
const still = matchMedia('(prefers-reduced-motion: reduce)');
const HOLD_MS = 7000;
let step = 0, timer = null, playing = !still.matches;

function show(n) {
  step = (n + steps.length) % steps.length;
  tour.dataset.step = String(step);
  steps.forEach((li, i) => { li.classList.toggle('current', i === step); li.querySelector('button').setAttribute('aria-current', i === step ? 'step' : 'false'); });
  document.getElementById('tour-count').textContent = `Step ${step + 1} of ${steps.length}`;
}
function schedule() {
  clearInterval(timer);
  timer = playing ? setInterval(() => show(step + 1), HOLD_MS) : null;
  const b = document.getElementById('tour-play');
  b.textContent = playing ? 'Pause' : 'Play';
  b.setAttribute('aria-pressed', String(playing));
}
function take(n) { playing = false; show(n); schedule(); }

steps.forEach((li, i) => {
  // Each caption's title becomes the control that selects its step.
  const h = li.querySelector('h3'), b = document.createElement('button');
  b.type = 'button'; b.textContent = h.textContent; h.replaceChildren(b);
  b.addEventListener('click', () => take(i));
});
document.getElementById('tour-prev').addEventListener('click', () => take(step - 1));
document.getElementById('tour-next').addEventListener('click', () => take(step + 1));
document.getElementById('tour-play').addEventListener('click', () => { playing = !playing; schedule(); });
still.addEventListener('change', () => { if (still.matches) { playing = false; schedule(); } });
document.addEventListener('visibilitychange', () => { if (document.hidden) clearInterval(timer); else schedule(); });
document.getElementById('tour-controls').hidden = false;
tour.classList.add('tour-on');
show(0);
schedule();
