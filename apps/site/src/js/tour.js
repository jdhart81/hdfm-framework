// Stepped pictures: the six-step tour on /system/ and the zoom through the scales on the home page.
// Markup: an element with data-tour holding .tour-steps (a list, one item per step), .tour-controls
// (buttons with data-act="prev|play|next" and a .tour-count) and a picture that CSS switches on the
// element's data-step. Without this script the page shows the finished picture and every caption.
// With it, the picture follows the selected step, and plays through the steps while it is on screen
// unless the visitor has asked for reduced motion, pauses it, or takes the controls. Each change
// also fires a "tourstep" event on the element, for pictures that are drawn by script.
const still = matchMedia('(prefers-reduced-motion: reduce)');
const HOLD_MS = 7000;

for (const tour of document.querySelectorAll('[data-tour]')) {
  const steps = [...tour.querySelectorAll('.tour-steps > li')];
  const controls = tour.querySelector('.tour-controls'), count = tour.querySelector('.tour-count'), readout = tour.querySelector('.tour-readout');
  const play = controls.querySelector('[data-act="play"]');
  let step = 0, timer = null, playing = !still.matches, onScreen = false;

  function show(n) {
    step = (n + steps.length) % steps.length;
    tour.dataset.step = String(step);
    steps.forEach((li, i) => { li.classList.toggle('current', i === step); li.querySelector('h3 button').setAttribute('aria-current', i === step ? 'step' : 'false'); });
    count.textContent = `Step ${step + 1} of ${steps.length}`;
    if (readout) readout.textContent = steps[step].dataset.readout ?? '';
    tour.dispatchEvent(new CustomEvent('tourstep', {detail: {step}}));
  }
  function schedule() {
    clearInterval(timer);
    timer = playing && onScreen && !document.hidden ? setInterval(() => show(step + 1), HOLD_MS) : null;
    play.textContent = playing ? 'Pause' : 'Play';
    play.setAttribute('aria-pressed', String(playing));
  }
  function take(n) { playing = false; show(n); schedule(); }

  steps.forEach((li, i) => {
    // Each caption's title becomes the control that selects its step.
    const h = li.querySelector('h3'), b = document.createElement('button');
    b.type = 'button'; b.textContent = h.textContent; h.replaceChildren(b);
    b.addEventListener('click', () => take(i));
  });
  controls.querySelector('[data-act="prev"]').addEventListener('click', () => take(step - 1));
  controls.querySelector('[data-act="next"]').addEventListener('click', () => take(step + 1));
  play.addEventListener('click', () => { playing = !playing; schedule(); });
  still.addEventListener('change', () => { if (still.matches) { playing = false; schedule(); } });
  document.addEventListener('visibilitychange', schedule);
  new IntersectionObserver(([entry]) => { onScreen = entry.isIntersecting; schedule(); }, {threshold: 0.35}).observe(tour);
  controls.hidden = false;
  tour.classList.add('tour-on');
  show(0);
  schedule();
}
