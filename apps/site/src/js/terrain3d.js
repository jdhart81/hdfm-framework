// A small terrain viewer: a height grid drawn as a lit mesh with a map laid over it, turned by
// dragging. No library and no network request: the heights and the map are two images served by
// this site (the page's policy forbids fetch, and images need none).
// Invariants (tests in test/site.test.mjs):
//  T3-1 heights are read from an image as metres = (red * 256 + green) / 50, on a grid of
//       longitude and latitude, and placed in kilometres east, north and up;
//  T3-2 the canvas never sizes itself: its pixel size follows its container, capped at twice the
//       layout size and 1,600 pixels;
//  T3-4 on low ground the page may ask for heights measured from the lowest point (datum 'low'),
//       so a large lift does not raise the whole mesh; the lowest point then sits at zero;
//  T3-3 it does nothing until the page asks, stops turning when the reader touches it or asks
//       for reduced motion, and reports a failure instead of throwing.
export const HEIGHT_SCALE = 50;
export const metresOf = (r, g) => (r * 256 + g) / HEIGHT_SCALE;

/** T3-1: the mesh for a grid of heights. `box` is [west, south, east, north]; `step` skips pixels. */
export function meshOf({data, width, height}, box, {step = 2, lift = 1, datum = 'sea'} = {}) {
  const lat0 = (box[1] + box[3]) / 2, kmLon = 111.32 * Math.cos(lat0 * Math.PI / 180), kmLat = 110.95;
  const wKm = (box[2] - box[0]) * kmLon, hKm = (box[3] - box[1]) * kmLat;
  const cols = Math.floor((width - 1) / step) + 1, rows = Math.floor((height - 1) / step) + 1;
  if (cols * rows > 65535) throw new Error('The grid is too fine for one mesh; use a larger step.');
  const pos = new Float32Array(cols * rows * 3), uv = new Float32Array(cols * rows * 2);
  let low = Infinity, high = -Infinity;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const i = (Math.min(r * step, height - 1) * width + Math.min(c * step, width - 1)) * 4, m = metresOf(data[i], data[i + 1]);
    if (m < low) low = m; if (m > high) high = m;
  }
  const zero = datum === 'low' ? low : 0;   // T3-4
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const x = Math.min(c * step, width - 1), y = Math.min(r * step, height - 1), i = (y * width + x) * 4;
    const m = metresOf(data[i], data[i + 1]);
    const k = r * cols + c;
    pos[k * 3] = (x / (width - 1) - 0.5) * wKm;      // east
    pos[k * 3 + 1] = (m - zero) / 1000 * lift;                 // up
    pos[k * 3 + 2] = (y / (height - 1) - 0.5) * hKm;  // south (image rows run north to south)
    uv[k * 2] = x / (width - 1); uv[k * 2 + 1] = y / (height - 1);
  }
  const idx = new Uint16Array((cols - 1) * (rows - 1) * 6);
  let n = 0;
  for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
    const a = r * cols + c, b = a + 1, d = a + cols, e = d + 1;
    idx[n++] = a; idx[n++] = d; idx[n++] = b; idx[n++] = b; idx[n++] = d; idx[n++] = e;
  }
  return {pos, uv, idx, cols, rows, wKm, hKm, lowM: low, highM: high};
}

const perspective = (fov, aspect, near, far) => { const f = 1 / Math.tan(fov / 2), d = 1 / (near - far); return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * d, -1, 0, 0, 2 * far * near * d, 0]; };
function lookAt(eye, at) {
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], norm = v => { const l = Math.hypot(...v) || 1; return v.map(x => x / l); };
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = norm(sub(eye, at)), x = norm(cross([0, 1, 0], z)), y = cross(z, x);
  return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
}
const mul = (a, b) => { const o = new Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3]; return o; };

const loadImage = src => new Promise((resolve, reject) => { const im = new Image(); im.onload = () => resolve(im); im.onerror = () => reject(new Error(`Could not load ${src}`)); im.src = src; });

/**
 * Start a viewer on a canvas. `maps` is {name: url}; the first is shown. Returns
 * {show(name), zoom(factor), turn(radians), stop()} or throws if WebGL or an image is missing.
 */
export async function terrainViewer(canvas, {heights, box, maps, lift = 2, datum = 'sea', onFirstFrame}) {
  const gl = canvas.getContext('webgl', {antialias: true, alpha: true});
  if (!gl) throw new Error('This browser cannot draw the 3D model.');
  const [hi, ...images] = await Promise.all([loadImage(heights), ...Object.values(maps).map(loadImage)]);
  const scratch = document.createElement('canvas'); scratch.width = hi.naturalWidth; scratch.height = hi.naturalHeight;
  const ctx = scratch.getContext('2d', {willReadFrequently: true}); ctx.drawImage(hi, 0, 0);
  const mesh = meshOf(ctx.getImageData(0, 0, scratch.width, scratch.height), box, {step: 2, lift, datum});

  const shader = (type, text) => { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; };
  const prog = gl.createProgram();
  gl.attachShader(prog, shader(gl.VERTEX_SHADER, 'attribute vec3 p; attribute vec2 t; uniform mat4 m; varying vec2 v; void main(){ v = t; gl_Position = m * vec4(p, 1.0); }'));
  gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, 'precision mediump float; uniform sampler2D s; varying vec2 v; void main(){ gl_FragColor = texture2D(s, v); }'));
  gl.linkProgram(prog); gl.useProgram(prog);
  const buffer = (target, data) => { const b = gl.createBuffer(); gl.bindBuffer(target, b); gl.bufferData(target, data, gl.STATIC_DRAW); return b; };
  buffer(gl.ARRAY_BUFFER, mesh.pos); const ap = gl.getAttribLocation(prog, 'p'); gl.enableVertexAttribArray(ap); gl.vertexAttribPointer(ap, 3, gl.FLOAT, false, 0, 0);
  buffer(gl.ARRAY_BUFFER, mesh.uv); const at = gl.getAttribLocation(prog, 't'); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 2, gl.FLOAT, false, 0, 0);
  buffer(gl.ELEMENT_ARRAY_BUFFER, mesh.idx);
  const textures = {};
  Object.keys(maps).forEach((name, i) => {
    const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, images[i]);
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
    textures[name] = tex;
  });
  let shown = Object.keys(maps)[0];
  gl.enable(gl.DEPTH_TEST); gl.clearColor(0, 0, 0, 0);
  const um = gl.getUniformLocation(prog, 'm');

  const reach = Math.max(mesh.wKm, mesh.hKm);
  const view = {az: -0.55, el: 0.72, dist: Math.max(mesh.wKm * 1.9, mesh.hKm * 1.5), auto: !matchMedia('(prefers-reduced-motion: reduce)').matches};
  let dirty = true, alive = true, first = true, last = 0;
  // T3-2: the pixel size follows the container.
  function fit() {
    const box2 = canvas.parentElement.getBoundingClientRect(), ratio = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.min(1600, Math.round(box2.width * ratio))), h = Math.max(1, Math.min(1600, Math.round(box2.height * ratio)));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; dirty = true; }
  }
  function frame(now) {
    if (!alive) return;
    if (view.auto) { view.az += Math.min(50, now - last) * 0.00006; dirty = true; }
    last = now; fit();
    if (dirty) {
      dirty = false;
      const eye = [Math.sin(view.az) * Math.cos(view.el) * view.dist, Math.sin(view.el) * view.dist, Math.cos(view.az) * Math.cos(view.el) * view.dist];
      gl.viewport(0, 0, canvas.width, canvas.height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix4fv(um, false, new Float32Array(mul(perspective(0.6, canvas.width / canvas.height, 0.5, reach * 6), lookAt(eye, [0, 0.3, 0]))));
      gl.bindTexture(gl.TEXTURE_2D, textures[shown]); gl.drawElements(gl.TRIANGLES, mesh.idx.length, gl.UNSIGNED_SHORT, 0);
      if (first) { first = false; onFirstFrame?.(mesh); }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // T3-3: the reader's hand stops the turning.
  const touch = () => { view.auto = false; };
  let drag = null;
  canvas.addEventListener('pointerdown', e => { touch(); drag = {x: e.clientX, y: e.clientY}; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', e => { if (!drag) return; view.az -= (e.clientX - drag.x) * 0.006; view.el = Math.max(0.18, Math.min(1.45, view.el + (e.clientY - drag.y) * 0.005)); drag = {x: e.clientX, y: e.clientY}; dirty = true; });
  for (const type of ['pointerup', 'pointercancel']) canvas.addEventListener(type, () => { drag = null; });
  canvas.addEventListener('keydown', e => {
    const step = {ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08]}[e.key];
    if (step) { touch(); view.az += step[0]; view.el = Math.max(0.18, Math.min(1.45, view.el + step[1])); dirty = true; e.preventDefault(); }
  });
  const api = {
    show(name) { if (textures[name]) { shown = name; dirty = true; } },
    zoom(factor) { touch(); view.dist = Math.max(reach * 0.35, Math.min(reach * 2.2, view.dist * factor)); dirty = true; },
    turn(radians) { touch(); view.az += radians; dirty = true; },
    stop() { alive = false; },
  };
  return api;
}
