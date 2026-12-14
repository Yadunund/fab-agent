// Draws the print file from gcode_view.py: each printed line is a box of its real width and height, in print order.
const COLOURS = ['#e8622c', '#2f5fd0', '#f2b33d', '#c2334d', '#7d5bbe', '#3fa7d6', '#8a5a44', '#6aa84f', '#13a89e', '#9aa0a6', '#777777', '#e05cc8'];
const root = document.getElementById('toolpath'), $ = s => root.querySelector(s), canvas = $('canvas'), note = $('.note');
const rgb = c => { const n = parseInt(c.trim().slice(1), 16); return [(n >> 16) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; };
const css = name => rgb(getComputedStyle(root).getPropertyValue(name));

const LINES = [`#version 300 es
layout(location=0) in vec3 corner;          // along 0..1, across -1..1, up 0..1
layout(location=1) in vec4 ends; layout(location=2) in vec2 level; layout(location=3) in uvec4 style;
uniform mat4 view; uniform float unit; uniform uint shown; uniform int first; uniform float fade; uniform vec3 colours[12]; uniform vec3 paper; uniform uint travel;
out vec3 tint; out vec3 normal;
void main(){
  if(((shown >> style.x) & 1u) == 0u){ gl_Position = vec4(2., 2., 2., 1.); return; }
  bool moves = style.x == travel;
  vec2 a = ends.xy * unit, b = ends.zw * unit, way = b - a; float len = length(way);
  vec2 dir = len > 0. ? way / len : vec2(1., 0.), side = vec2(-dir.y, dir.x);
  float w = moves ? .12 : float(style.y) * .01, h = moves ? .12 : level.y * unit;
  vec2 p = mix(a, b, corner.x) + dir * (corner.x * 2. - 1.) * w * .35 + side * corner.y * w * .5;
  gl_Position = view * vec4(p, level.x * unit - h * (1. - corner.z), 1.);
  normal = vec3(side * corner.y + dir * (corner.x * 2. - 1.) * .2, corner.z * 2. - 1.);
  tint = gl_InstanceID < first ? mix(colours[style.x], paper, fade) : colours[style.x];
}`, `#version 300 es
precision highp float; in vec3 tint; in vec3 normal; out vec4 colour;
void main(){ vec3 n = normalize(normal); float light = .74 + .20 * max(dot(n, normalize(vec3(-.4, -.6, .9))), 0.) + .10 * n.z; colour = vec4(tint * light, 1.); }`];
const PLAIN = [`#version 300 es
layout(location=0) in vec3 at; uniform mat4 view; uniform vec3 move; void main(){ gl_Position = view * vec4(at + move, 1.); }`,
`#version 300 es
precision mediump float; uniform vec3 ink; out vec4 colour; void main(){ colour = vec4(ink, 1.); }`];

function program(gl, [vs, fs]) {
  const p = gl.createProgram();
  for (const [type, src] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) throw new Error(gl.getShaderInfoLog(s));
  }
  gl.linkProgram(p);
  return { p, at: n => gl.getUniformLocation(p, n) };
}
function buffer(gl, data, location, size, type, stride = 0, offset = 0, integer = false, divisor = 0) {
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW); gl.enableVertexAttribArray(location);
  integer ? gl.vertexAttribIPointer(location, size, type, stride, offset) : gl.vertexAttribPointer(location, size, type, false, stride, offset);
  gl.vertexAttribDivisor(location, divisor);
}
const times = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };

async function start() {
  const gl = canvas.getContext('webgl2', { antialias: true });
  if (!gl) throw new Error('This browser cannot draw it (no WebGL 2).');
  const answer = await fetch(root.dataset.src);
  if (!answer.ok) throw new Error('This print file cannot be drawn.');
  const data = await answer.arrayBuffer(), size = new DataView(data).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, size))), n = head.count, from = 4 + size, unit = head.unit;
  const ends = new Int16Array(data, from, n * 4), levels = new Uint16Array(data, from + n * 8, n * 2), style = new Uint8Array(data, from + n * 12, n * 4);
  const layers = head.layers, endOf = k => k + 1 < layers.length ? layers[k + 1][1] : n;

  // the box every printed line is an instance of, without its underside
  const v = (x, y, z) => [x, y, z], quad = (a, b, c, d) => [a, b, c, a, c, d].flat();
  const box = new Float32Array([quad(v(0, -1, 1), v(1, -1, 1), v(1, 1, 1), v(0, 1, 1)), quad(v(0, -1, 0), v(1, -1, 0), v(1, -1, 1), v(0, -1, 1)),
    quad(v(1, 1, 0), v(0, 1, 0), v(0, 1, 1), v(1, 1, 1)), quad(v(0, 1, 0), v(0, -1, 0), v(0, -1, 1), v(0, 1, 1)), quad(v(1, -1, 0), v(1, 1, 0), v(1, 1, 1), v(1, -1, 1))].flat());
  const lines = program(gl, LINES), linesArray = gl.createVertexArray(); gl.bindVertexArray(linesArray);
  buffer(gl, box, 0, 3, gl.FLOAT); buffer(gl, ends, 1, 4, gl.SHORT, 0, 0, false, 1); buffer(gl, levels, 2, 2, gl.UNSIGNED_SHORT, 0, 0, false, 1);
  buffer(gl, style, 3, 4, gl.UNSIGNED_BYTE, 0, 0, true, 1);

  const plain = program(gl, PLAIN), grid = [], bed = head.bed.length > 2 ? head.bed : [[0, 0], [200, 0], [200, 200], [0, 200]];
  const xs = bed.map(p => p[0]), ys = bed.map(p => p[1]), lo = [Math.min(...xs), Math.min(...ys)], hi = [Math.max(...xs), Math.max(...ys)];
  bed.forEach((p, i) => grid.push(...p, 0, ...bed[(i + 1) % bed.length], 0));
  const outline = grid.length / 3;
  if (bed.length < 9) for (let a = 0; a < 2; a++) for (let t = Math.ceil(lo[a] / 10) * 10; t < hi[a]; t += 10)
    grid.push(...(a ? [lo[0], t, 0, hi[0], t, 0] : [t, lo[1], 0, t, hi[1], 0]));
  const gridArray = gl.createVertexArray(); gl.bindVertexArray(gridArray); buffer(gl, new Float32Array(grid), 0, 3, gl.FLOAT);
  const cone = [];
  for (let i = 0; i < 16; i++) { const a = i / 8 * Math.PI, b = (i + 1) / 8 * Math.PI; cone.push(0, 0, 0, 2.2 * Math.cos(a), 2.2 * Math.sin(a), 5, 2.2 * Math.cos(b), 2.2 * Math.sin(b), 5); }
  const coneArray = gl.createVertexArray(); gl.bindVertexArray(coneArray); buffer(gl, new Float32Array(cone), 0, 3, gl.FLOAT);

  // where the part is, travel left out
  const min = [1e9, 1e9, 0], max = [-1e9, -1e9, layers.at(-1)[0]];
  for (let i = 0; i < n; i++) if (style[i * 4] !== head.travel) for (let k = 0; k < 4; k++) { const c = ends[i * 4 + k] * unit; min[k & 1] = Math.min(min[k & 1], c); max[k & 1] = Math.max(max[k & 1], c); }
  const radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2]) / 2, eye = {};
  const look = (turn, tilt) => { Object.assign(eye, { turn, tilt, far: 0, at: [0, 1, 2].map(k => (min[k] + max[k]) / 2) }); fit(); };
  const FIELD = .6;         // half the opening angle's tangent, for the shorter side of the picture
  const axes = () => { const st = Math.sin(eye.turn), ct = Math.cos(eye.turn), se = Math.sin(eye.tilt), ce = Math.cos(eye.tilt); return { right: [ct, st, 0], up: [-st * se, ct * se, ce], back: [st * ce, -ct * ce, se] }; };
  const opening = () => { const w = canvas.clientWidth, h = canvas.clientHeight; return [FIELD * Math.max(1, w / h), FIELD * Math.max(1, h / w)]; };
  const along = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  function fit() {                          // as close as keeps all corners of the part's box in the picture
    const { right, up, back } = axes(), [wide, high] = opening();
    for (let i = 0; i < 8; i++) {
      const r = [0, 1, 2].map(k => (i >> k & 1 ? max : min)[k] - eye.at[k]);
      eye.far = Math.max(eye.far, along(r, back) + Math.max(Math.abs(along(r, right)) / wide, Math.abs(along(r, up)) / high) * 1.08);
    }
    draw();
  }

  let count = n, layer = layers.length - 1, shown = 0, playing = 0, queued = false;
  const draw = () => { if (!queued) { queued = true; requestAnimationFrame(paint); } };
  function paint() {
    queued = false;
    const ratio = Math.min(devicePixelRatio || 1, 2), w = Math.round(canvas.clientWidth * ratio), h = Math.round(canvas.clientHeight * ratio);
    if (!w || !h) return;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const paper = css('--surface'), { right, up, back } = axes(), pos = eye.at.map((c, k) => c + back[k] * eye.far);
    const dot = a => -along(a, pos), near = Math.max(eye.far * .02, .2), far = eye.far + radius + 700;
    const [wide, high] = opening(), fx = 1 / wide, fy = 1 / high;
    const view = times([fx, 0, 0, 0, 0, fy, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0],
      [right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, dot(right), dot(up), dot(back), 1]);
    gl.viewport(0, 0, w, h); gl.clearColor(...paper, 1); gl.enable(gl.DEPTH_TEST); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(plain.p); gl.uniformMatrix4fv(plain.at('view'), false, view); gl.uniform3f(plain.at('move'), 0, 0, 0);
    gl.bindVertexArray(gridArray); gl.uniform3fv(plain.at('ink'), css('--line')); gl.drawArrays(gl.LINES, outline, grid.length / 3 - outline);
    gl.uniform3fv(plain.at('ink'), css('--quiet')); gl.drawArrays(gl.LINES, 0, outline);
    if (count < n && count) {
      const i = count - 1; gl.bindVertexArray(coneArray); gl.uniform3fv(plain.at('ink'), css('--ink'));
      gl.uniform3f(plain.at('move'), ends[i * 4 + 2] * unit, ends[i * 4 + 3] * unit, levels[i * 2] * unit); gl.drawArrays(gl.TRIANGLES, 0, cone.length / 3);
    }
    gl.useProgram(lines.p); gl.bindVertexArray(linesArray); gl.uniformMatrix4fv(lines.at('view'), false, view); gl.uniform1f(lines.at('unit'), unit);
    gl.uniform1ui(lines.at('shown'), shown); gl.uniform1ui(lines.at('travel'), head.travel); gl.uniform1i(lines.at('first'), count < n ? layers[layer][1] : 0);
    gl.uniform1f(lines.at('fade'), .38); gl.uniform3fv(lines.at('paper'), paper); gl.uniform3fv(lines.at('colours'), COLOURS.flatMap(rgb));
    gl.drawArraysInstanced(gl.TRIANGLES, 0, box.length / 3, count);
  }

  const byLayer = $('[name=layer]'), byLine = $('[name=line]'), play = $('.play');
  byLayer.max = layers.length;
  function show(k, end) {                   // layer k, printed up to line `end`
    layer = k; count = end;
    byLayer.value = k + 1; byLine.max = endOf(k) - layers[k][1]; byLine.value = end - layers[k][1];
    $('.layer').textContent = `Layer ${k + 1} of ${layers.length}, ${layers[k][0].toFixed(2)} mm high`;
    byLayer.setAttribute('aria-valuetext', $('.layer').textContent);
    $('.line').textContent = `${Math.round(100 * byLine.value / byLine.max)}% of this layer`;
    byLine.setAttribute('aria-valuetext', $('.line').textContent);
    draw();
  }
  const pause = () => { playing = 0; play.textContent = 'Play'; };
  byLayer.oninput = () => { pause(); const k = byLayer.value - 1; show(k, endOf(k)); };
  byLine.oninput = () => { pause(); show(layer, layers[layer][1] + Math.max(1, +byLine.value)); };
  play.onclick = () => {
    if (playing) return pause();
    let at = count >= n ? 0 : count, last = performance.now(); const run = playing = last || 1;
    play.textContent = 'Pause';
    requestAnimationFrame(function step(now) {
      if (playing !== run) return;
      at = Math.min(n, at + n * Math.min(250, Math.max(0, now - last)) / 1000 / $('[name=speed]').value); last = now;
      const end = Math.max(1, Math.floor(at)); let k = at < layers[layer][1] ? 0 : layer;
      while (k + 1 < layers.length && layers[k + 1][1] < end) k++;
      show(k, end);
      at < n ? requestAnimationFrame(step) : pause();
    });
  };

  head.kinds.forEach((k, i) => {
    const travel = i === head.travel;
    if (!travel && !k.share) return;
    if (!travel) shown |= 1 << i;
    const label = document.createElement('label'), box = document.createElement('input'), dot = document.createElement('i');
    box.type = 'checkbox'; box.checked = !travel; dot.style.background = COLOURS[i];
    box.onchange = () => { shown ^= 1 << i; draw(); };
    label.append(box, dot, travel ? 'Travel, no plastic' : `${k.name} ${k.share < .01 ? '<1' : Math.round(k.share * 100)}%`);
    $('.kinds').append(label);
  });

  const touches = new Map();
  canvas.onpointerdown = e => { canvas.setPointerCapture(e.pointerId); touches.set(e.pointerId, [e.clientX, e.clientY]); };
  canvas.onpointerup = canvas.onpointercancel = e => touches.delete(e.pointerId);
  canvas.onpointermove = e => {
    const was = touches.get(e.pointerId); if (!was) return;
    const all = [...touches.values()], gap = () => { const t = [...touches.values()]; return Math.hypot(t[0][0] - t[1][0], t[0][1] - t[1][1]); }, before = all.length > 1 ? gap() : 0;
    const dx = e.clientX - was[0], dy = e.clientY - was[1]; touches.set(e.pointerId, [e.clientX, e.clientY]);
    if (all.length > 1) { zoom(before / Math.max(gap(), 1)); slide(dx / 2, dy / 2); }
    else if (e.buttons & 6 || e.shiftKey) slide(dx, dy);
    else { eye.turn -= dx * .008; eye.tilt = Math.max(-.2, Math.min(Math.PI / 2, eye.tilt + dy * .008)); }
    draw();
  };
  const zoom = by => { eye.far = Math.max(3, Math.min(1500, eye.far * by)); draw(); };
  const slide = (dx, dy) => {
    const s = 2 * FIELD * eye.far / Math.min(canvas.clientWidth, canvas.clientHeight), st = Math.sin(eye.turn), ct = Math.cos(eye.turn), se = Math.sin(eye.tilt);
    eye.at[0] -= (ct * dx + st * se * dy) * s; eye.at[1] -= (st * dx - ct * se * dy) * s; eye.at[2] += Math.cos(eye.tilt) * dy * s;
  };
  canvas.oncontextmenu = e => e.preventDefault();
  canvas.addEventListener('wheel', e => { e.preventDefault(); zoom(Math.exp(Math.max(-60, Math.min(60, e.deltaY * (e.deltaMode ? 33 : 1))) * .003)); }, { passive: false });
  canvas.onkeydown = e => {
    const turn = { ArrowLeft: [.1, 0], ArrowRight: [-.1, 0], ArrowUp: [0, .1], ArrowDown: [0, -.1] }[e.key];
    if (turn) { eye.turn += turn[0]; eye.tilt = Math.max(-.2, Math.min(Math.PI / 2, eye.tilt + turn[1])); draw(); }
    else if (e.key === '+' || e.key === '=') zoom(.85); else if (e.key === '-') zoom(1.18); else return;
    e.preventDefault();
  };
  root.querySelectorAll('[data-look]').forEach(b => b.onclick = () => look(...b.dataset.look.split(' ').map(Number)));
  canvas.addEventListener('webglcontextlost', () => { pause(); root.classList.remove('ready'); note.textContent = 'The picture was lost. Reload the page to draw it again.'; note.hidden = false; });
  new ResizeObserver(draw).observe(canvas);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
  look(-.6, .6); show(layers.length - 1, n);
  root.classList.add('ready'); note.hidden = true;
}

new IntersectionObserver((seen, watch) => {
  if (!seen.some(s => s.isIntersecting)) return;
  watch.disconnect();
  start().catch(e => { note.textContent = e.message; });
}, { rootMargin: '300px' }).observe(root);
