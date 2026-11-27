const subtract = (a, b) => a.map((v, i) => v - b[i]);
const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalized = a => { const length = Math.hypot(...a) || 1; return a.map(v => v / length); };

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return out;
}

export class GeometryViewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.scene = null;
    this.buffers = [];
    this.view = 'compare';
    this.reset(false);
    this.gl = canvas.getContext('webgl', { antialias: true, alpha: true });
    if (this.gl) this.initGL();
    else this.context = canvas.getContext('2d');
    let drag = null;
    canvas.addEventListener('pointerdown', event => { drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId); });
    canvas.addEventListener('pointermove', event => {
      if (!drag) return;
      this.yaw -= (event.clientX - drag[0]) * .009;
      this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (event.clientY - drag[1]) * .009));
      drag = [event.clientX, event.clientY]; this.draw();
    });
    for (const type of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(type, () => { drag = null; });
    canvas.addEventListener('wheel', event => { event.preventDefault(); this.zoom = Math.max(.25, Math.min(6, this.zoom * Math.exp(-event.deltaY * .001))); this.draw(); }, { passive: false });
    canvas.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home'].includes(event.key)) return;
      event.preventDefault();
      if (event.key === 'Home') this.reset();
      else { this.yaw += event.key === 'ArrowLeft' ? -.1 : event.key === 'ArrowRight' ? .1 : 0; this.pitch = Math.max(-1.4, Math.min(1.4, this.pitch + (event.key === 'ArrowUp' ? .1 : event.key === 'ArrowDown' ? -.1 : 0))); this.draw(); }
    });
    new ResizeObserver(() => this.draw()).observe(canvas);
  }

  reset(draw = true) { this.yaw = -.9; this.pitch = .55; this.zoom = 1; if (draw) this.draw(); }
  setView(view) { this.view = view; this.draw(); }
  clear() { this.scene = null; this.draw(); }

  setScene(scene) {
    this.scene = scene;
    const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
    for (const cloud of [scene.current_mesh?.vertices, scene.result_mesh?.vertices, scene.current_points, scene.target_points]) {
      for (const point of cloud || []) for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], point[k]); max[k] = Math.max(max[k], point[k]); }
    }
    this.center = min.map((v, k) => (v + max[k]) / 2);
    this.scale = Math.max(...max.map((v, k) => v - min[k]), .0001) / 1.7;
    if (this.gl) this.buildBuffers();
    this.draw();
  }

  initGL() {
    const gl = this.gl;
    const shader = (type, source) => { const s = gl.createShader(type); gl.shaderSource(s, source); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(s)); return s; };
    this.program = gl.createProgram();
    gl.attachShader(this.program, shader(gl.VERTEX_SHADER, `attribute vec3 position; attribute vec3 normal; uniform mat4 mvp; uniform float pointSize; varying vec3 vNormal; void main(){ gl_Position=mvp*vec4(position,1.0); gl_PointSize=pointSize; vNormal=normal; }`));
    gl.attachShader(this.program, shader(gl.FRAGMENT_SHADER, `precision mediump float; uniform vec4 color; uniform bool points; varying vec3 vNormal; void main(){ if(points && distance(gl_PointCoord,vec2(.5))>.5) discard; float light=points?1.0:.48+.52*abs(dot(normalize(vNormal),normalize(vec3(.4,-.5,.85)))); gl_FragColor=vec4(color.rgb*light,color.a); }`));
    gl.linkProgram(this.program); if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw Error('三维视图初始化失败');
    this.attributes = ['position', 'normal'].map(name => gl.getAttribLocation(this.program, name));
    this.uniforms = Object.fromEntries(['mvp', 'color', 'points', 'pointSize'].map(name => [name, gl.getUniformLocation(this.program, name)]));
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  }

  buildBuffers() {
    const gl = this.gl;
    for (const item of this.buffers) gl.deleteBuffer(item.buffer);
    this.buffers = [];
    const add = (role, values, mode, color) => { const buffer = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.STATIC_DRAW); this.buffers.push({ role, buffer, count: values.length / 6, mode, color }); };
    for (const [role, mesh, color] of [['current', this.scene.current_mesh, [.59, .69, .77, 1]], ['result', this.scene.result_mesh, [.27, .84, .69, 1]]]) {
      if (!mesh) continue;
      const values = [];
      for (const triangle of mesh.triangles) {
        const vertices = triangle.map(i => mesh.vertices[i]);
        const normal = normalized(cross(subtract(vertices[1], vertices[0]), subtract(vertices[2], vertices[0])));
        for (const point of vertices) values.push(...point.map((v, k) => (v - this.center[k]) / this.scale), ...normal);
      }
      add(role, values, gl.TRIANGLES, color);
    }
    for (const [role, points, color] of [['target', this.scene.target_points, [.97, .71, .41, .8]], ['current_points', this.scene.current_points, [.54, .68, .8, .7]]]) {
      const values = [];
      for (const point of points || []) values.push(...point.map((v, k) => (v - this.center[k]) / this.scale), 0, 0, 1);
      add(role, values, gl.POINTS, color);
    }
  }

  visible(role) { return this.view === 'compare' ? ['current', 'target', 'result'].includes(role) : this.view === role; }

  draw() {
    const width = this.canvas.clientWidth, height = this.canvas.clientHeight;
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(width * ratio); this.canvas.height = Math.round(height * ratio);
    if (!this.gl) { this.drawCanvas(width, height, ratio); return; }
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.scene) return;
    gl.useProgram(this.program);
    const eye = [4 * Math.cos(this.yaw) * Math.cos(this.pitch), 4 * Math.sin(this.yaw) * Math.cos(this.pitch), 4 * Math.sin(this.pitch)];
    const z = normalized(eye), x = normalized(cross([0, 0, 1], z)), y = cross(z, x);
    const view = [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, eye), -dot(y, eye), -dot(z, eye), 1];
    const vertical = 1.16 / this.zoom, horizontal = vertical * width / height;
    const projection = [1 / horizontal, 0, 0, 0, 0, 1 / vertical, 0, 0, 0, 0, -2 / 19.9, 0, 0, 0, -20.1 / 19.9, 1];
    gl.uniformMatrix4fv(this.uniforms.mvp, false, multiply(projection, view));
    gl.uniform1f(this.uniforms.pointSize, 2.2 * ratio);
    const items = this.buffers.filter(item => this.visible(item.role)).sort((a, b) => (a.role === 'current') - (b.role === 'current'));
    for (const item of items) {
      gl.bindBuffer(gl.ARRAY_BUFFER, item.buffer);
      this.attributes.forEach((attribute, i) => { gl.enableVertexAttribArray(attribute); gl.vertexAttribPointer(attribute, 3, gl.FLOAT, false, 24, i * 12); });
      const color = [...item.color];
      if (item.role === 'current' && this.view === 'compare') color[3] = this.scene.result_mesh ? .22 : .65;
      gl.depthMask(color[3] === 1); gl.uniform4fv(this.uniforms.color, color); gl.uniform1i(this.uniforms.points, item.mode === gl.POINTS);
      gl.drawArrays(item.mode, 0, item.count);
    }
    gl.depthMask(true);
  }

  drawCanvas(width, height, ratio) {
    const ctx = this.context;
    if (!ctx) return;
    ctx.scale(ratio, ratio); ctx.clearRect(0, 0, width, height);
    if (!this.scene) return;
    const factor = height / 2.32 * this.zoom;
    const project = point => { const [x, y, z] = point.map((v, k) => (v - this.center[k]) / this.scale); const horizontal = -Math.sin(this.yaw) * x + Math.cos(this.yaw) * y; const depth = Math.cos(this.yaw) * x + Math.sin(this.yaw) * y; return [width / 2 + horizontal * factor, height / 2 + (Math.sin(this.pitch) * depth - Math.cos(this.pitch) * z) * factor, Math.cos(this.pitch) * depth + Math.sin(this.pitch) * z]; };
    for (const [role, mesh, color] of [['result', this.scene.result_mesh, [72, 205, 170]], ['current', this.scene.current_mesh, [148, 172, 192]]]) {
      if (!mesh || !this.visible(role)) continue;
      const vertices = mesh.vertices.map(project), triangles = mesh.triangles.map(t => t.map(i => vertices[i])).sort((a, b) => (a[0][2] + a[1][2] + a[2][2]) - (b[0][2] + b[1][2] + b[2][2]));
      ctx.globalAlpha = role === 'current' && this.view === 'compare' ? .28 : 1;
      for (const [a, b, c] of triangles) { const shade = .7 + .25 * Math.min(1, Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / (factor * factor * .2)); ctx.fillStyle = `rgb(${color.map(v => Math.round(v * shade)).join(',')})`; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.lineTo(c[0], c[1]); ctx.closePath(); ctx.fill(); }
    }
    ctx.globalAlpha = .8;
    if (this.visible('target')) { ctx.fillStyle = '#edb575'; for (const point of this.scene.target_points || []) { const p = project(point); ctx.fillRect(p[0], p[1], 1.5, 1.5); } }
    ctx.globalAlpha = 1;
  }
}
