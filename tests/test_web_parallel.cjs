const assert = require('node:assert/strict');
const test = require('node:test');
require('../web/fluid-sim.js');
require('../web/fluid-parallel.js');

function reference(field, rhs, mask, nx, ny, iterations, a) {
  let old = field.slice();
  for (let iter = 0; iter < iterations; iter++) {
    const next = old.slice();
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const k = y * nx + x;
        if (mask[k]) continue;
        if (a === null && x === nx - 1) { next[k] = 0; continue; }
        const adjacent = [];
        function addFace(i) {
          if (!mask[i]) adjacent.push(old[i]);
          else if (a !== null) adjacent.push(0);
        }
        if (x > 0) addFace(k - 1);
        if (x + 1 < nx) addFace(k + 1);
        if (y > 0) addFace(k - nx);
        if (y + 1 < ny) addFace(k + nx);
        const n = adjacent.length, sum = adjacent.reduce((total, item) => total + item, 0);
        next[k] = a === null ? (n ? (sum - rhs[k]) / n : 0) : (rhs[k] + a * sum) / (1 + a * n);
      }
    }
    old = next;
  }
  return old;
}

test('halo batches match whole-grid Jacobi across uneven strips, masks and outlet', () => {
  const nx = 13, ny = 19, n = nx * ny;
  const mask = Uint8Array.from({ length: n }, (_, i) => +(i % 17 === 0 || i % 23 === 3));
  const initial = Float32Array.from({ length: n }, (_, i) => Math.cos(i * 2));
  const rhs = Float32Array.from({ length: n }, (_, i) => Math.sin(i * 7));
  for (const a of [null, 0.18]) {
    for (const strips of [2, 4, 16]) {
      let field = initial.slice();
      for (const count of [8, 8, 3]) {
        const next = new Float32Array(n);
        for (let tile = 0; tile < strips; tile++) {
          const start = Math.floor(tile * ny / strips), end = Math.floor((tile + 1) * ny / strips);
          const first = Math.max(0, start - count), last = Math.min(ny, end + count);
          const slice = data => data.slice(first * nx, last * nx);
          const values = [slice(field)], sources = [slice(rhs)];
          if (a !== null) { values.push(slice(field)); sources.push(slice(rhs)); }
          const output = FluidParallel.solveStripe({ nx, ny, first, last, start, end, count, a,
            mask: slice(mask), fields: values, rhs: sources });
          if (a !== null) assert.deepEqual(output[0], output[1]);
          next.set(output[0], start * nx);
        }
        field = next;
      }
      assert.deepEqual(field, reference(initial, rhs, mask, nx, ny, 19, a));
    }
  }
});

test('vorticity of u=y and v=0 is -1 in the interior', () => {
  const f = new FluidSim.Fluid({ nx: 5, ny: 5, dt: 1, uInf: 1, iters: 10, vcg: .08, D: 2, re: 300, shapes: [] });
  for (let k = 0; k < f.u.length; k++) f.u[k] = Math.floor(k / f.nx);
  f.v.fill(0);
  assert.equal(f.vorticity()[12], -1);
});
