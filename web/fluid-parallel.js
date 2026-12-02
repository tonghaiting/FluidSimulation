/* CPU Web Workers for strip-based Jacobi, including file:// and static hosting. */
(function (global) {
  'use strict';

  function solveStripe(job) {
    const { nx, ny, first, last, start, end, count, a, mask, rhs } = job;
    const pressure = a === null;
    let src = job.fields;
    let dst = src.map(field => new Float32Array(field.length));
    const rows = last - first;
    const neighbors = new Uint8Array(rows * nx);
    const solid = 128, outlet = 129;
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < nx; x++) {
        const k = y * nx + x;
        if (mask[k]) { neighbors[k] = solid; continue; }
        if (pressure && x === nx - 1) { neighbors[k] = outlet; continue; }
        const left = x > 0, right = x + 1 < nx, top = y > 0, bottom = y + 1 < rows;
        const open = (left && !mask[k - 1] ? 1 : 0) | (right && !mask[k + 1] ? 2 : 0)
          | (top && !mask[k - nx] ? 4 : 0) | (bottom && !mask[k + nx] ? 8 : 0);
        // Velocity counts in-domain solid faces with value zero.
        const domainDegree = +left + +right + +top + +bottom;
        neighbors[k] = pressure ? open : open | (domainDegree << 4);
      }
    }
    const degree = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4];
    for (let iter = 0; iter < count; iter++) {
      // Each sweep consumes one halo row. Physical boundaries stay inside the valid domain.
      const from = (first === 0 ? 0 : iter + 1) * nx;
      const until = (last === ny ? rows : rows - iter - 1) * nx;
      for (let field = 0; field < src.length; field++) {
        const old = src[field], next = dst[field], fixed = rhs[field];
        for (let k = from; k < until; k++) {
          const edges = neighbors[k];
          if (edges === solid) { next[k] = old[k]; continue; }
          if (edges === outlet) { next[k] = 0; continue; }
          const sum = (edges & 1 ? old[k - 1] : 0) + (edges & 2 ? old[k + 1] : 0)
            + (edges & 4 ? old[k - nx] : 0) + (edges & 8 ? old[k + nx] : 0);
          const n = pressure ? degree[edges] : edges >> 4;
          next[k] = pressure ? (n ? (sum - fixed[k]) / n : 0) : (fixed[k] + a * sum) / (1 + a * n);
        }
      }
      [src, dst] = [dst, src];
    }
    return src.map(field => field.slice((start - first) * nx, (end - first) * nx));
  }

  function receive(event) {
    try {
      const fields = solveStripe(event.data);
      self.postMessage({ fields }, fields.map(field => field.buffer));
    } catch (error) {
      self.postMessage({ error: error.message || String(error) });
    }
  }

  if (typeof WorkerGlobalScope !== 'undefined' && global instanceof WorkerGlobalScope) {
    global.onmessage = receive;
    return;
  }

  const script = global.document && global.document.currentScript;
  const scriptURL = script && script.src;
  class WorkerFailure extends Error {}

  class Pool {
    static get supported() {
      return typeof global.Worker === 'function' && typeof global.Blob === 'function'
        && global.URL && typeof global.URL.createObjectURL === 'function';
    }

    constructor(count) {
      this.slots = [];
      this.closed = false;
      if (!Pool.supported) throw new WorkerFailure('浏览器未提供 Web Worker');
      let blobURL;
      try {
        const external = scriptURL && /^https?:/.test(scriptURL);
        if (!external) {
          const source = `${solveStripe.toString()}\nself.onmessage = ${receive.toString()};`;
          blobURL = global.URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
        }
        for (let i = 0; i < count; i++) {
          const worker = new Worker(external ? scriptURL : blobURL);
          const slot = { worker, pending: null };
          worker.onmessage = event => {
            if (slot.pending) slot.pending(event.data.error, event.data.fields);
          };
          worker.onerror = event => this.close(new WorkerFailure(event.message || 'Worker 启动失败'));
          worker.onmessageerror = () => this.close(new WorkerFailure('Worker 数据传输失败'));
          this.slots.push(slot);
        }
      } catch (error) {
        const failure = new WorkerFailure(error.message || String(error));
        this.close(failure);
        throw failure;
      } finally {
        if (blobURL) global.URL.revokeObjectURL(blobURL);
      }
    }

    close(reason = new WorkerFailure('Worker 已关闭')) {
      this.closed = true;
      for (const slot of this.slots) {
        slot.worker.terminate();
        if (slot.pending) slot.pending(reason);
      }
    }

    request(slot, job) {
      return new Promise((resolve, reject) => {
        if (this.closed) { reject(new WorkerFailure('Worker 已关闭')); return; }
        const timeout = setTimeout(() => this.close(new WorkerFailure('Worker 未响应')), 10000);
        slot.pending = (error, fields) => {
          clearTimeout(timeout);
          slot.pending = null;
          if (error) reject(error instanceof WorkerFailure ? error : new WorkerFailure(error));
          else resolve(fields);
        };
        const transfer = [...job.fields, ...job.rhs, job.mask].map(field => field.buffer);
        try { slot.worker.postMessage(job, transfer); }
        catch (error) { slot.pending(error.message || String(error)); }
      });
    }

    async solve(fields, rhs, mask, nx, ny, iterations, a) {
      const slots = this.slots;
      for (let iter = 0; iter < iterations;) {
        const count = Math.min(8, iterations - iter);
        const jobs = slots.map((slot, index) => {
          const start = Math.floor(index * ny / slots.length);
          const end = Math.floor((index + 1) * ny / slots.length);
          const first = Math.max(0, start - count), last = Math.min(ny, end + count);
          const copy = field => field.slice(first * nx, last * nx);
          const job = { nx, ny, start, end, first, last, count, a, mask: copy(mask),
                        fields: fields.map(copy), rhs: rhs.map(copy) };
          return this.request(slot, job).then(result => ({ start, result }));
        });
        for (const { start, result } of await Promise.all(jobs)) {
          result.forEach((field, i) => fields[i].set(field, start * nx));
        }
        iter += count;
      }
    }

    async step(fluid) {
      this.working = fluid.copyForStep(this.working);
      await this.working.stepParallel(this);
      return this.working;
    }
  }

  global.FluidParallel = { Pool, WorkerFailure, solveStripe };
})(typeof window !== 'undefined' ? window : globalThis);
