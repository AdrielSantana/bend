// Web Gpu
// =======

// The device a page's `!` runs on, for gpu_web.c: the program's worker holds
// it, and waits for it where the program stands (JSPI). GPU, defined before
// this text, is what wgsl.ts made of the program: the kernels' text, their
// tables and a layout, whose places count u32 words; null for a program with
// no `!`. Of the corpus M holds what the kernels change by atomics, P the
// rest and S the lanes' own.

// What the page's 4 GiB have left for gpu_far, the pool's stacks apart.
const ROOM = 1440 * 2 ** 20;

// any takes a software device too, and has the first `!` wait for the shader;
// tell is told where the `!`s run; turn gives the event loop a turn, in which
// a shader that is ready is heard of. mod is the program's module.
function gpu_lane({ mod, any, tell, turn }) {
  const L      = GPU?.layout;
  const rounds = new Map();
  let state = 0, bad = null, count = 0, pages = 0, opened;
  let dev, M, P, S, back, group, kernels;

  // The adapter, the device and its buffers, then the shader's compiling,
  // which is not waited for: `opened` ends with it.
  async function start(kb, stat, at, len, heap) {
    const since = performance.now();
    const ad = await navigator.gpu?.requestAdapter({
      powerPreference: "high-performance" });
    if (!L || !ad) {
      throw Error(L ? "the browser lends no GPU"
        : "the module holds no GPU program");
    }
    const { vendor, architecture, isFallbackAdapter } = ad.info;
    const name = [vendor, architecture].filter(Boolean).join(" ");
    const most = Math.min(ad.limits.maxBufferSize,
      ad.limits.maxStorageBufferBindingSize, ROOM - 33 * 2 ** 20 * mod.threads);
    pages = Math.max(0, Math.floor((256 * kb - L.HEAP - L.BANK_END)
      / (L.PAGE + L.BANK_PAGE)));
    const size = 4 * (L.HEAP + pages * (L.PAGE + L.BANK_PAGE) + L.BANK_END);
    if (!any && (isFallbackAdapter || architecture === "swiftshader")) {
      throw Error(name + " is software");
    }
    if (size > most) {
      throw Error(`a heap of ${size} bytes is over the ${most} there is for it`);
    }
    dev = await ad.requestDevice({ requiredLimits: { maxBufferSize: size,
      maxStorageBufferBindingSize: size } });
    dev.lost.then(({ message }) => bad ??= "the GPU was lost: " + message);
    dev.onuncapturederror = ({ error }) => bad ??= error.message;
    const U = GPUBufferUsage;
    const buffer = (words) => dev.createBuffer({ size: 4 * words,
      usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
    const T = buffer(GPU.tab.length);
    [M, P]  = [buffer(size / 4), buffer(size / 4)];
    S       = buffer(L.S + (kb >> 10) * L.ROW);
    dev.queue.writeBuffer(T, 0, new Uint32Array(GPU.tab));
    dev.queue.writeBuffer(P, 8 * at, mod.HEAPU32, stat / 4, 2 * len);
    const types = ["storage", "read-only-storage", "storage", "storage"];
    const bind  = dev.createBindGroupLayout({ entries: types.map((type, binding) =>
      ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
    group = dev.createBindGroup({ layout: bind, entries: [M, T, P, S]
      .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [bind] });
    const module = dev.createShaderModule({ code: GPU.text });
    opened = Promise.all(L.kernels.map(async ([entryPoint, n]) =>
      [await dev.createComputePipelineAsync({ layout, compute: { module,
        entryPoint } }), n])).then((all) => {
      if (bad) {
        throw Error(bad);
      }
      kernels = all;
      state   = 1;
      tell(`on ${name}, its shader compiled in ${
        ((performance.now() - since) / 1000).toFixed(1)} s`);
    }).catch(refuse);
    mod.HEAPU32.set([L.HEAP / 2, pages], heap / 4);
    tell(`on the cores while ${name} compiles the shader`);
  }

  function refuse(e) {
    state = 2;
    dev?.destroy();
    tell("on the cores: " + (bad ?? e.message));
  }

  // Sends what enc holds and waits for it: the program's memory has then the
  // parts it copied, each [a buffer, its byte, how many, the address here].
  async function read(enc, parts) {
    const size = parts.reduce((sum, [,, len]) => sum + len, 0);
    if (!(back?.size >= size)) {
      back?.destroy();
      back = dev.createBuffer({ size: Math.max(size, 1 << 16),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    let to = 0;
    for (const [from, at, len] of parts) {
      enc.copyBufferToBuffer(from, at, back, to, len);
      to += len;
    }
    dev.queue.submit([enc.finish()]);
    try {
      await back.mapAsync(GPUMapMode.READ, 0, size);
    } catch (e) {
      await turn();
      bad ??= e.message;
    }
    if (bad) {
      throw Error("a ! failed on the GPU: " + bad);
    }
    const got = new Uint8Array(back.getMappedRange(0, size));
    to = 0;
    for (const [,, len, ptr] of parts) {
      mod.HEAPU8.set(got.subarray(to, to + len), ptr);
      to += len;
    }
    back.unmap();
  }

  // gpu_web.c's runs: the device's u64 word, how many, the address here, and
  // whether they are an array's. An address past 2 GiB comes negative.
  const runs = (ptr, n) => Array.from({ length: n }, (_, i) =>
    mod.HEAPU32.slice((ptr >>> 2) + 4 * i, (ptr >>> 2) + 4 * i + 4));

  return {
    open: (...at) => start(...at).catch(refuse),
    async state() {
      await (any ? opened : turn());
      return state;
    },
    // Runs go to P, and an array's to M as well where the program has atomics
    // on arrays. Then nodes whose shared cells hold their counts go to M.
    send(ptr, n, counts) {
      for (const [at, len, from, buf] of runs(ptr, n)) {
        const put = (to) => dev.queue.writeBuffer(to, 8 * at, mod.HEAPU32,
          from / 4, 2 * len);
        if (!counts) {
          put(P);
        }
        if (counts ? !buf : buf && L.atomics) {
          put(M);
        }
      }
    },
    // The bang of the task `lo`, `hi`, on a heap with nothing but its `top`
    // pages. A round is every kernel in turn, and the first, the plan, is what
    // ends the bang: a submit ends on a plan, and the next goes on after it.
    // The first takes as many rounds as the def's last bang did.
    async bang(lo, hi, top, far) {
      const at    = (name) => mod.HEAPU32[(far >>> 2) + L[name]];
      const head  = new Uint32Array(L.BANK + 6 * 32);
      const clear = dev.createCommandEncoder();
      const [plan, ...rest] = kernels;
      let turns = [plan];
      head[L.BUMP]   = top;
      head[L.CAP]    = pages;
      head[L.QUEUED] = 1;
      head[L.ROUND]  = count;
      clear.clearBuffer(S, 0, 4 * L.QUEUE);
      dev.queue.submit([clear.finish()]);
      dev.queue.writeBuffer(M, 0, head);
      dev.queue.writeBuffer(S, 4 * (L.QUEUE + L.SIDE_LEN),
        new Uint32Array([lo, hi]));
      for (let k = rounds.get(hi) ?? 4;; k *= 2) {
        const enc  = dev.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setBindGroup(0, group);
        for (let i = 0; i < Math.min(k, 64); i += 1) {
          turns.push(...rest, plan);
        }
        for (const [line, n] of turns) {
          pass.setPipeline(line);
          pass.dispatchWorkgroups(n);
        }
        pass.end();
        await read(enc, [[M, 0, 4 * L.ROOT, far >>> 0],
          [P, 4 * L.ROOT, 8 * L.resw, (far >>> 0) + 4 * L.ROOT]]);
        if (at("STOP") !== 0) {
          break;
        }
        turns = [];
      }
      rounds.set(hi, Math.max(1, at("ROUND") - count));
      count = at("ROUND");
    },
    fetch: (ptr, n) => read(dev.createCommandEncoder(), runs(ptr, n).map(
      ([at, len, to, buf]) => [buf && L.atomics ? M : P, 8 * at, 8 * len, to])),
    why(code, text, max) {
      const why = new TextEncoder().encode(L.errors[code] ?? "error " + code);
      mod.HEAPU8.set(why.subarray(0, max - 1), text);
    },
  };
}
