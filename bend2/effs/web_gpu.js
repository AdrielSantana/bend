// Web Gpu
// =======

// The device a page's `!` runs on, for gpu_web.c: the program's worker holds
// it, waits for it where the program stands (JSPI), and draws by it the Images
// that stay there. GPU, defined before this text, is what wgsl.ts made of the
// program: the kernels' text, their tables and a layout, whose places count
// u32 words; null for a program with no `!`. Of the corpus M holds what the
// kernels change by atomics, P the rest and S the lanes' own. E is the error's
// word alone: a lane that goes on after one may store anywhere in the others.

// What the page's 4 GiB have left for gpu_far, the pool's stacks apart.
const ROOM = 1440 * 2 ** 20;

// An Image as window_web.c has it on the cores: a Qua's node is four terms,
// its quarters while the square is over a pixel and then its first alone. A
// term of 64 bits has its tag in 56..62, a Qua's 2, its top bit for a shared
// one, whose cell holds the node's place over 24 bits, and a Pix's colour
// below, whose top byte is an overlay's opacity.
const DRAW = `
@group(0) @binding(0) var<storage, read> P: array<u32>;
@group(0) @binding(1) var<uniform> root: vec4<u32>;

@vertex
fn all(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
  return vec4<f32>(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn one(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
  let x = u32(p.x);
  let y = u32(p.y);
  var t = root.xy;
  var s = root.z;
  for (var k = 0u; k < 64u; k++) {
    if (((t.y >> 24u) & 127u) != 2u) {
      break;
    }
    var at = t.x;
    if (t.y >> 31u != 0u) {
      at = (P[2u * at] >> 24u) | (P[2u * at + 1u] << 8u);
    }
    s >>= 1u;
    at += select(0u, 1u, (x & s) != 0u) + select(0u, 2u, (y & s) != 0u);
    t = vec2<u32>(P[2u * at], P[2u * at + 1u]);
  }
  let c = unpack4x8unorm(t.x);
  let a = select(c.a, 1.0, root.w != 0u);
  return vec4<f32>(c.bgr * a, a);
}
`;

// What binds the kernels' buffers on a device, and what has them compiled.
function gpu_kernels(dev) {
  const types  = ["storage", "read-only-storage", "storage", "storage",
    "storage"];
  const bind   = dev.createBindGroupLayout({ entries: types.map((type, binding) =>
    ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type } })) });
  const layout = dev.createPipelineLayout({ bindGroupLayouts: [bind] });
  const module = dev.createShaderModule({ code: GPU.text });
  return { bind, make: () => Promise.all(GPU.layout.kernels.map(
    async ([entryPoint, n]) => [await dev.createComputePipelineAsync({ layout,
      compute: { module, entryPoint } }), n])) };
}

const gpu_adapter = () => navigator.gpu?.requestAdapter({
  powerPreference: "high-performance" });

// Has the browser compile the shader before a program runs. It keeps what it
// made, so a run's own device waits for this and then has it at once: asked
// for twice it would be compiled twice. Nothing is wrong if it cannot be.
let warming = null;

export function warm() {
  return warming ??= (async () => {
    const dev = GPU && await (await gpu_adapter())?.requestDevice();
    await (dev && gpu_kernels(dev).make());
    dev?.destroy();
  })().catch(() => {});
}

// any takes a software device too, and has the first `!` wait for the shader;
// tell is told where the `!`s run; turn gives the event loop a turn, in which
// a shader that is ready is heard of. mod is the program's module, draws
// whether it has a canvas, and warmed ends when the page's warm() has.
function gpu_lane({ mod, any, tell, turn, draws, warmed }) {
  const L      = GPU?.layout;
  const rounds = new Map();
  let state = 0, where = "", bad = null, count = 0, pages = 0, late = false, opened;
  let dev, E, M, P, Q, S, back, group, sheet, kernels, brush, canvases;

  // The adapter, the device and its buffers, then the shader's compiling,
  // which is not waited for: `opened` ends with it.
  async function start(kb, stat, at, len, heap) {
    const since = performance.now();
    const ad = await gpu_adapter();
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
    E       = buffer(1);
    dev.queue.writeBuffer(T, 0, new Uint32Array(GPU.tab));
    dev.queue.writeBuffer(P, 8 * at, mod.HEAPU32, stat / 4, 2 * len);
    const { bind, make } = gpu_kernels(dev);
    group = dev.createBindGroup({ layout: bind, entries: [M, T, P, S, E]
      .map((buffer, binding) => ({ binding, resource: { buffer } })) });
    opened = Promise.all([draws && easel(), warmed.then(make)]).then((all) => {
      if (bad) {
        throw Error(bad);
      }
      [brush, kernels] = all;
      state   = 1;
      where   = `on ${name}, its shader compiled in ${
        ((performance.now() - since) / 1000).toFixed(1)} s`;
      tell(where);
    }).catch(refuse);
    mod.HEAPU32.set([L.HEAP / 2, pages, L.atomics ? 1 : 0,
      size / 4 - (size >>> 12) - 1], heap / 4);
    tell(`on the cores while ${name} compiles the shader`);
  }

  // What draw needs: two canvases, a frame's and an overlay's.
  async function easel() {
    const module = dev.createShaderModule({ code: DRAW });
    const format = navigator.gpu.getPreferredCanvasFormat();
    Q        = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM
      | GPUBufferUsage.COPY_DST });
    canvases = ["opaque", "premultiplied"].map((alphaMode) => {
      const ctx = new OffscreenCanvas(1, 1).getContext("webgpu");
      ctx.configure({ device: dev, format, alphaMode });
      return ctx;
    });
    const line = await dev.createRenderPipelineAsync({ layout: "auto",
      vertex: { module }, fragment: { module, targets: [{ format }] } });
    sheet = dev.createBindGroup({ layout: line.getBindGroupLayout(0),
      entries: [P, Q].map((buffer, binding) =>
        ({ binding, resource: { buffer } })) });
    return line;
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
      mod.HEAPU8.set(got.subarray(to, to + len), ptr >>> 0);
      to += len;
    }
    back.unmap();
  }

  // A pass of these kernels in order, each with its groups.
  function encode(turns) {
    const enc  = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setBindGroup(0, group);
    for (const [line, n] of turns) {
      pass.setPipeline(line);
      pass.dispatchWorkgroups(n);
    }
    pass.end();
    return enc;
  }

  // gpu_web.c's runs: the device's u32 word, how many, the address here, and
  // whether they are of M. An address past 2 GiB comes negative.
  const runs = (ptr, n) => Array.from({ length: n }, (_, i) => {
    const [at, len, mem, m] = mod.HEAPU32.subarray((ptr >>> 2) + 4 * i);
    return [m ? M : P, 4 * at, 4 * len, mem];
  });

  return {
    open: (...at) => start(...at).catch(refuse),
    async state() {
      await (any ? opened : turn());
      return state;
    },
    send(ptr, n) {
      for (const [to, at, len, mem] of runs(ptr, n)) {
        dev.queue.writeBuffer(to, at, mod.HEAPU8, mem, len);
      }
    },
    fetch: (ptr, n) => read(dev.createCommandEncoder(), runs(ptr, n)),
    // Arrays the lanes made, each to its twin, whose byte a run has for its
    // address: through a buffer, since none is copied into itself.
    move(ptr, n) {
      const of = L.atomics ? M : P;
      for (const [, at, len, to] of runs(ptr, n)) {
        const enc = dev.createCommandEncoder();
        const by  = dev.createBuffer({ size: len, usage: GPUBufferUsage.COPY_SRC
          | GPUBufferUsage.COPY_DST });
        enc.copyBufferToBuffer(of, at, by, 0, len);
        enc.copyBufferToBuffer(by, 0, of, to, len);
        dev.queue.submit([enc.finish()]);
        by.destroy();
      }
    },
    // What the last bang left for a round more is freed, before the host lays
    // anything over it.
    flush() {
      if (late) {
        dev.queue.submit([encode(kernels.slice(1)).finish()]);
      }
      late = false;
    },
    // The bang of the task `lo`, `hi`, after the n drops, on what the last one
    // left of the lanes' heap or on a fresh one; the m runs of `told` are the
    // marks it reads. A round is every kernel in turn, and the first, the plan,
    // is what ends the bang: a submit ends on a plan, and the next goes on
    // after it. A def's first submit is a round, and each next one takes twice
    // as many, or half after one that held the GPU, and the screen, for over
    // 50 ms; its next bang goes in one if none did. Answers how many of the
    // host's own blocks the lanes let go of.
    async bang({ lo, hi, low, high, fresh, drop, n, told, m, far }) {
      const at    = (name) => mod.HEAPU32[(far >>> 2) + L[name]];
      const head  = new Uint32Array(fresh ? L.BANK + 6 * 32 : L.ROOT);
      const drops = mod.HEAPU32.slice(drop >>> 2, (drop >>> 2) + 2 * n);
      const marks = runs(told, m);
      const clear = dev.createCommandEncoder();
      const [plan, ...rest] = kernels;
      if (fresh) {
        clear.clearBuffer(S, 0, 4 * L.QUEUE);
      } else {
        head.set(mod.HEAPU32.subarray(far >>> 2, (far >>> 2) + L.ROOT));
      }
      for (const [of, from, len] of marks) {
        clear.clearBuffer(of, from, len);
      }
      dev.queue.submit([clear.finish()]);
      for (const [name, x] of Object.entries({ CAP: pages, SIDE: 0, QUEUED: n,
        HELD: drops.filter((x, i) => i % 2 && x >>> 31).length, TASKS: 0,
        STOP: 0, ROUND: count, LOW: low, HIGH: high, GONE: 0, DONE: 0 })) {
        head[L[name]] = x;
      }
      head.set([lo, hi], L.FIRST);
      dev.queue.writeBuffer(M, 0, head);
      dev.queue.writeBuffer(E, 0, new Uint32Array(1));
      dev.queue.writeBuffer(S, 4 * (L.QUEUE + L.SIDE_LEN), drops);
      let turns = [plan], k = rounds.get(hi) ?? 1, slow = false, sent = 1;
      do {
        for (let i = 0; i < k; i += 1) {
          turns.push(...rest, plan);
        }
        const since = performance.now();
        sent += k;
        await read(encode(turns), [[M, 0, 4 * L.ROOT, far], [E, 0, 4,
          far + 4 * L.ERROR], [P, 4 * L.ROOT, 8 * L.resw, far + 4 * L.ROOT],
          ...marks]);
        const over = performance.now() - since > 50;
        slow ||= over;
        k     = over ? Math.ceil(k / 2) : slow ? k : Math.min(2 * k, 64);
        turns = [];
      } while (at("STOP") === 0);
      late  = at("LATE") !== 0;
      if (at("ERROR") !== 0) {
        count += sent;
        return 0;
      }
      rounds.set(hi, slow ? k : Math.min(at("ROUND") - count, 64));
      count = at("ROUND");
      return at("GONE");
    },
    // Draws the Image `lo`, `hi`, w x h, as a bitmap.
    draw(lo, hi, w, h, opaque) {
      const size = 2 ** Math.ceil(Math.log2(Math.max(w, h)));
      const off  = canvases[opaque ? 0 : 1];
      if (off.canvas.width !== w || off.canvas.height !== h) {
        Object.assign(off.canvas, { width: w, height: h });
      }
      dev.queue.writeBuffer(Q, 0, new Uint32Array([lo, hi, size, +opaque]));
      const enc  = dev.createCommandEncoder();
      const pass = enc.beginRenderPass({ colorAttachments: [{ loadOp: "clear",
        storeOp: "store", view: off.getCurrentTexture().createView() }] });
      pass.setPipeline(brush);
      pass.setBindGroup(0, sheet);
      pass.draw(3);
      pass.end();
      dev.queue.submit([enc.finish()]);
      return off.canvas.transferToImageBitmap();
    },
    over(code) {
      tell(`${where}, but for a ! on the cores: ${L.errors[code]}`);
    },
    why(code, text, max) {
      const why = new TextEncoder().encode(L.errors[code] ?? "error " + code);
      mod.HEAPU8.set(why.subarray(0, max - 1), text);
    },
  };
}
