// Web
// ===

// What `bend x.bend --library -o x.wasm.js` adds to emcc's module, whose
// factory is `bend`. This one file is what the page imports, the worker the
// program runs on and the workers of its pool; it finds x.wasm beside itself.

// An event's kinds and a pointer's tools, in window_web.c's order.
const [KEY, TEXT, PRESS, MOVE, LEAVE, LOST, LOOK, SCROLL, FOCUS] =
  Array(9).keys();
const TOOLS = { mouse: 0, touch: 1, pen: 2 };

// A key's code is the Mac's: a character in lower case, a function key's
// private one, or 65536 + a modifier's number.
const CODES = { Escape: 27, Enter: 13, Tab: 9, Backspace: 127, ArrowUp: 63232,
  ArrowDown: 63233, ArrowLeft: 63234, ArrowRight: 63235, Insert: 63271,
  Delete: 63272, Home: 63273, End: 63275, PageUp: 63276, PageDown: 63277,
  MetaRight: 65590, MetaLeft: 65591, ShiftLeft: 65592, CapsLock: 65593,
  AltLeft: 65594, ControlLeft: 65595, ShiftRight: 65596, AltRight: 65597,
  ControlRight: 65598 };

function key_code(ev) {
  const f = /^F(\d+)$/.exec(ev.key);
  const bare = ev.altKey ? /^(?:Key|Digit)(.)$/.exec(ev.code) : null;
  return CODES[ev.code] ?? CODES[ev.key] ?? (f ? 63235 + Number(f[1])
    : (bare ? bare[1] : ev.key).toLowerCase().codePointAt(0));
}

// An event's thirteen words: its kind, then its fields; floats go as f32s.
function words(kind, ints, floats = {}) {
  const at = new Uint32Array(13);
  at.set([kind, ...ints]);
  for (const [i, x] of Object.entries(floats)) {
    new Float32Array(at.buffer)[i] = x;
  }
  return at;
}

// A window on the page's canvas, w x h points of it: send takes each event.
// The canvas's box, whatever its size, holds the frame whole and smooth and
// the overlay over it sharp. Answers what the program asks of it, and close.
function window_on(canvas, title, w, h, send, shown) {
  const ctx  = canvas.getContext("2d");
  const off  = new AbortController();
  const held = new Map();
  const ids  = new Map();
  const down = new Map();
  let frame = null, over = null, want = false, box = [0, 0, w, h];

  const on = (type, run) => canvas.addEventListener(type, run,
    { signal: off.signal, passive: false });
  const locked = () => document.pointerLockElement === canvas;

  function paint() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    for (const [image, smooth] of [[frame, true], [over, false]]) {
      ctx.imageSmoothingEnabled = smooth;
      image && ctx.drawImage(image, ...box);
    }
  }

  function resize([{ contentBoxSize: [size] }]) {
    const k = devicePixelRatio;
    canvas.width  = Math.max(1, Math.round(size.inlineSize * k));
    canvas.height = Math.max(1, Math.round(size.blockSize * k));
    const s = Math.min(canvas.width / w, canvas.height / h);
    box = [(canvas.width - w * s) / 2, (canvas.height - h * s) / 2, w * s, h * s];
    paint();
  }

  // a pointer of the page in the window's points
  function point(ev) {
    const r = canvas.getBoundingClientRect();
    const k = canvas.width / r.width;
    return [((ev.clientX - r.left) * k - box[0]) * w / box[2],
      ((ev.clientY - r.top) * k - box[1]) * h / box[3]];
  }

  // the mouse is id 0, another pointer the least free of 1 to 15
  function pointer(ev) {
    if (ev.pointerType !== "mouse" && !ids.has(ev.pointerId)) {
      const used = [...ids.values()];
      ids.set(ev.pointerId, [...Array(15).keys()].map((i) => i + 1)
        .find((i) => !used.includes(i)) ?? 16);
    }
    return ids.get(ev.pointerId) ?? 0;
  }

  // a Press for each button that changed, or a Move
  function moved(ev) {
    const id = pointer(ev);
    const [x, y] = point(ev);
    const was = down.get(id) ?? 0;
    const tool = TOOLS[ev.pointerType] ?? 0;
    const more = tool === 1 ? [ev.pressure, ev.width, ev.height]
      : tool === 2 ? [ev.pressure, ev.tangentialPressure, ev.tiltX, ev.tiltY,
        ev.twist] : [];
    const put = (kind, ...last) => send(words(kind, [id, tool, 0, 0, 0, 0, 0,
      0, 0, ev.timeStamp, ...last], { ...Object.fromEntries(more.map((v, i) =>
      [i + 3, v])), 8: x, 9: y }));
    if (id > 15) {
      return;
    }
    if (ev.buttons === was) {
      return locked() ? send(words(LOOK, [], { 1: ev.movementX,
        2: ev.movementY })) : put(MOVE);
    }
    down.set(id, ev.buttons);
    [0, 2, 1, 3, 4, 5].forEach((button, bit) => {
      if ((ev.buttons ^ was) >> bit & 1) {
        put(PRESS, button, ev.buttons >> bit & 1);
      }
    });
  }

  function gone(ev, kind) {
    const id = pointer(ev);
    if (id < 16 && (kind === LOST || !down.get(id))) {
      send(words(kind, [id]));
      down.delete(id);
    }
    ids.delete(ev.pointerId);
  }

  // the mouse, or the screen, may be given when it is no longer wanted
  function lock() {
    canvas.requestPointerLock()?.then(() => want
      || document.exitPointerLock(), () => {});
  }

  // the click that takes the mouse for a program that grabs it is the page's
  on("pointerdown", (ev) => {
    canvas.focus();
    ev.preventDefault();
    if (want && !locked() && ev.pointerType === "mouse") {
      return lock();
    }
    locked() || canvas.setPointerCapture(ev.pointerId);
    moved(ev);
  });
  on("pointermove", (ev) => {
    if (!want || locked() || ev.pointerType !== "mouse") {
      moved(ev);
    }
  });
  on("pointerup", (ev) => {
    if (down.get(pointer(ev))) {
      moved(ev);
    }
  });
  on("pointercancel", (ev) => gone(ev, LOST));
  on("pointerleave", (ev) => gone(ev, LEAVE));
  on("contextmenu", (ev) => ev.preventDefault());
  on("wheel", (ev) => {
    const [x, y] = point(ev);
    const k = ev.deltaMode === 1 ? 16 : 1;
    ev.preventDefault();
    send(words(SCROLL, [], { 1: x, 2: y, 3: 0 - ev.deltaX * k,
      4: 0 - ev.deltaY * k }));
  });
  on("keydown", (ev) => {
    const code = held.get(ev.code) ?? key_code(ev);
    held.set(ev.code, code);
    send(words(KEY, [code, 1]));
    if (ev.metaKey || ev.ctrlKey || /^F\d/.test(ev.key)) {
      return;
    }
    ev.preventDefault();
    if ([...ev.key].length === 1) {
      const at = words(TEXT, []);
      new TextEncoder().encodeInto(ev.key, new Uint8Array(at.buffer, 4, 16));
      send(at);
    }
  });
  on("keyup", (ev) => {
    if (held.has(ev.code)) {
      send(words(KEY, [held.get(ev.code), 0]));
      held.delete(ev.code);
    }
  });
  on("focus", () => send(words(FOCUS, [1])));
  on("blur", () => {
    down.forEach((bits, id) => bits && send(words(LOST, [id])));
    held.forEach((code) => send(words(KEY, [code, 0])));
    down.clear();
    held.clear();
    send(words(FOCUS, [0]));
  });

  // a canvas the page gave no size is w x h points
  canvas.width  = w;
  canvas.height = h;
  const bare = canvas.clientWidth;
  canvas.width  = 2 * w;
  canvas.height = 2 * h;
  if (canvas.clientWidth !== bare) {
    canvas.style.width  = w + "px";
    canvas.style.height = h + "px";
  }
  if (canvas.tabIndex < 0) {
    canvas.tabIndex = 0;
  }
  const watch = new ResizeObserver(resize);
  watch.observe(canvas);
  canvas.focus();

  const asks = {
    title: (text) => canvas.ariaLabel = text,
    frame(image) {
      frame?.close();
      frame = image;
      paint();
      requestAnimationFrame(shown);
    },
    overlay(image) {
      over?.close();
      over = image;
    },
    grab(yes) {
      want = yes;
      if (yes) {
        lock();
      } else if (locked()) {
        document.exitPointerLock();
      }
    },
    fullscreen(yes) {
      if (yes) {
        canvas.requestFullscreen().then(() => off.signal.aborted
          && asks.fullscreen(false), () => {});
      } else if (document.fullscreenElement === canvas) {
        document.exitFullscreen().catch(() => {});
      }
    },
    close() {
      off.abort();
      watch.disconnect();
      asks.grab(false);
      asks.fullscreen(false);
    },
  };
  asks.title(title);
  return asks;
}

// run starts the program and answers a promise of its exit code.
//   canvas   where Window.open opens its one window; none, and it fails
//   args     the program's arguments, after its name
//   threads  its workers, 32 at most (each has a stack in the 4 GiB), where
//            the page is cross-origin isolated (else one)
//   files    what its files hold at the start, bytes or text by name
//   save     called with the name and bytes of a file it wrote and closed
//   print, error   called with each line of its output
//   device   called with where its `!`s run, each time that changes: on the
//            cores until the GPU's shader is compiled, and for good if there
//            is no GPU or the GPU refuses it
//   gpu      "any" runs them on a software device too and waits for it
//   signal   an AbortSignal that ends it
export function run({ canvas, args = [], threads, files = {}, save, signal,
  print = console.log, error = console.error, device, gpu } = {}) {
  return new Promise((done, fail) => {
    const worker = new Worker(import.meta.url, { type: "module", name: "bend" });
    let win = null;
    const end = (give, value) => {
      win?.close();
      worker.terminate();
      give(value);
    };
    const page = {
      print, error,
      save: (name, data) => save?.(name, data),
      device: (text) => device?.(text),
      exit: (code) => end(done, code),
      fail: (error) => end(fail, error),
      open: (...at) => win = window_on(canvas, ...at,
        (ev) => worker.postMessage(ev, [ev.buffer]),
        () => worker.postMessage("shown")),
    };
    worker.onmessage = ({ data: [ask, ...xs] }) => (page[ask] ?? win[ask])(...xs);
    worker.onerror = (ev) => end(fail, new Error(ev.message));
    const stop = () => end(fail, signal.reason);
    signal?.aborted ? stop() : signal?.addEventListener("abort", stop);
    worker.postMessage({ args, files, gpu, warm: warming !== null,
      canvas: canvas?.getContext("2d") != null,
      threads: Math.max(1, Math.min(threads ?? navigator.hardwareConcurrency,
        32)) });
    warming?.then(() => worker.postMessage("warm"));
  });
}

// The program's worker. A frame's image is a bitmap the page draws, and the
// program waits for the screen: for this frame if it was quick, or only for
// the last one if it was slow, which then goes on at its own pace. A page
// that shows none, as a hidden one, holds it for a second a frame.
function worker() {
  const post = (ask, ...xs) => postMessage([ask, ...xs], xs.filter((x) =>
    x instanceof ImageBitmap));
  const port = new MessageChannel();
  const evs  = [];
  const due  = [];
  let mod, through, open = false, grabs = false, back = 0;
  let shown = Promise.resolve(), warm;

  // a turn of the event loop: what was sent here until now has come
  const turn = () => new Promise((r) => {
    port.port1.onmessage = r;
    port.port2.postMessage(0);
  });

  const page = {
    post,
    open(...at) {
      const ok = !open;
      open = true;
      ok && post("open", ...at);
      return ok;
    },
    close() {
      open = grabs = false;
      post("close");
    },
    grab(yes) {
      if (yes !== grabs) {
        grabs = yes;
        post("grab", yes);
      }
    },
    // A bitmap is not made from shared memory: the pixels go through an image,
    // kept while its size is. A pointer past 2 GiB comes as a negative number.
    // An image that gpu_lane drew is a bitmap already.
    async show(ask, ptr, w, h) {
      if (page.image) {
        post(ask, page.image);
        page.image = null;
        return;
      }
      if (through?.width !== w || through.height !== h) {
        through = new ImageData(w, h);
      }
      const at = ptr >>> 0;
      through.data.set(mod.HEAPU8.subarray(at, at + 4 * w * h));
      post(ask, await createImageBitmap(through));
    },
    async frame(at, w, h, to, max) {
      const slow = performance.now() - back > 16;
      const last = shown;
      shown = new Promise((r) => due.push(r));
      await page.show("frame", at, w, h);
      await Promise.race([slow ? last : shown,
        new Promise((r) => setTimeout(r, 1000))]);
      await turn();
      const now = evs.splice(0, max);
      now.forEach((ev, i) => mod.HEAPU32.set(ev, (to >>> 2) + 13 * i));
      back = performance.now();
      return now.length;
    },
  };

  onmessage = async ({ data }) => {
    if (data === "shown") {
      return due.shift()();
    }
    if (data === "warm") {
      return warm();
    }
    if (data instanceof Uint32Array) {
      return evs.push(data);
    }
    const threads = crossOriginIsolated ? data.threads : 1;
    open = !data.canvas;
    const warmed = new Promise((r) => warm = r);
    data.warm || warm();
    await bend({
      page, threads, thisProgram: import.meta.url,
      arguments: ["+RTS", "--threads", String(threads), "-RTS", ...data.args],
      mainScriptUrlOrBlob: import.meta.url,
      locateFile: () => import.meta.url.replace(/\.js(?=$|[?#])/, ""),
      print: (text) => post("print", text),
      printErr: (text) => post("error", text),
      onExit: (code) => post("exit", code),
      preRun: [(m) => {
        mod = m;
        m.gpu = gpu_lane({ mod, any: data.gpu === "any", turn, draws: data.canvas, warmed,
          tell: (text) => post("device", text) });
        for (const [name, held] of Object.entries(data.files)) {
          m.FS.mkdirTree("/" + name.replace(/[^/]*$/, ""));
          m.FS.writeFile("/" + name, held);
        }
      }],
    }).catch((e) => post("fail", e));
  };
}

if (globalThis.name === "bend") {
  worker();
}
