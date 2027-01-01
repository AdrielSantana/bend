#!/usr/bin/env bun
// The page target, `bend x.bend --library`, in a headless Chrome on this
// machine: no cluster, no window, no GPU. It needs emcc and Chrome ($CHROME,
// or the Mac's own place for it). `bun gates/page.ts` runs the first four
// parts; it says a line a part, and what failed.
//
//   suite [name]   the tests of six namespaces print their `#|` lines, on a
//                  page that is cross-origin isolated (a worker a core) and
//                  on one that is not (one thread): one in five, or each
//                  one whose name holds the word (`_` is in all of them)
//   window         tests/gfx/echo.bend, driven through the browser: its
//                  lines, its pixels, and what the page sees of it
//   stress         150,000 small `!`s on the pool print what one thread does
//   faults         ends that are not the program's: a page that aborts,
//                  stalls, hides or leaves, and errors with a window open
//   gpu [name]     programs whose `!` must run on the device, by run()'s
//                  gpu: "any", on SwiftShader, the only adapter a page here
//                  is let have: it compiles a program's shader for half a
//                  minute or more, so all of them want LIMIT=900
//   device         where a `!` runs when the device is refused, breaks or is
//                  lost, and a window whose frames go over to it in mid-run
//
// A part has $LIMIT seconds, 150 when none is said, then all of it is killed.
// It builds $JOBS programs at a time, half as many as the cores.

import * as child from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";

import * as lib from "./_lib";
import * as test from "./test";

// Types
// =====

type Send = (method: string, params?: object) => Promise<any>;

// A page: go starts a module on it and answers how its run ended; run
// evaluates code there.
type Tab = { send: Send; run: (code: string) => Promise<any> };

// Constants
// =========

const LIMIT = Number(process.env.LIMIT ?? 150);

const JOBS = Math.ceil(Number(process.env.JOBS ?? os.availableParallelism() / 2));

const CHROME = process.env.CHROME
  ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const SITE = fs.mkdtempSync(path.join(os.tmpdir(), "bend-page-"));

// Tests of what a page lacks: sockets, processes, sound, signals, FIFOs, a
// device file and the program's own binary. They must build all the same.
const LACKS = new RegExp("^io_((tcp|udp|http|port|server|select|stream|process"
  + "|audio)_|fifo|.*(_fifo|interrupted|at_control|read_short|read_cap)"
  + "|effect_table)");

// Goes before every module: SwiftShader is the one adapter it can have, so no
// shader of this gate runs on the machine's GPU, and its first dispatch and
// each picture it draws tell the page.
const GUARD = `if (globalThis.GPUAdapter) {
  const { requestDevice } = GPUAdapter.prototype;
  const { dispatchWorkgroups } = GPUComputePassEncoder.prototype;
  const { draw } = GPURenderPassEncoder.prototype;
  const page = new BroadcastChannel(import.meta.url);
  let told = false;
  GPUAdapter.prototype.requestDevice = function (...xs) {
    if (this.info.architecture !== "swiftshader") {
      throw new Error("not SwiftShader: " + this.info.architecture);
    }
    return requestDevice.apply(this, xs);
  };
  GPUComputePassEncoder.prototype.dispatchWorkgroups = function (...xs) {
    told ||= page.postMessage("dispatched") ?? true;
    return dispatchWorkgroups.apply(this, xs);
  };
  GPURenderPassEncoder.prototype.draw = function (...xs) {
    page.postMessage("drawn");
    return draw.apply(this, xs);
  };
}
`;

// What a page here holds. go runs a module and answers how it ended; the
// last one's lines and end stay in lines and code, and where its `!`s run.
const PAGE = `<!doctype html><meta charset="utf-8"><title>page</title>
<style>body { margin: 20px }</style><input id="other"><br><canvas id="c"></canvas>
<script>
let lines = [], code = null, stop = null, where = "", dispatched = 0, drawn = 0;
async function go(name, { early, ...options } = {}) {
  const own = lines = [];
  const say = (text) => own.push(text.trimEnd());
  where = "";
  stop = new AbortController();
  code = null;
  const at = new URL(encodeURIComponent(name) + ".wasm.js", location).href;
  new BroadcastChannel(at).onmessage = ({ data }) => data === "drawn" ? drawn++
    : dispatched++;
  const { run, warm } = await import(at);
  early && void warm();
  return code = await run({ canvas: c, signal: stop.signal, print: say,
    error: say, device: (text) => where = text, ...options }).catch((e) => "rejected: " + e.message);
}
const pixels = () => c.getContext("2d").getImageData(0, 0, 64, 48).data;
const pixel = (x, y) => [...c.getContext("2d").getImageData(x, y, 1, 1).data]
  .join();
</script>`;

process.on("exit", () => fs.rmSync(SITE, { recursive: true, force: true,
  maxRetries: 9 }));

// A program whose `!` the device must run: its file, the words to change in
// it (a bench goes to the small size its comments give), its arguments, and
// what it prints: a test's `#|` lines when nothing is said. The histogram
// bench is not here: SwiftShader does not compile its shader in 230 s.
type Bang = { file: string; small?: Record<string, string>; args?: string[];
  want?: string | RegExp };

const bench = (name: string, want: string | RegExp,
  small: Record<string, string>, ...args: string[]): Bang =>
  ({ file: "bench/runtime/" + name + "/main.bend", want, small, args });

const BANGS: Bang[] = [
  // sums, and leaves that loop
  { file: "demos/pure_par_sum/main.bend", want: "2147450880" },
  ...["run/gpu_mark", "run/fork_leaf_result_loop", "run/u32_quo_gpu",
    "run/f32_hypot_gpu", "run/gpu_trig", "run/native_numeric_boundaries",
    "rfc/drop_spine_wordless", "compile/fork_leaf_handoff",
    // arrays shared by a fork's leaves, and handed back
    "run/array_fork", "run/array_atomic_fadd", "run/array_redirect_race",
    "run/stencil3d", "reg/spin_array_hold", "run/bang_rounds",
    "run/bang_loops",
    // every kind of value, there and back
    "run/bang_trees", "run/bang_lists", "run/bang_arrays", "run/bang_atomic",
    // what stays on the device: an array's copy, and Images
    "run/bang_twin", "run/bang_ends", "run/bang_handle", "run/bang_image",
    "run/bang_lent",
    // what the device gives up on, for the cores
    "run/bang_over", "run/bang_after", "run/bang_past",
    // what it has of an Image that the program held
    "run/bang_given", "run/bang_floor", "run/bang_nest"]
    .map((name) => ({ file: "tests/" + name + ".bend" })),
  bench("hashmap", "4206244792", { "  11n": "  2n", "(16384)": "(256)" }),
  // trees that one `!` returns and the next takes, or the host opens
  bench("tree-bitonic", "971629740", { "!(23n": "!(8n" }),
  bench("tree-radix", "366571299", { "!(22n": "!(8n" }),
  bench("merkle", "524568222", { "!(22n": "!(4n", "1337": "13" }),
  bench("mandelbrot", "887240761", { "!(18n": "!(2n", "  51n": "  7n" }),
  bench("queens", "774553824", { "!(17n": "!(10n", "  17\n": "  5\n",
    "11730": "625" }),
  { file: "tests/run/bang_twin.bend", want: "185269033", small: {
    "Array.atomic.add(": "Array.swap(U32, " } },
  // trees of some 150 KB a round, which a leak would fill the heap with
  { file: "tests/run/bang_rounds.bend", want: "4092495960",
    small: { "(y % 9 : U32)": "(12 + y % 3 : U32)" },
    args: ["300", "+RTS", "--gpu", "32MB", "-RTS"] },
  // an Image held while each end of the heap fills
  { file: "tests/run/bang_held.bend", want: "363973067\n2847433188",
    args: ["40", "+RTS", "--gpu", "24MB", "-RTS"] },
  // a tree past the heap, and leaves that loop past the lanes' bounds
  bench("merkle", "3104235417", {}, "+RTS", "--gpu", "64MB", "-RTS"),
  bench("mandelbrot", "30650296", { "!(18n": "!(2n",
    "  51n": "  U32.to_nat(300000)" }),
  { file: "tests/run/bang_loops.bend", want: "1513690156",
    args: ["100000", "4000"] },
  ...["tight", "late", "unsaid", "wait"].map((name) => ({ args: ["+RTS", "--gpu",
    "24MB", "-RTS"], file: "tests/run/bang_" + name + ".bend" })),
  { file: "tests/run/bang_late.bend", want: /^bend: out of memory.+\nexit 1$/,
    args: ["row", "+RTS", "--gpu", "24MB", "-RTS"] },
  { file: "tests/run/bang_stray.bend",
    args: ["+RTS", "--gpu", "32MB", "-RTS"] },
  { file: "tests/run/bang_stray.bend",
    want: "1035496144 1035496144\n1642085376\n1035496144 1035496144",
    args: ["text", "+RTS", "--gpu", "32MB", "-RTS"] },
  ...[["lost"], ["lost", "array"], ["lost", "an", "image"], ["nest", "long"]]
    .map(([name, ...args]) => ({ file: "tests/run/bang_" + name + ".bend", args,
      want: /^bend: a loop .+\nexit 1$/ })),
];

// What spoils a module: goes before it, on the page and on its workers.
const NO_PICTURE = `globalThis.createImageBitmap = () => Promise.reject(
  new Error("no picture"));`;

const NO_SHADER = `if (globalThis.GPUDevice) {
  const { createShaderModule } = GPUDevice.prototype;
  GPUDevice.prototype.createShaderModule = function ({ code }) {
    return createShaderModule.call(this, { code: "fn f() -> u32 {}" + code });
  };
}`;

// f, told the device, at its ninth submit: in the third of three `!`s
const ninth = (f: string): string => `if (globalThis.GPUAdapter) {
  const { requestDevice } = GPUAdapter.prototype;
  const { submit } = GPUQueue.prototype;
  let dev, n = 0;
  GPUAdapter.prototype.requestDevice = async function (...xs) {
    return dev = await requestDevice.apply(this, xs);
  };
  GPUQueue.prototype.submit = function (...xs) {
    submit.apply(this, xs);
    if (++n === 9) {
      ${f};
    }
  };
}`;

// the adapter passes for hardware: no `!` waits for its shader
const HARDWARE = `if (navigator.gpu) {
  const ask = navigator.gpu.requestAdapter.bind(navigator.gpu);
  navigator.gpu.requestAdapter = async () => {
    const it = await ask();
    return { limits: it.limits, info: { vendor: "some", architecture: "gpu" },
      requestDevice: (about) => it.requestDevice(about) };
  };
}`;

const fails: string[] = [];

let checks = 0;

function check(what: string, got: unknown, want: unknown): void {
  const [g, w] = [got, want].map((x) => JSON.stringify(x));
  checks += 1;
  if (g !== w) {
    fails.push(what + "\n  expected: " + w + "\n  observed: " + g);
  }
}

// Site
// ====

// Every file is there twice: under /iso/ with the headers that isolate a
// page, and under /bare/ without.
const server = Bun.serve({ hostname: "127.0.0.1", port: 0, async fetch(ask) {
  const [, kind, name = ""] = decodeURIComponent(new URL(ask.url).pathname)
    .split("/");
  const isolated: Record<string, string> = kind === "iso"
    ? { "cross-origin-opener-policy": "same-origin",
      "cross-origin-embedder-policy": "require-corp" } : {};
  if (name === "") {
    return new Response(PAGE, { headers: { "content-type": "text/html",
      ...isolated } });
  }
  const file = Bun.file(path.join(SITE, name));
  if (!await file.exists()) {
    return new Response("", { status: 404 });
  }
  const js = name.endsWith(".js");
  return new Response(js ? GUARD + await file.text() : file, { headers: {
    "content-type": js ? "text/javascript" : "application/wasm",
    "cache-control": "no-store", ...isolated } });
} });

// f on each of xs, $JOBS at a time, told which of the hands it is in
async function each<A>(xs: A[], f: (x: A, hand: number) => Promise<void>) {
  const left = xs.values();
  await Promise.all(Array.from({ length: JOBS }, async (_, hand) => {
    for (const x of left) {
      await f(x, hand);
    }
  }));
}

// builds a program of this repo as <name>.wasm.js; its complaint, or ""
async function build(file: string, name: string): Promise<string> {
  const got = await lib.exec(process.execPath, ["bend2/main.ts", file,
    "--library", "-o", path.join(SITE, name + ".wasm.js")], undefined,
    LIMIT * 1000, { BEND_NO_TELEMETRY: "1" });
  return got.code === 0 ? "" : got.err + got.out;
}

// the module name again as `as`, with js before it
function spoil(name: string, as: string, js: string): void {
  const at = (file: string) => path.join(SITE, file);
  fs.copyFileSync(at(name + ".wasm"), at(as + ".wasm"));
  fs.writeFileSync(at(as + ".wasm.js"), js + "\n"
    + fs.readFileSync(at(name + ".wasm.js"), "utf8"));
}

// Chrome
// ======

const SOFTWARE = ["--enable-unsafe-webgpu", "--use-angle=swiftshader",
  "--enable-unsafe-swiftshader", "--use-webgpu-adapter=swiftshader",
  "--disable-gpu-watchdog"];

// A headless Chrome at the end of two pipes: it ends with them, so none is
// left behind however this process ends.
function chrome(...flags: string[]) {
  const kid = child.spawn(CHROME, ["--headless=new", "--no-first-run",
    "--remote-debugging-pipe", "--user-data-dir=" + path.join(SITE, "chrome"),
    ...flags, "about:blank"], { stdio: ["ignore", "ignore", "ignore", "pipe",
    "pipe"] });
  process.on("exit", () => kid.kill("SIGKILL"));
  const waits = new Map<number, (got: any) => void>();
  let id   = 0;
  let tail = "";
  kid.on("error", (e) => done(String(e)));
  (kid.stdio[4] as any).on("data", (data: Buffer) => {
    const parts = (tail + data.toString()).split("\0");
    tail = parts.pop() ?? "";
    for (const got of parts.map((p) => JSON.parse(p))) {
      waits.get(got.id)?.(got);
      waits.delete(got.id);
    }
  });
  const send = (sessionId?: string): Send => (method, params = {}) =>
    new Promise((give, fail) => {
      waits.set(++id, (got) => got.error === undefined ? give(got.result)
        : fail(new Error(method + ": " + got.error.message)));
      (kid.stdio[3] as any).write(JSON.stringify({ id, method, params,
        sessionId }) + "\0");
    });
  const root = send();

  // a window of its own, so that each is in front
  const tab = async (kind: "iso" | "bare"): Promise<Tab> => {
    const { targetId } = await root("Target.createTarget", { newWindow: true,
      url: "about:blank" });
    const { sessionId } = await root("Target.attachToTarget", { targetId,
      flatten: true });
    const own = send(sessionId);
    const run = async (code: string): Promise<any> => {
      const got = await own("Runtime.evaluate", { expression: code,
        awaitPromise: true, returnByValue: true, userGesture: true });
      if (got.exceptionDetails !== undefined) {
        throw new Error(code + ": "
          + got.exceptionDetails.exception?.description);
      }
      return got.result.value;
    };
    await own("Page.navigate", { url: server.url + kind + "/" });
    // a page being made has nowhere to evaluate
    while (!await run("window.go !== undefined").catch(() => false)) {
      await Bun.sleep(5);
    }
    return { send: own, run };
  };
  const close = async () => {
    const gone = new Promise((r) => kid.on("exit", r));
    await root("Browser.close");
    await gone;
  };
  return { tab, root, close };
}

// a run's lines, then how it ended if not well, as a test's `#|` has them
function ran(tab: Tab, name: string, options = "{}",
  limit = 20): Promise<string> {
  return tab.run(`go("${name}", { signal: AbortSignal.timeout(${limit * 1000}),
    ...${options} }).then((end) => [...lines, ...end ? ["exit " + end] : []]
    .join("\\n"))`).then(test.tidy);
}

// Suite
// =====

async function suite(name = ""): Promise<void> {
  const tests = test.test_runs(test.tests_read(["halt", "io", "reg", "rfc",
    "run", "state"])).filter((t, i) => t.lanes.includes("c")
    && (name === "" ? i % 5 === 0 : t.name.includes(name)));
  const browser = chrome("--disable-gpu");
  const tabs = [await browser.tab("iso"), await browser.tab("bare")];
  const turns = tabs.map(() => Promise.resolve());
  await each(tests, async (t) => {
    const { name, want } = t;
    const wrong = await build("tests/" + test.test_path(t), name);
    if (/main's type .* cannot be printed/.test(wrong)) {
      return;
    }
    check(name + " builds", wrong, "");
    if (wrong !== "" || LACKS.test(name)) {
      return;
    }
    tabs.forEach((tab, i) => (turns[i] = turns[i].then(async () => {
      check(name + (i === 0 ? "" : ", one thread"), await ran(tab, name),
        want);
    })));
  });
  await Promise.all(turns);
  await browser.close();
}

// Window
// ======

// echo.bend's name as a module: no name may break its addresses
const ECHO = "a#b %41";

const CODES: Record<string, [string, number]> = { Shift: ["ShiftLeft", 16],
  Escape: ["Escape", 27], ArrowUp: ["ArrowUp", 38] };

// the browser's hands on a tab, and eyes that wait
function hands({ send, run }: Tab) {
  const press = (key: string, down = true): Promise<any> => {
    const [code, vk] = CODES[key]
      ?? ["Key" + key.toUpperCase(), key.toUpperCase().charCodeAt(0)];
    return send("Input.dispatchKeyEvent", { type: down ? "keyDown" : "keyUp",
      key, code, windowsVirtualKeyCode: vk, text: down && key.length === 1
      ? key : undefined });
  };
  const strike = async (key: string): Promise<void> => {
    await press(key);
    await press(key, false);
  };
  const mouse = (type: string, x: number, y: number, more = {}): Promise<any> =>
    send("Input.dispatchMouseEvent", { type: "mouse" + type, x, y,
      button: "none", clickCount: 1, ...more });
  const click = async (x: number, y: number): Promise<void> => {
    await mouse("Pressed", x, y, { button: "left", buttons: 1 });
    await mouse("Released", x, y, { button: "left" });
  };
  // code's value once it is want, or as it is after five seconds
  const is = async (what: string, code: string,
    want: unknown): Promise<void> => {
    let got = await run(code);
    for (const end = Date.now() + 5000; JSON.stringify(got)
      !== JSON.stringify(want) && Date.now() < end; got = await run(code)) {
      await Bun.sleep(10);
    }
    check(what, got, want);
  };
  // the program's lines since the last look
  const said = async (what: string, ...want: string[]): Promise<void> => {
    await is(what, "lines", want);
    await run("void (lines.length = 0)");
  };
  return { press, strike, mouse, click, is, said };
}

async function window(): Promise<void> {
  check("echo builds", await build("tests/gfx/echo.bend", ECHO), "");
  const browser = chrome("--disable-gpu");
  await window_on(await browser.tab("iso"), "");
  await window_on(await browser.tab("bare"), ", one thread");
  await browser.close();
}

async function window_on(tab: Tab, mode: string): Promise<void> {
  const { send, run } = tab;
  const { press, strike, mouse, click, is, said } = hands(tab);
  // where the window's point (0, 0) is on the page
  const box = (): Promise<number[]> => run("(({ x, y }) => [x, y])"
    + "(c.getBoundingClientRect())");

  await run(`void go("${ECHO}")`);
  await said("it opens with the focus" + mode, "focus True");
  await is("a canvas with no size is the window's" + mode,
    "[c.clientWidth, c.clientHeight, c.width, c.height]", [64, 48, 64, 48]);
  await is("every pixel" + mode, `[...pixels()].every((v, i) =>
    v === [(i >> 2) % 64 * 4, (i >> 8) * 5, 128, 255][i % 4])`, true);

  await strike("t");
  await said("a letter" + mode, "key 116 True", "text t", "key 116 False");
  await is("titles name the canvas alone" + mode,
    "[c.ariaLabel, document.title]", ["Título 2", "page"]);
  await press("Shift");
  await strike("A");
  await press("Shift", false);
  await strike("ArrowUp");
  await strike("Escape");
  await said("shift, an arrow, escape" + mode, "key 65592 True", "key 97 True",
    "text A", "key 97 False", "key 65592 False", "key 63232 True",
    "key 63232 False", "key 27 True", "key 27 False");
  await press("a");
  await run("other.focus()");
  await strike("z");
  await said("the focus leaves, and lets go of the key" + mode, "key 97 True",
    "text a", "key 97 False", "focus False");
  await is("the page's own field has its letter" + mode, "other.value", "z");
  await run("c.focus()");
  await said("the focus comes back" + mode, "focus True");

  let [x, y] = await box();
  await mouse("Moved", x + 10, y + 12);
  await mouse("Pressed", x + 10, y + 12, { button: "left", buttons: 1 });
  await mouse("Moved", x + 80, y + 12, { button: "left", buttons: 1 });
  await mouse("Released", x + 80, y + 12, { button: "left" });
  await said("a drag past the edge" + mode, "move 0 mouse 10 12",
    "press 0 mouse 10 12 0 True", "move 0 mouse 80 12",
    "press 0 mouse 80 12 0 False", "leave 0");
  await mouse("Moved", x + 5, y + 5);
  await mouse("Pressed", x + 5, y + 5, { button: "right", buttons: 2 });
  await mouse("Pressed", x + 5, y + 5, { button: "left", buttons: 3 });
  await mouse("Released", x + 5, y + 5, { button: "right", buttons: 1 });
  await mouse("Released", x + 5, y + 5, { button: "left" });
  await said("two buttons at once" + mode, "move 0 mouse 5 5",
    "press 0 mouse 5 5 2 True", "press 0 mouse 5 5 0 True",
    "press 0 mouse 5 5 2 False", "press 0 mouse 5 5 0 False");
  await mouse("Wheel", x + 5, y + 6, { deltaX: 0, deltaY: 40 });
  await said("the wheel" + mode, "scroll 5 6 0 -40");

  await strike("w");
  await said("a second window fails" + mode, "key 119 True", "second: Window."
    + "open: run() was given no canvas to draw on, or it has a window", "text w",
    "key 119 False");
  await strike("o");
  await is("an overlay: solid, none, half" + mode,
    "[pixel(3, 3), pixel(40, 10), pixel(50, 40)]",
    ["0,255,0,255", "160,50,128,255", "228,100,64,255"]);
  await run("void (c.style.width = '200px', c.style.height = '96px')");
  await is("a wider box has bars" + mode, `[c.width, c.height, pixel(10, 40),
    pixel(190, 40)]`, [200, 96, "0,0,0,0", "0,0,0,0"]);
  await run("void (lines.length = 0)");
  [x, y] = await box();
  await mouse("Moved", x + 56, y + 10);
  await said("the pointer is in the window's points" + mode,
    "move 0 mouse 10 5");
  await send("Emulation.setDeviceMetricsOverride", { width: 900, height: 700,
    deviceScaleFactor: 2, mobile: false });
  await run("void (c.style.width = '201px')");
  await is("two pixels a point" + mode, "[c.width, c.height]", [402, 192]);
  await send("Emulation.clearDeviceMetricsOverride");
  await run("void (c.style.width = '64px', c.style.height = '48px')");
  await is("one again" + mode, "[c.width, c.height]", [64, 48]);

  const locked = "document.pointerLockElement === c";
  await strike("g");
  await is("a grab from a key" + mode, locked, true);
  await run("document.exitPointerLock()");
  await is("the page lets go" + mode, locked, false);
  // Chrome refuses a lock for a while after the last one ended
  await Bun.sleep(1300);
  await run("void (lines.length = 0)");
  [x, y] = await box();
  await click(x + 9, y + 9);
  await is("a click grabs again" + mode, locked, true);
  await mouse("Moved", x + 15, y + 12);
  await is("and is not the program's" + mode,
    "lines.filter((l) => l.startsWith('press'))", []);
  await is("motion is a look" + mode, "lines.at(-1)?.startsWith('look')", true);
  await run("void (lines.length = 0)");
  await mouse("Moved", x + 25, y + 9);
  await click(x + 25, y + 9);
  await is("a look, a click" + mode, "lines.map((l) => l.replace("
    + "/mouse \\S+ \\S+/, 'at'))", ["look 10 -3", "press 0 at 0 True",
    "press 0 at 0 False"]);
  await strike("h");
  await is("a release" + mode, locked, false);
  await strike("f");
  await is("full screen, with bars" + mode, `[document.fullscreenElement === c,
    c.width === innerWidth, c.height === innerHeight]`, [true, true, true]);
  await run("document.exitFullscreen().catch(() => {})");
  await is("and back" + mode, "document.fullscreenElement", null);

  await strike("q");
  await is("it quits" + mode, "[lines.at(-1), code]", ["closed", 0]);
  await run("other.focus()");
  await run(`void go("${ECHO}")`);
  await said("the canvas opens again" + mode, "focus True");
  await run("stop.abort(new Error('enough'))");
  await is("the page ends it" + mode, "code", "rejected: enough");
  await run(`void go("${ECHO}", { canvas: undefined })`);
  await is("no canvas, no window" + mode, "[lines, code]", [["Window.open: "
    + "run() was given no canvas to draw on, or it has a window"], 0]);
}

// Stress
// ======

async function stress(): Promise<void> {
  check("rounds builds", await build("tests/run/bang_rounds.bend", "rounds"), "");
  const browser = chrome("--disable-gpu");
  const [iso, bare] = [await browser.tab("iso"), await browser.tab("bare")];
  const args = "{ args: ['50000'] }";
  const want = await ran(bare, "rounds", args, 60);
  check("50000 rounds, one thread", want, "1462350186");
  for (const time of ["first", "second", "third"]) {
    check("50000 rounds, the " + time, await ran(iso, "rounds", args, 60), want);
  }
  await browser.close();
}

// Faults
// ======

async function faults(): Promise<void> {
  check("rounds builds", await build("tests/run/bang_rounds.bend", "rounds"), "");
  check("echo builds", await build("tests/gfx/echo.bend", ECHO), "");
  spoil(ECHO, "broken", NO_PICTURE);
  const browser = chrome("--disable-gpu");
  const tab = await browser.tab("iso");
  const { run, send } = tab;
  const { press, strike, is, said } = hands(tab);
  const window = async (name = ECHO, options = "{}"): Promise<void> => {
    await run("other.focus()");
    await run(`void go("${name}", ${options})`);
  };
  const locked = "document.pointerLockElement === c";

  check("a signal that was aborted", await ran(tab, "rounds",
    "{ signal: AbortSignal.abort(new Error('early')) }"), "exit rejected: early");
  for (const threads of [0, 1000]) {
    check("threads: " + String(threads), await ran(tab, "rounds",
      `{ threads: ${threads} }`), "3988446240");
  }
  await window(ECHO, `{ canvas: (() => { const other = c.cloneNode();
    other.getContext("webgl2") ?? other.getContext("bitmaprenderer");
    return other; })() }`);
  await is("a canvas with another context", "[lines, code]", [["Window.open: "
    + "run() was given no canvas to draw on, or it has a window"], 0]);
  await window("broken");
  await is("a frame that fails", "code", "rejected: no picture");

  // the mouse is given late, when the program that asked for it is gone
  await run(`void (c.requestPointerLock = () => new Promise((give) =>
    setTimeout(give, 400)).then(() => { delete c.requestPointerLock;
      return c.requestPointerLock(); }))`);
  await window();
  await said("a window", "focus True");
  await strike("g");
  await strike("e");
  await is("an error in a fork, the window open", "[lines.at(-1), code]",
    ["bend: a Nat past the largest immediate 2^48-1", 1]);
  await Bun.sleep(600);
  await is("a mouse given late is let go", locked, false);
  await window();
  await said("a window again", "focus True");
  await strike("g");
  await is("it grabs", locked, true);
  await strike("x");
  await is("an exit with the window open", "code", 3);
  await is("the mouse is the page's", locked, false);
  await run("void (lines.length = 0)");
  await strike("b");
  await is("and so are the keys", "lines", []);

  await window();
  await said("a third window", "focus True");
  const stall = run(`(() => { for (const end = performance.now() + 1500;
    performance.now() < end;) {} })()`);
  await Promise.all([press("k"), press("k", false), stall]);
  await said("a page that stalls keeps the keys", "key 107 True", "text k",
    "key 107 False");
  const { targetInfo } = await send("Target.getTargetInfo");
  const { windowId } = await browser.root("Browser.getWindowForTarget",
    { targetId: targetInfo.targetId });
  const state = (windowState: string): Promise<any> => browser.root(
    "Browser.setWindowBounds", { windowId, bounds: { windowState } });
  await state("minimized");
  await is("the page is hidden", "document.hidden", true);
  await strike("k");
  await is("a hidden page's program goes on",
    "lines.filter((l) => l.startsWith('text'))", ["text k"]);
  await state("normal");
  await run(`document.body.append(Object.assign(document.createElement("canvas"),
    { id: "d" }))`);
  await run(`void go("${ECHO}", { canvas: d })`);
  await is("two programs, two canvases", `(d.getContext("2d").getImageData(10,
    10, 1, 1).data.join() + " " + pixel(10, 10))`,
    "40,50,128,255 40,50,128,255");

  // the page goes to the browser's cache in mid-run, and comes back
  await run("void (window.end = go('rounds', { args: ['20000'] }))");
  await Bun.sleep(300);
  const { entries, currentIndex } = await send("Page.getNavigationHistory");
  await send("Page.navigate", { url: "about:blank" });
  await Bun.sleep(300);
  await send("Page.navigateToHistoryEntry", { entryId:
    entries[currentIndex].id });
  await is("a page left in mid-run and seen again", "[lines, code]",
    [["1119630857"], 0]);

  await run("void go('rounds', { args: ['99999999'] })");
  await Bun.sleep(300);
  await browser.root("Target.closeTarget", { targetId: targetInfo.targetId });
  let workers = [0];
  for (const end = Date.now() + 5000; workers.length > 0 && Date.now() < end;) {
    workers = (await browser.root("Target.getTargets")).targetInfos
      .filter((t: any) => t.type === "worker");
  }
  check("a page closed in mid-run", workers.length, 0);
  await browser.close();
}

// Gpu
// ===

async function gpu(name = ""): Promise<void> {
  const tests = test.tests_read();
  const browser = chrome(...SOFTWARE);
  const bangs = BANGS.filter(({ file }) => file.includes(name));
  await each(bangs, async ({ file, small = {}, args = [], want }, hand) => {
    const what = [file.replace(/^tests\/|\/main.bend$|\.bend$/g, ""),
      ...args].join(" ");
    const own = "bang" + hand;
    const src = path.join(SITE, own + ".bend");
    fs.writeFileSync(src, Object.entries(small).reduce((text, [from, to]) =>
      text.replaceAll(from, to),
      fs.readFileSync(path.join(lib.ROOT, file), "utf8")));
    check(what + " builds", await build(src, own), "");
    // a page each: an error may leave the device lost
    const tab = await browser.tab("iso");
    const got = await ran(tab, own, `{ gpu: "any", args:
      ${JSON.stringify(args)} }`, LIMIT / 2);
    check(what, want instanceof RegExp ? want.test(got) || got : got,
      want instanceof RegExp ? true : want ?? tests.find((t) => file
        === "tests/" + test.test_path(t))?.want);
    check(what + ", on the device", await tab.run("dispatched"), 1);
    await tab.send("Page.close");
  });
  await browser.close();
}

// Device
// ======

async function device(): Promise<void> {
  check("rounds builds", await build("tests/run/bang_rounds.bend", "rounds"), "");
  check("echo builds", await build("tests/gfx/echo.bend", ECHO), "");
  check("kept builds", await build("tests/gfx/kept.bend", "kept"), "");
  spoil("rounds", "no_shader", NO_SHADER);
  spoil("rounds", "lost", ninth("dev.destroy()"));
  spoil("rounds", "invalid", ninth("dev.createBuffer({ size: 4, usage: 3 })"));
  spoil(ECHO, "echo", HARDWARE);
  const browser = chrome(...SOFTWARE);
  const ends = async (what: string, name: string, options: string,
    want: RegExp, where: RegExp): Promise<void> => {
    const tab = await browser.tab("iso");
    const got = await ran(tab, name, options, 120);
    check(what, want.test(got) || got, true);
    const at = await tab.run("where");
    check(what + ", said", where.test(at) || at, true);
    await tab.send("Page.close");
  };
  const gpu = (size: string, more = ""): string =>
    `{ gpu: "any", args: ["60", "+RTS", "--gpu", "${size}", "-RTS"], ${more} }`;
  const sum = /^3988446240$/;
  await Promise.all([
    ends("a software device", "rounds", "{}", sum,
      /^on the cores: .* is software$/),
    ends("--gpu off", "rounds", gpu("off"), sum, /^$/),
    ends("more than there is", "rounds", gpu("8GB"), sum,
      /^on the cores: a heap of \d+ bytes is over the \d+ there is for it$/),
    ends("a shader the browser refuses", "no_shader", gpu("64MB"), sum,
      /^on the cores: /),
    ends("a shader compiled before the run", "rounds",
      gpu("64MB", "early: true"), sum, /^on goo/),
    ends("one refused before the run", "no_shader", gpu("64MB", "early: true"),
      sum, /^on the cores: /),
    ends("a device lost in mid-run", "lost", gpu("64MB"),
      /^exit rejected: a ! failed on the GPU: the GPU was lost: /, /^on goo/),
    ends("a fault of WebGPU's in mid-run", "invalid", gpu("64MB"),
      /^exit rejected: a ! failed on the GPU: .*usage/i, /^on goo/),
    goes_over(await browser.tab("iso")),
    stays(await browser.tab("iso")),
  ]);
  await browser.close();
}

// Images that stay on the device are drawn there, pixel for pixel as the
// cores draw them
async function stays(tab: Tab): Promise<void> {
  const { run } = tab;
  const { strike, is } = hands(tab);
  await run("void go('kept', { args: ['+RTS', '--gpu', 'off', '-RTS'] })");
  check("the cores' picture is still", await run(`(async () => {
    for (let i = 0, was = "", now; i < 40; i++, was = now) {
      await new Promise((r) => setTimeout(r, 500));
      now = c.width === 64 ? pixels().join() : "";
      if (now === was && new Set(now.split(",")).size > 99) {
        window.held = pixels();
        return drawn;
      }
    }
  })()`), 0);
  await strike("q");
  await is("it quits", "code", 0);
  await run("void go('kept', { gpu: 'any' })");
  for (const end = Date.now() + 100_000; Date.now() < end
    && !await run("drawn > 41"); await Bun.sleep(100)) {}
  check("the device draws the frames and the overlay", await run("drawn > 41"),
    true);
  await is("the device draws the same picture", `pixels()
    .filter((v, i) => v !== held[i]).length`, 0);
  await strike("q");
  await is("it quits again", "code", 0);
}

// a window opens at once, and its frames are the cores' and then the device's
async function goes_over(tab: Tab): Promise<void> {
  const { run } = tab;
  const { strike, is, said } = hands(tab);
  const whole = `[...pixels()].every((v, i) =>
    v === [(i >> 2) % 64 * 4, (i >> 8) * 5, 128, 255][i % 4])`;
  await run("void go('echo')");
  await said("a window on the cores", "focus True");
  await is("its picture", whole, true);
  let wrong = 0;
  for (const end = Date.now() + 100_000; Date.now() < end
    && !await run("dispatched"); await Bun.sleep(100)) {
    wrong += Number(!await run(whole));
  }
  await is("its frames went over to the device", "where.slice(0, 11)",
    "on some gpu");
  for (let i = 0; i < 20; i++) {
    await strike("k");
    wrong += Number(!await run(whole));
  }
  check("no picture was wrong", wrong, 0);
  await strike("q");
  await is("it quits", "[lines.filter((l) => l === 'text k').length, code]",
    [20, 0]);
}

// Main
// ====

const PARTS: Record<string, (name?: string) => Promise<void>> = { suite,
  window, stress, faults, gpu, device };

// says what a part found, and ends the gate when it is the last
function done(cut = ""): never {
  if (cut !== "") {
    fails.push(cut);
  }
  if (!lib.GATE) {
    fails.forEach((f) => console.log("FAIL " + f));
  }
  lib.verdict(checks - fails.length, checks);
}

if (import.meta.main) {
  const [part, name] = process.argv.slice(2).filter((a) => a !== "--gate");
  for (const at of part === undefined ? ["suite", "window", "stress", "faults"]
    : [part]) {
    const start = Date.now();
    const bomb = setTimeout(() => done(at + ": over " + String(LIMIT) + " s"),
      LIMIT * 1000);
    await PARTS[at](name).catch((e) => done(at + ": " + e.message));
    clearTimeout(bomb);
    console.log(at + ": " + ((Date.now() - start) / 1000).toFixed(0) + " s");
  }
  done();
}
