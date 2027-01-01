// Wgsl
// ====

// The `!` of a page's program, on WebGPU: lane() gives the shader, its
// tables and where things lie in its buffers. The device C of the CUDA
// dialect goes through clang's typed AST into WGSL, but for the few
// functions HELPERS writes by hand: what WebGPU has other rules for (no
// 64-bit integer, no fence between workgroups, no forward progress) and the
// free lists. H is index 0 of two buffers with the same places: P, plain,
// holds every term, node and result; M, atomic, the header, the counts, and
// the array words of a program that has Array.atomic. An atomic load skips
// the cache: with the terms read so, a frame of Bendcraft took fifteen times
// as long. S is the lanes' own: free lists, queue, stacks.

import * as child from "node:child_process";
import * as fs from "node:fs";
import * as path from "node:path";

// Types
// =====

// A clang JSON AST node.
type N = { kind: string; inner?: N[]; [k: string]: any };

type Ty =
  | { k: "void" }
  | { k: "bool" }
  | { k: "env" }
  | { k: "int"; w: number; s: boolean }
  | { k: "f32" }
  | { k: "ptr"; to: Ty }
  | { k: "arr"; of: Ty; n: number }
  | { k: "rec"; fs: { name: string; t: Ty }[] };

// Where a pointer points: into H or into S (a u32 index), at a WGSL
// variable (its reference), into a local array (its reference and an
// element offset), or into a table of TAB (its first word).
type Ptr =
  | { pk: "heap" | "own"; ix: string }
  | { pk: "ref"; r: string }
  | { pk: "arr"; r: string; off: string; n: number }
  | { pk: "tab"; at: number };

// A value: WGSL text in its type's representation, or a pointer. `b` marks
// a C int held as a WGSL bool (a comparison, a logical operator). A 64-bit
// one may know its low word's text, x, and that its high word is 0, n.
type Val = { s: string; t: Ty; b?: boolean; p?: Ptr; x?: string; n?: boolean };

// A place: a WGSL reference, H or S at a u32 index (vol: by an atomic), a
// table's word.
type Place =
  | { lk: "ref"; r: string; t: Ty; id?: string; n?: boolean }
  | { lk: "heap" | "own"; ix: string; t: Ty; vol: boolean }
  | { lk: "tab"; at: string; t: Ty }
  | { lk: "out"; j: number; t: Ty }
  | { lk: "env"; mem: boolean };

// A local: its WGSL name and C type, n when only its low word is kept, what
// it points at when that never moves, a spin's results by slot.
type Local = { name: string; t: Ty; id: string; n?: boolean; p?: Ptr;
  out?: Res[] };

// A result of a function: its high word is always 0 (low), it is always the
// parameter `from`, which its caller knows and nobody returns.
type Res = { low: boolean; from?: number | null; is?: Val };

// A statement: a line, a block its opening line heads (an if's with its
// else), or a line that waits for whether a result's high word is ever set.
type Stm = { line: string } | Blk | { slot: number; wide: string;
  low?: string };

type Blk = { open: string; kids: Stm[]; alt?: Stm[] };

// A function as emitted: what it returns, and of each result of a spin's
// (o in the C), or of the value returned, whether its high word is 0; and
// whether it takes the Env and holds a loop.
type Fun = { name: string; spin: boolean; env: boolean; loops: boolean;
  res: Res[]; text: string };

type Unit = {
  tds: Map<string, N>;
  recs: Map<string, N>;
  fns: Map<string, N>;
  globs: Map<string, N>;
  enums: Map<string, bigint>;
  tys: Map<string, Ty>;
  tabs: Map<string, number>;
  tab: number[];
  done: Map<string, Fun>;
  pure: Map<string, boolean>;
  atomics: boolean;
};

type Fn = {
  u: Unit;
  out: Stm[];
  locals: Map<string, Local>;
  names: Map<string, number>;
  tmp: number;
  ret: Ty;
  name: string;
  sets: Set<string>;
  outs: Set<string>;
  fixed: Set<string>;
  wide: Set<string>;
  res: Res[];
  spin?: string;
  env: boolean;
  loops: boolean;
  given: Map<string, number>;
  some: Set<string>;
};

// Constants
// =========

const VOID: Ty = { k: "void" };
const BOOL: Ty = { k: "bool" };
const F32: Ty = { k: "f32" };
const U32: Ty = { k: "int", w: 32, s: false };
const I32: Ty = { k: "int", w: 32, s: true };
const U64: Ty = { k: "int", w: 64, s: false };

const SCALARS: Record<string, Ty> = Object.setPrototypeOf({
  "void": VOID, "_Bool": BOOL, "bool": BOOL, "float": F32,
  "char": { k: "int", w: 8, s: true },
  "unsigned char": { k: "int", w: 8, s: false },
  "unsigned short": { k: "int", w: 16, s: false },
  "int": I32, "unsigned int": U32,
  "long": { k: "int", w: 64, s: true }, "unsigned long": U64,
  "long long": { k: "int", w: 64, s: true }, "unsigned long long": U64,
}, null);

// The CUDA builtins the dialect calls and the WGSL that stands for them;
// the math takes and gives f32, as CUDA's overloads do.
const MATH: Record<string, string> = { sqrt: "sqrt", exp: "exp", log: "log",
  log2: "log2", log10: "log10_", sin: "sin", cos: "cos", tan: "tan",
  asin: "asin", acos: "acos", atan: "atan", sinh: "sinh", cosh: "cosh",
  tanh: "tanh", floor: "floor", ceil: "ceil", trunc: "trunc", fabs: "abs",
  pow: "pow_", atan2: "atan2_", fmod: "fmod_" };

// The runtime's functions HELPERS holds, by how each argument is passed: not
// at all (-), the lane (e), a low word (l), a whole value (v), a pointer's
// index (p); low when a 64-bit one is given by its low word.
const HAND: Record<string, { as: string; low?: boolean }> = {
  err_post: { as: "-l" }, heap_alloc: { as: "el", low: true },
  heap_free: { as: "ell" }, term_triv: { as: "v" },
  term_peek: { as: "-v", low: true }, rfc_wrap: { as: "evl" },
  rfc_last: { as: "ev" }, task_open: { as: "-ll" }, lane_out: { as: "ev" },
  stk_full: { as: "p" }, atomicCAS: { as: "pll" },
};

const PRELUDE = [
  "typedef unsigned long long Own;",
  ...["Add", "Sub", "And", "Or", "Xor", "Min", "Max"].map((a) =>
    `unsigned atomic${a}(unsigned*, unsigned);`),
  "unsigned atomicCAS(unsigned*, unsigned, unsigned);",
  "void __threadfence(void);",
  "void __syncthreads(void);",
  "int __clz(int);",
  "int __popc(unsigned);",
  "_Bool stk_full(Own*);",
  "unsigned* blk_cell(unsigned long long*, unsigned long long, unsigned);",
  "void task_open(unsigned long long*, unsigned long long, unsigned);",
  ...Object.keys(MATH).map((m) => `float ${m}(float${m === "pow"
    || m === "atan2" || m === "fmod" ? ", float" : ""});`),
].join("\n") + "\n";

// The turns a loop may take, and how many times 64 all those of a task: past
// them its lane posts error 10. Every 64 a loop asks whether the bang is over
// and adds to its lane's count, in M's words where P has the program's
// constants; one that holds another, whose turns may be too few to be counted,
// does every 16, as if each were 16. A dispatch that does not end holds the GPU and the screen with it,
// and Tint adds a count of 64 bits to a loop not bounded by a constant. The
// count is no private variable, and spent takes the lane: a private one that is
// not the entry's alone made Metal inline thrice the code of a large kernel.
const FUEL = 1 << 18;

// Lanes, lanes a group, a page's u64 words, the tasks a half of the queue
// holds, a lane's words in S before its stack: eight free lists' heads and
// their counts, the late list, what its task left, the full lists of 32
// classes and which there are.
const LANES = 16384;
const GROUP = 128;
const PAGE = 128;
const QCAP = 1 << 19;
const OWN = 52;
const ROW = 2 * LANES;

// The header's u32 words, those the C counts from its LINEs and the rounds'.
// From LOW on the heap is the host's: the bang's arguments up to HIGH, of
// which GONE were freed, and the arrays that stay. FIRST is the bang's task,
// two words, 0 once it is queued. LATE says the last round left cells for one
// more (rfc_last). ERROR is the host's place for what E says.
const HEAD = { BUMP: 0, CAP: 2, SIDE: 4, SIDES: 6, QUEUED: 8, HELD: 10,
  WIDE: 11, TASKS: 12, STOP: 14, ROUND: 16, LOW: 18, HIGH: 19, GONE: 20,
  FIRST: 22, LATE: 24, DONE: 64, ERROR: 96, ROOT: 128 };

const ERRORS = { 1: "more tasks than the GPU's queue holds",
  3: "more than the GPU's heap holds",
  4: "a function the GPU does not hold", 7: "a recursion too deep for the GPU",
  10: "a loop on the GPU passed 2^18 turns, or a task's loops 2^24",
  11: "frontier drained without a result" };

function die(m: string): never {
  throw "Error: the ! for a page: " + m;
}

// Ast
// ===

// The device C as this lane runs it: the runtime's text with the edits a
// page needs, each of which dies if the text it knows has changed.
function lane_c(c: string): string {
  const cut = (at: string) => c.indexOf(`\n// ${at}\n`);
  if (cut("Work") < 0 || cut("Monk") < cut("Work")) {
    die("the runtime has no Work or Monk section");
  }
  // what a task leaves goes through S; an error is seen in a lane's own
  // word, and every loop polls by itself; H holds no ring and no stack; a
  // join count and a shared cell's start in M; a shared node's last owner
  // may have to leave it for the next round (rfc_last); a return pops at the
  // loop's head: right after the call that ran a lane's pixels Metal's
  // compiler lost the pop, for 16 lanes at once, in one frame of a thousand
  const edits: [string | RegExp, string][] = [
    [/^#define err_seen\(H\).*$/m, "#define err_seen(H) 0"],
    [/^#define err_spun\(H, n\).*$/m, "#define err_spun(H, n) false"],
    [/^#define HEAP_OFF .*$/m, "#define HEAP_OFF ALC_OFF"],
    [ROOM, "  if (stk_full(sp + (N) * CUBE)) {"],
    ["static Term work_loop(Env e, DEV Term* sp, Term t, u32 seq) {",
      "static Term work_loop(Env e, Own* sp, Term t, u32 seq) {"],
    ["sp -= LANE_STEP; WL_DYN((u32)STK(0)); }", "WL_DYN(~0u); }"],
    ["#define WL_ARGS(A, N) \\\n", "$&  WL_ROOM(N) \\\n"],
    ["  switch (fid) {\n#else", `  if (fid == ~0u) {
    sp -= LANE_STEP;
    fid = (u32)STK(0);
  }
$&`],
    ["  e.mem[loc + ar + 1] = ((u64)idx << 32) | rem;\n", `$&
  task_open(e.mem, loc + ar + 1, rem);\n`],
    ["FAR void term_drop(Env e, Term t) {", `Term rfc_last(Env e, Term t);
void lane_out(Env e, Term t);

$&`],
    [/ {8}a32_acq\(p\);\n {8}t = \(t [^\n]*\n {8}heap_free\(e, 0, r\);\n/,
      "        t = rfc_last(e, t);\n"],
    [/ {4}a32_acq\(c\);\n {4}heap_free\(e, 0, term_loc\(t\)\);\n {4}return src;/,
      `    return term_loc(rfc_last(e, RFC_BIT
      | term_blk(false, cls_fit(n) + 1, term_loc(t))));`],
  ];
  return edited(c.slice(0, cut("Work")) + c.slice(cut("Work"), cut("Monk"))
    .replace(/\breturn (?!0;|WL_)([^;]+);/g, "{ lane_out(e, $1); return 0; }")
    + c.slice(cut("Monk")), edits).replace(CELL, "$1blk_cell(");
}

const ROOM = "  if (DEVICE && sp + (N) * CUBE >= e.mem + HEAP_OFF + CUBE) {";

// an Array.atomic's word
const CELL = /(\ba32_\w+\()blk_ptr\(/g;

function edited(c: string, edits: [string | RegExp, string][]): string {
  return edits.reduce((s, [a, b]) => {
    const r = s.replace(a, b);
    return r === s ? die("the runtime changed at " + a) : r;
  }, c);
}

// The host's C as a page runs it: a corpus and stacks that fit its 4 GiB, a
// stack's end that no guard page tells, and what the program does to an array
// or an Image that the device has too (page, which is effs/page.c). An
// Array.set reads the word it drops: clang leaves such a load out, but not a
// look at whether the word is here.
export function page_c(c: string, page: string): string {
  const more = (at: string, add: string): [string, string] =>
    [at, at.replace(/\$/g, "$$$$") + add];
  const read = (seg: string) => seg.replace(
    /^ +u32 (\w+) = blk_read\(e\.mem, 0, .*;\n/gm, (line, x) =>
      seg.split(new RegExp(`\\b${x}\\b`)).length > 2 ? line : "");
  return edited(c.split(/^(?=\}| {2}WL_CASE\()/m).map(read).join(""), [
    [ROOM, "  if (sp + (N) > stk_end) {"],
    ["  u64   len = 1ull << 31;\n", "  u64   len = 1ull << (io_stk ? 25 : 29);\n"],
    more("  char* p   = pool_mmap(len + 16384 + alt);\n",
      "  stk_end = (Term*)(p + len);\n"),
    ["(!gpu ? 1ull << 33 :", "(!gpu ? 1ull << 31 :"],
    ["#define gpu_pass(H)\n", ""],
    ["// Heap\n// ====\n", page + "\n$&"],
    more("INLINE void heap_free(Env e, u32 cls, u64 loc) {\n",
      "  if (gpu_let(cls, loc)) {\n    return;\n  }\n"),
    ["    if (!term_triv(t)) {\n      u64 tag = term_tag(t);\n",
      "    if (gpu_away(t)) {\n      gpu_shed(t);\n      t = 0;\n    }\n$&"],
    ["  return (u64)*blk_ptr(H, loc, i);\n",
      "  gpu_see(loc * 2 + i);\n$&"],
    more("    *blk_ptr(H, loc, i) = (u32)v;\n", "    gpu_set(loc * 2 + i);\n"),
    ["  COPY(e.mem + dst, e.mem + src, n);\n", "  gpu_look(src, n);\n$&"],
    ["      pool_open();\n      cube_run(H, false);\n", "      gpu_rest();\n$&"],
  ]).replace(CELL, "$1gpu_cell(");
}

// Its typed AST, of what the work loop reaches alone: clang writes some
// four hundred bytes of JSON for one of C.
function ast_of(c: string, dir: string, cc: string): N {
  const at = (name: string) => path.join(dir, name);
  const run = (args: string[]): string => {
    const r = child.spawnSync(cc, ["-x", "c", "-std=gnu2x", ...args],
      { encoding: "utf8", maxBuffer: 2 ** 31 });
    return r.status === 0 ? r.stdout : die(cc + " failed on the device C:\n"
      + (r.stderr ?? "").slice(0, 4000));
  };
  fs.writeFileSync(at("dev.c"), lane_c(c));
  // a definition is a line that opens it to the one where its braces close
  const parts = [""];
  let depth = 0;
  for (const l of run(["-E", "-P", "-D__CUDACC_RTC__", "-D__device__=",
    "-DCUBE_LOG=7", at("dev.c")]).split("\n")) {
    if (depth > 0 || /^(static|extern)[^;{]*$/.test(parts[parts.length
      - 1])) {
      parts[parts.length - 1] += l + "\n";
    } else {
      parts.push(l + "\n");
    }
    depth += l.split("{").length - l.split("}").length;
  }
  const name = (p: string) => /^static[^={;]*?(\w+)\(/.exec(p.replace(
    /__attribute__\(\(.*?\)\)/g, ""))?.[1];
  const refs = new Map<string, string[]>();
  parts.forEach((p) => name(p) && p.includes("{") && refs.set(name(p)!,
    [...new Set(p.match(/\w+/g))]));
  const live = new Set<string>();
  const todo = ["work_loop", "term_drop"];
  while (todo.length > 0) {
    const f = todo.pop()!;
    if (refs.has(f) && !live.has(f)) {
      live.add(f);
      todo.push(...refs.get(f)!);
    }
  }
  fs.writeFileSync(at("dev.i"), PRELUDE + parts.filter((p) =>
    !p.startsWith("extern") && (name(p) === undefined || live.has(name(p)!)))
    .join(""));
  return JSON.parse(run(["-fno-builtin", "-fsyntax-only", "-Wno-everything",
    "-Xclang", "-ast-dump=json", at("dev.i")]));
}

// Unit
// ====

function unit_new(ast: N, atomics: boolean): Unit {
  const u: Unit = { tds: new Map(), recs: new Map(), fns: new Map(),
    globs: new Map(), enums: new Map(), tys: new Map(), tabs: new Map(),
    tab: [], done: new Map(), pure: new Map(), atomics };
  for (const d of ast.inner ?? []) {
    if (d.kind === "TypedefDecl") {
      u.tds.set(d.name, d);
    } else if (d.kind === "RecordDecl") {
      u.recs.set(d.id, d);
    } else if (d.kind === "FunctionDecl" && d.inner?.some((x) =>
      x.kind === "CompoundStmt")) {
      u.fns.set(d.name, d);
    } else if (d.kind === "VarDecl") {
      u.globs.set(d.name, d);
    } else if (d.kind === "EnumDecl") {
      let v = -1n;
      for (const x of d.inner ?? []) {
        if (x.kind === "EnumConstantDecl") {
          v = x.inner?.[0]?.value !== undefined ? BigInt(x.inner[0].value)
            : v + 1n;
          u.enums.set(x.name, v);
        }
      }
    }
  }
  return u;
}

// Ty
// ==

function ty_of(u: Unit, q: { qualType: string; desugaredQualType?: string })
  : Ty {
  return ty_str(u, /\bEnv\b/.test(q.qualType) ? q.qualType
    : q.desugaredQualType ?? q.qualType);
}

function ty_str(u: Unit, s: string): Ty {
  const hit = u.tys.get(s);
  if (hit !== undefined) {
    return hit;
  }
  const q = s.replace(/\b(const|volatile|restrict|struct)\b/g, " ")
    .replace(/\s+/g, " ").trim();
  const m = /^(.*?) ?\[(\d+)\]$/.exec(q);
  const t: Ty = q === "Env" ? { k: "env" }
    : q.endsWith("*") ? { k: "ptr", to: ty_str(u, q.slice(0, -1)) }
    : m !== null ? { k: "arr", of: ty_str(u, m[1]), n: Number(m[2]) }
    : SCALARS[q] ?? (u.tds.has(q) ? ty_td(u, u.tds.get(q)!)
      : die("a C type it does not know: " + s));
  u.tys.set(s, t);
  return t;
}

// A typedef's type: a table's record by its fields, or what it stands for.
function ty_td(u: Unit, d: N): Ty {
  const find = (n: N): string | undefined => n.ownedTagDecl?.id
    ?? (n.kind === "RecordType" ? n.decl?.id : undefined)
    ?? n.inner?.map(find).find((x) => x !== undefined);
  const rec = u.recs.get(find(d) ?? "");
  return rec === undefined
    ? ty_str(u, d.type.desugaredQualType ?? d.type.qualType)
    : { k: "rec", fs: rec.inner!.filter((f) => f.kind === "FieldDecl").map(
      (f) => ({ name: f.name, t: ty_of(u, f.type) })) };
}

// Its size in H's u32 words: what the heap holds is whole words.
function ty_words(t: Ty): number {
  return t.k === "int" && t.w === 64 ? 2 : t.k === "int" && t.w === 32
    || t.k === "f32" ? 1 : die("a " + t.k + " in the corpus");
}

function wide(t: Ty): boolean {
  return t.k === "int" && t.w === 64;
}

// Its WGSL type: an int of 32 bits or less is a u32 or i32 holding a value
// of its range, a 64-bit one a vec2<u32> (low, high) or, low, a u32.
function ty_wgsl(t: Ty, low = false): string {
  switch (t.k) {
    case "bool":
      return "bool";
    case "int":
      return t.w === 64 && !low ? "vec2<u32>" : t.s && !low ? "i32" : "u32";
    case "f32":
      return "f32";
    case "ptr":
      return "u32";
    case "arr":
      return `array<${ty_wgsl(t.of)}, ${t.n}>`;
  }
  return die("a value of type " + t.k);
}

function zero(t: Ty): string {
  return `${ty_wgsl(t)}()`;
}

// Fold
// ====

// C's integer constant expressions, folded exactly: a value wrapped to its
// type, or null. && and || fold on their first operand alone when it
// decides them, as `0 && x` does.
function fold(u: Unit, n: N): bigint | null {
  const t = n.type ? ty_of(u, n.type) : VOID;
  const xs = n.inner ?? [];
  if (t.k !== "int" && t.k !== "bool") {
    return null;
  }
  switch (n.kind) {
    case "IntegerLiteral":
      return wrap(t, BigInt(n.value));
    case "CXXBoolLiteralExpr":
      return n.value ? 1n : 0n;
    case "ConstantExpr":
      return n.value !== undefined ? wrap(t, BigInt(n.value)) : fold(u, xs[0]);
    case "ParenExpr":
      return fold(u, xs[0]);
    case "DeclRefExpr":
      return n.referencedDecl.kind === "EnumConstantDecl"
        ? u.enums.get(n.referencedDecl.name) ?? null : null;
    case "ImplicitCastExpr":
    case "CStyleCastExpr": {
      const v = ["IntegralCast", "NoOp", "IntegralToBoolean"]
        .includes(n.castKind) ? fold(u, xs[0]) : null;
      return v === null ? null : wrap(t, v);
    }
    case "UnaryOperator": {
      const v = ["-", "~", "!", "+"].includes(n.opcode) ? fold(u, xs[0])
        : null;
      return v === null ? null : n.opcode === "-" ? wrap(t, -v)
        : n.opcode === "~" ? wrap(t, ~v) : n.opcode === "!" ? (v === 0n
        ? 1n : 0n) : v;
    }
    case "ConditionalOperator": {
      const c = fold(u, xs[0]);
      return c === null ? null : fold(u, xs[c !== 0n ? 1 : 2]);
    }
    case "BinaryOperator": {
      const a = fold(u, xs[0]);
      const op = n.opcode;
      if (op === "&&" || op === "||") {
        const b = a === null || (a !== 0n) === (op === "||") ? null
          : fold(u, xs[1]);
        return a !== null && (a !== 0n) === (op === "||") ? (a !== 0n
          ? 1n : 0n) : b === null ? null : b !== 0n ? 1n : 0n;
      }
      const b = fold(u, xs[1]);
      return a === null || b === null ? null : fold_bin(t, op, a, b);
    }
  }
  return null;
}

function fold_bin(t: Ty, op: string, a: bigint, b: bigint): bigint | null {
  const w = t.k === "int" ? t.w : 1;
  switch (op) {
    case "+": return wrap(t, a + b);
    case "-": return wrap(t, a - b);
    case "*": return wrap(t, a * b);
    case "/": return b === 0n ? null : wrap(t, a / b);
    case "%": return b === 0n ? null : wrap(t, a % b);
    case "&": return wrap(t, a & b);
    case "|": return wrap(t, a | b);
    case "^": return wrap(t, a ^ b);
    case "<<": return b < 0n || b >= BigInt(w) ? null : wrap(t, a << b);
    case ">>": return b < 0n || b >= BigInt(w) ? null : wrap(t, a >> b);
    case "==": return a === b ? 1n : 0n;
    case "!=": return a !== b ? 1n : 0n;
    case "<": return a < b ? 1n : 0n;
    case "<=": return a <= b ? 1n : 0n;
    case ">": return a > b ? 1n : 0n;
    case ">=": return a >= b ? 1n : 0n;
  }
  return null;
}

function wrap(t: Ty, v: bigint): bigint {
  if (t.k !== "int") {
    return v !== 0n ? 1n : 0n;
  }
  const x = BigInt.asUintN(t.w, v);
  return t.s ? BigInt.asIntN(t.w, x) : x;
}

// A literal of an int or bool type.
function lit(t: Ty, v: bigint): Val {
  if (t.k === "bool") {
    return { s: v !== 0n ? "true" : "false", t };
  }
  if (t.k !== "int") {
    return die("a literal of a non-integer type");
  }
  if (t.w === 64) {
    const x = BigInt.asUintN(64, v);
    return { s: `vec2<u32>(${x & 0xFFFFFFFFn}u, ${x >> 32n}u)`, t,
      x: `${x & 0xFFFFFFFFn}u`, n: x >> 32n === 0n };
  }
  return { s: !t.s ? `${BigInt.asUintN(32, v)}u` : v === -(2n ** 31n)
    ? "i32(-2147483647 - 1)" : v < 0n ? `(${v}i)` : `${v}i`, t };
}

// Fn
// ==

function emit(f: Fn, line: string): void {
  f.out.push({ line });
}

function nest(f: Fn, open: string, go: () => void): Blk {
  const s: Blk = { open, kids: [] };
  const out = f.out;
  out.push(s);
  f.out = s.kids;
  go();
  f.out = out;
  return s;
}

function if_else(f: Fn, c: string, yes: () => void, no: () => void): void {
  const s = nest(f, `if (${c}) {`, yes);
  const out = f.out;
  f.out = s.alt = [];
  no();
  f.out = out;
}

function render(f: Fn, xs: Stm[], ind: string): string[] {
  return xs.flatMap((s) => "line" in s ? [ind + s.line]
    : "slot" in s ? back(f.res).includes(f.res[s.slot]) ? [ind
      + (f.res[s.slot].low ? s.low! : s.wide)] : []
    : [ind + s.open, ...render(f, s.kids, ind + "  "), ...s.alt ? [ind
      + "} else {", ...render(f, s.alt, ind + "  ")] : [], ind + "}"]);
}

// A C name without its leading underscores (WGSL reserves __), one kept
// before a digit (the C emitter's _11_0), counted by what it becomes.
function name_new(f: Fn, base: string): string {
  const stem = base.replace(/^_+/, "").replace(/^(?=\d)/, "_");
  const k = (f.names.get(stem) ?? 0) + 1;
  f.names.set(stem, k);
  return stem + "_" + k;
}

function tmp_new(f: Fn): string {
  return "t" + f.tmp++;
}

// A value held in a `let`, so what runs after cannot change it.
function hold(f: Fn, v: Val): Val {
  const keep = (s: string, t: Ty, low: boolean): string => {
    if (/^\d+[ui]$|^t\d+$/.test(s) || f.fixed.has(s)) {
      return s;
    }
    const n = tmp_new(f);
    emit(f, `let ${n} = ${s};`);
    return n;
  };
  if (v.p !== undefined) {
    const p = v.p;
    return "ix" in p ? { ...v, p: { ...p, ix: keep(p.ix, U32, false) } }
      : p.pk === "arr" ? { ...v, p: { ...p, off: keep(p.off, U32, false) } }
      : v;
  }
  return v.t.k === "env" ? v : v.n ? low_val(keep(v.x!, U32, true))
    : { ...v, x: undefined, s: keep(v.s, v.t, false) };
}

// Val
// ===

// A 64-bit value whose high word is 0, by its low word.
function low_val(x: string): Val {
  return { s: `vec2<u32>(${x}, 0u)`, t: U64, x, n: true };
}

// Its value in its type's representation: a bool-held int as 0 or 1.
function val(v: Val): string {
  const u = int_sfx(v.t);
  return !v.b || v.t.k === "bool" ? v.s : `select(0${u}, 1${u}, ${v.s})`;
}

function int_sfx(t: Ty): string {
  return t.k === "int" && t.s ? "i" : "u";
}

// Its truth, as C's scalar test reads it.
function cond(v: Val): string {
  const t = v.t;
  if (v.b || t.k === "bool") {
    return v.s;
  }
  if (v.p !== undefined) {
    return "ix" in v.p ? `(${v.p.ix} != 0u)` : "true";
  }
  const k = t.k === "int" ? lit_val(v) : null;
  return k !== null ? String(k !== 0n) : wide(t) ? v.n ? `(${v.x} != 0u)`
    : `any(${v.s} != vec2<u32>())` : t.k === "f32" ? `(${v.s} != 0.0)`
    : `(${v.s} != 0${int_sfx(t)})`;
}

function not(c: string): string {
  return c === "true" ? "false" : c === "false" ? "true" : `!${c}`;
}

// A literal's value, when the text is one (a folded operand).
function lit_val(v: Val): bigint | null {
  const m = /^\(?(-?\d+)[ui]\)?$/.exec(v.s)
    ?? /^vec2<u32>\((\d+)u, (\d+)u\)$/.exec(v.s);
  return v.b || v.p !== undefined || m === null ? null : m[2] === undefined
    ? BigInt(m[1]) : BigInt(m[1]) + (BigInt(m[2]) << 32n);
}

// An arithmetic value converted to the type t as C converts it.
function conv(v: Val, t: Ty): Val {
  const from = v.t;
  const k = lit_val(v);
  if (k !== null && (t.k === "int" || t.k === "bool") && from.k === "int") {
    return lit(t, wrap(t, from.w === 64 && from.s ? BigInt.asIntN(64, k)
      : k));
  }
  if (t.k === "bool") {
    return { s: cond(v), t };
  }
  if (t.k === "f32") {
    return from.k === "f32" ? v
      : v.b || from.k === "bool" ? { s: `select(0.0, 1.0, ${cond(v)})`, t }
      : from.k !== "int" || from.w === 64 && from.s
      ? die("an f32 from a signed 64-bit integer")
      : { s: wide(from) && !v.n ? `u64_f32(${v.s})` : `f32(${v.x ?? v.s})`, t };
  }
  if (t.k !== "int") {
    return die("a conversion to a non-arithmetic type");
  }
  if (v.b || from.k === "bool") {
    return t.w === 64 ? low_val(val({ s: cond(v), t: U32, b: true }))
      : { s: cond(v), t, b: true };
  }
  if (from.k === "f32") {
    return t.w === 64 ? die("a 64-bit integer from an f32")
      : conv({ s: `${t.s ? "i32" : "u32"}(${v.s})`, t: t.s ? I32 : U32 }, t);
  }
  if (from.k !== "int") {
    return die("a conversion from a non-arithmetic type");
  }
  if (t.w === 64) {
    return from.w === 64 ? { ...v, t } : from.s ? { s: `i2l(${v.s})`, t }
      : { ...low_val(v.s), t };
  }
  const s = from.w === 64 ? v.x ?? `${v.s}.x` : v.s;
  const signed = from.w < 64 && from.s;
  const bits = signed ? `bitcast<u32>(${s})` : s;
  if (t.w < 32 && !(from.w < 32 && !signed && from.w <= t.w)) {
    const k = 32 - t.w;
    return { s: t.s ? `((bitcast<i32>(${bits}) << ${k}u) >> ${k}u)`
      : `(${bits} & ${2 ** t.w - 1}u)`, t };
  }
  return { s: t.s === signed ? s : t.s ? `bitcast<i32>(${s})` : bits, t };
}

// An int's low 32 bits as a u32: an index, an offset, a shift count.
function low(v: Val): string {
  return val(conv(v, U32));
}

// An f32 by its bits; WGSL refuses a constant infinity or NaN.
function f32_lit(x: number): string {
  const d = new DataView(new ArrayBuffer(4));
  d.setFloat32(0, x);
  return `${Number.isFinite(x) ? "bitcast<f32>" : "f32_bits"}(0x${
    d.getUint32(0).toString(16)}u)`;
}

// Index arithmetic, folded when both sides are literals.
function ix_add(a: string, b: string): string {
  const x = /^(\d+)u$/.exec(a);
  const y = /^(\d+)u$/.exec(b);
  return x && y ? `${(Number(x[1]) + Number(y[1])) >>> 0}u` : y?.[1] === "0"
    ? a : x?.[1] === "0" ? b : `(${a} + ${b})`;
}

function ix_mul(a: string, k: number): string {
  const x = /^(\d+)u$/.exec(a);
  return x ? `${Math.imul(Number(x[1]), k) >>> 0}u` : k === 1 ? a
    : `(${a} * ${k}u)`;
}

// Place
// =====

function place(f: Fn, n: N): Place {
  const t = ty_of(f.u, n.type);
  const vol = /\bvolatile\b/.test(n.type.qualType);
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "ParenExpr":
      return place(f, xs[0]);
    case "DeclRefExpr": {
      const d = n.referencedDecl;
      const l = f.locals.get(d.id);
      return l !== undefined ? t.k === "env" ? { lk: "env", mem: false }
        : { lk: "ref", r: l.name, t, id: d.id, n: l.n }
        : f.u.globs.has(d.name) ? { lk: "tab", at: `${tab_of(f.u, d.name)}u`,
          t } : die("a reference it cannot see: " + d.name);
    }
    case "ArraySubscriptExpr": {
      const l = f.locals.get(decl_of(xs[0]) ?? "");
      const i = ex(f, xs[1]);
      const j = Number(lit_val(i));
      return l !== undefined && l.id === f.spin ? { lk: "out", j, t }
        : l?.out !== undefined ? slot(l, j, t) : elem(ex(f, xs[0]).p
        ?? die("a subscript of a non-pointer"), i, t, vol);
    }
    case "UnaryOperator":
      return elem((n.opcode === "*" ? ex(f, xs[0]).p : undefined)
        ?? die("a place of a unary " + n.opcode), lit(U32, 0n), t, vol);
    case "MemberExpr": {
      const b = place(f, xs[0]);
      const rt = b.lk === "env" ? null : b.t;
      if (rt === null) {
        return n.name === "mem" ? { lk: "env", mem: true }
          : die("an Env's " + n.name);
      }
      const i = rt.k === "rec" ? rt.fs.findIndex((x) => x.name === n.name)
        : -1;
      return i >= 0 && b.lk === "tab" ? { lk: "tab", at: ix_add(b.at, `${i}u`),
        t } : die("a member it cannot find: " + n.name);
    }
  }
  return die("a place of " + n.kind);
}

// The variable an expression names, if it is one.
function decl_of(n: N): string | undefined {
  return n.kind === "DeclRefExpr" ? n.referencedDecl.id
    : n.kind === "ImplicitCastExpr" || n.kind === "ParenExpr"
      ? decl_of(n.inner![0]) : undefined;
}

// What a spin returns: its results but the parameters among them, a record
// when they are more than one.
function back(res: Res[]): Res[] {
  return res.filter((r) => typeof r.from !== "number");
}

function field(name: string, res: Res[], j: number): string {
  return back(res).length === 1 ? name : `${name}.r${j}`;
}

// Result j of the spin whose results came in l.
function slot(l: Local, j: number, t: Ty): Place {
  const { low: n, is } = l.out![j];
  return { lk: "ref", t, n, r: is === undefined ? field(l.name, l.out!, j)
    : n ? is.x! : is.s };
}

function ptr_to(v: Val): Ty {
  return v.t.k === "ptr" ? v.t.to : die("a -> on a non-pointer");
}

// The element i past where p points.
function elem(p: Ptr, i: Val, t: Ty, vol: boolean): Place {
  const k = low(i);
  switch (p.pk) {
    case "heap":
    case "own":
      return { lk: p.pk, ix: ix_add(p.ix, ix_mul(k, ty_words(t))), t, vol };
    case "ref":
      return k === "0u" ? { lk: "ref", r: p.r, t }
        : die("an offset from a pointer to a scalar");
    case "arr":
      return { lk: "ref", r: `${p.r}[${ix_add(p.off, k)}]`, t };
    case "tab":
      return { lk: "tab", at: ix_add(`${p.at}u`, ix_mul(k, tab_words(t))), t };
  }
}

function addr(pl: Place): Ptr {
  return pl.lk === "ref" ? { pk: "ref", r: pl.r }
    : pl.lk === "heap" || pl.lk === "own" ? { pk: pl.lk, ix: pl.ix }
    : pl.lk === "tab" ? { pk: "tab", at: Number(/^(\d+)u$/.exec(pl.at)?.[1]
      ?? die("a table address at a moving index")) }
    : die("the address of an Env");
}

function load(f: Fn, pl: Place): Val {
  if (pl.lk === "env") {
    return pl.mem ? { s: "", t: { k: "ptr", to: U64 }, p: { pk: "heap",
      ix: "0u" } } : { s: "", t: { k: "env" } };
  }
  const t = pl.t;
  if (t.k === "ptr") {
    return { s: "", t, p: (pl.lk === "ref" ? f.locals.get(pl.id!)?.p
      : undefined) ?? die("a pointer read from memory") };
  }
  switch (pl.lk) {
    case "ref":
      return pl.n ? low_val(pl.r) : { s: pl.r, t };
    case "tab":
      return wide(t) ? { s: `vec2<u32>(TAB[${pl.at}], TAB[${ix_add(pl.at,
        "1u")}])`, t, x: `TAB[${pl.at}]` } : { s: t.k === "f32"
        ? `bitcast<f32>(TAB[${pl.at}])` : t.k === "int" && t.s
        ? `bitcast<i32>(TAB[${pl.at}])` : `TAB[${pl.at}]`, t };
  }
  if (wide(t)) {
    const b = pl.lk === "heap" ? "P" : "S";
    return { s: `ld_${b}(${pl.ix})`, t, x: `${b}[${pl.ix}]` };
  }
  return pl.lk === "own" || t.k !== "int" || t.w !== 32 || t.s
    ? die("a corpus load of a " + t.k)
    : { s: pl.vol ? `atomicLoad(&M[${pl.ix}])` : `word(${pl.ix})`, t };
}

// A line that keeps x in the variable r, a 64-bit one of which may be kept
// by its low word: one that turns out to need both is made anew (Wide).
class Wide extends Error {}

function store(f: Fn, pl: Place, v: Val): void {
  if (pl.lk === "env" || pl.lk === "tab") {
    return die("a store into a table");
  }
  const t = pl.t;
  if (t.k === "ptr") {
    const p = v.p;
    return pl.lk === "ref" && p !== undefined && "ix" in p
      && p.pk === f.locals.get(pl.id!)?.p?.pk
      ? emit(f, `${pl.r} = ${p.ix};`) : die("a pointer stored in memory");
  }
  const x = conv_as(v, t);
  if (pl.lk === "out") {
    return result(f, pl.j, "o", x);
  }
  if (pl.lk === "ref") {
    if (pl.n && !x.n && pl.id !== undefined) {
      f.wide.add(pl.id);
      throw new Wide();
    }
    f.some.delete(pl.id!);
    const y = pl.n ? low(x) : val(x);
    return y === pl.r ? undefined : emit(f, `${pl.r} = ${y};`);
  }
  if (wide(t)) {
    const whole = f.u.atomics && /^c_blk_(fill|half|node)/.test(f.name);
    return emit(f, whole && x.x?.startsWith("P[")
      ? `mv(${pl.ix}, ${x.x.slice(2, -1)});`
      : `st_${pl.lk === "own" ? "S" : whole ? "PM" : "P"}(${pl.ix}, ${x.s});`);
  }
  emit(f, pl.lk === "own" || t.k !== "int" || t.w !== 32
    ? die("a corpus store of a " + t.k)
    : pl.vol ? `atomicStore(&M[${pl.ix}], ${val(x)});`
    : `put(${pl.ix}, ${val(x)});`);
}

// A line that gives result j: its text waits for what every one that does
// has in common.
function result(f: Fn, j: number, to: string, x: Val): void {
  const r = f.res[j];
  const from = f.given.get(x.n ? x.x! : x.s) ?? null;
  r.low &&= x.n === true;
  r.from = r.from === undefined || r.from === from ? from : null;
  const at = () => to === "o" ? field("o", f.res, j) + " = " : to;
  f.out.push({ slot: j, get wide() { return `${at()}${val(x)};`; },
    get low() { return `${at()}${x.x};`; } });
}

// A value made the type t: arithmetic converted, a pointer as it is.
function conv_as(v: Val, t: Ty): Val {
  return (t.k === "int" || t.k === "bool" || t.k === "f32")
    && (v.t.k === "int" || v.t.k === "bool" || v.t.k === "f32") ? conv(v, t)
    : v;
}

// Tab
// ===

// A table row's words in TAB: a u64 two, a record a word a field.
function tab_words(t: Ty): number {
  return t.k === "rec" ? t.fs.length : t.k === "int" && t.w === 64 ? 2 : 1;
}

// A global table's first word in TAB, its initializer folded: a u64 row
// is two words, an f32 its bits, a record's its fields, a word each.
function tab_of(u: Unit, name: string): number {
  const hit = u.tabs.get(name);
  if (hit !== undefined) {
    return hit;
  }
  const d = u.globs.get(name)!;
  const t = ty_of(u, d.type);
  const el = t.k === "arr" ? t.of : die("a global that is not a table: "
    + name);
  const at = u.tab.length;
  const init = d.inner?.[0]?.kind === "InitListExpr" ? d.inner[0].inner ?? []
    : die("a table without an initializer: " + name);
  for (const x of el.k === "rec" ? init.flatMap((x) => x.inner ?? []) : init) {
    const v = el.k === "f32" ? null : fold(u, x);
    if (el.k === "f32") {
      const d = new DataView(new ArrayBuffer(4));
      d.setFloat32(0, f32_fold(x));
      u.tab.push(d.getUint32(0));
    } else if (v === null) {
      die("a table row that does not fold: " + name);
    } else if (el.k === "int" && el.w === 64) {
      const w = BigInt.asUintN(64, v);
      u.tab.push(Number(w & 0xFFFFFFFFn), Number(w >> 32n));
    } else {
      u.tab.push(Number(BigInt.asUintN(32, v)));
    }
  }
  u.tabs.set(name, at);
  return at;
}

function f32_fold(n: N): number {
  return n.kind === "FloatingLiteral" ? Number(n.value) : n.inner?.length
    ? f32_fold(n.inner[0]) : die("an f32 table row that does not fold");
}

// Ex
// ==

function ex(f: Fn, n: N): Val {
  const t = n.type ? ty_of(f.u, n.type) : VOID;
  const xs = n.inner ?? [];
  if (t.k === "int" || t.k === "bool") {
    const c = fold(f.u, n);
    if (c !== null) {
      return lit(t, c);
    }
  }
  switch (n.kind) {
    case "ParenExpr":
    case "ConstantExpr":
      return ex(f, xs[0]);
    case "FloatingLiteral":
      return { s: f32_lit(Number(n.value)), t: F32 };
    case "ImplicitCastExpr":
    case "CStyleCastExpr":
      return ex_cast(f, n, t);
    case "BinaryOperator":
      return ex_bin(f, n, t);
    case "CompoundAssignOperator":
      return ex_set(f, n);
    case "UnaryOperator":
      return ex_un(f, n, t);
    case "ConditionalOperator":
      return ex_sel(f, n, t);
    case "CallExpr":
      return ex_call(f, n, t);
  }
  return die("an expression it does not know: " + n.kind + " in " + f.name);
}

function ex_cast(f: Fn, n: N, t: Ty): Val {
  const x = n.inner![0];
  switch (n.castKind) {
    case "LValueToRValue":
      return load(f, place(f, x));
    case "NoOp":
    case "FloatingCast":
      return { ...ex(f, x), t };
    case "IntegralCast":
    case "IntegralToBoolean":
    case "FloatingToBoolean":
    case "IntegralToFloating":
    case "FloatingToIntegral":
      return conv(ex(f, x), t);
    case "PointerToBoolean":
      return { s: cond(ex(f, x)), t: BOOL };
    case "BitCast": {
      const v = ex(f, x);
      return v.p !== undefined ? { s: "", t, p: v.p }
        : die("a bit cast of a non-pointer");
    }
    case "ArrayToPointerDecay": {
      const pl = place(f, x);
      const p: Ptr = pl.lk === "tab" ? addr(pl) : pl.lk === "ref"
        && pl.t.k === "arr" ? { pk: "arr", r: pl.r, off: "0u", n: pl.t.n }
        : die("an array that is neither local nor a table");
      return { s: "", t, p };
    }
    case "ToVoid":
      return { ...ex(f, x), t: VOID };
  }
  return die("a cast it does not know: " + n.castKind);
}

const CMPS = ["==", "!=", "<", "<=", ">", ">="];

function ex_bin(f: Fn, n: N, t: Ty): Val {
  const op = n.opcode;
  const [l, r] = n.inner!;
  if (op === "=") {
    return ex_set(f, n);
  }
  if (op === ",") {
    stmt(f, l);
    return ex(f, r);
  }
  if (op === "&&" || op === "||") {
    const a = cond(ex(f, l));
    if (a === "true" || a === "false") {
      return (a === "true") === (op === "||") ? { s: a, t, b: true }
        : { s: cond(ex(f, r)), t, b: true };
    }
    if (!needs(f.u, r)) {
      const b = cond(ex(f, r));
      return { s: b === "true" || b === "false" ? (b === "true")
        === (op === "||") ? b : a : `(${a} ${op} ${b})`, t, b: true };
    }
    const v = tmp_new(f);
    emit(f, `var ${v} = ${a};`);
    nest(f, `if (${op === "&&" ? v : "!" + v}) {`, () => emit(f,
      `${v} = ${cond(ex(f, r))};`));
    return { s: v, t, b: true };
  }
  let a = ex(f, l);
  if (needs(f.u, r)) {
    a = hold(f, a);
  }
  const b = ex(f, r);
  if (a.p !== undefined || b.p !== undefined) {
    return ex_ptr(op, a, b, t);
  }
  if (op === "-" && a.n && lit_val(b) === 1n && f.some.has(decl_of(l)!)) {
    return { ...low_val(`(${a.x} - 1u)`), t };
  }
  const [x, y] = [a, b].map((v) => v.t.k === "int" ? lit_val(v) : null);
  const k = x === null || y === null ? null : fold_bin(t, op, wrap(a.t, x),
    wrap(b.t, y));
  return k !== null ? lit(t, k) : CMPS.includes(op) ? { s: cmp(op, a, b), t,
    b: true } : arith(op, a, b, t);
}

function cmp(op: string, a: Val, b: Val): string {
  const t = a.b ? b.t : a.t;
  if (!wide(t) || a.n && b.n) {
    return wide(t) ? `(${a.x} ${op} ${b.x})` : `(${val(a)} ${op} ${val(b)})`;
  }
  const lt = t.k === "int" && t.s ? "i64_lt" : "u64_lt";
  switch (a.s === b.s ? "" : op) {
    case "": return String(op.endsWith("="));
    case "==": return `all(${a.s} == ${b.s})`;
    case "!=": return `any(${a.s} != ${b.s})`;
    case "<": return `${lt}(${a.s}, ${b.s})`;
    case ">": return `${lt}(${b.s}, ${a.s})`;
    case "<=": return `!${lt}(${b.s}, ${a.s})`;
    default: return `!${lt}(${a.s}, ${b.s})`;
  }
}

function arith(op: string, l: Val, r: Val, t: Ty): Val {
  const a = conv_as(l, t);
  const shift = op === "<<" || op === ">>";
  const b = shift ? r : conv_as(r, t);
  if (t.k === "int" && t.w === 64) {
    return shift ? shift_64(op, a, b, t.s) : arith_64(op, a, b, t.s);
  }
  const k = shift ? null : lit_val(b);
  if (t.k === "int" && !t.s && (op === "/" || op === "%")) {
    const s = k === null || k === 0n ? `${op === "/" ? "u32_div" : "u32_rem"}(${
      val(a)}, ${val(b)})` : (k & (k - 1n)) !== 0n ? `(${val(a)} ${op} ${k}u)`
      : op === "/" ? `(${val(a)} >> ${k.toString(2).length - 1}u)`
      : `(${val(a)} & ${k - 1n}u)`;
    return { s, t };
  }
  return { s: `(${t.k === "f32" ? live([a, b]).join(` ${op} `)
    : `${val(a)} ${op} ${shift ? low(b) : val(b)}`})`, t };
}

// Floats as text; WGSL refuses constants whose sum, quotient or logarithm is
// no number, so one of a few that are all constants goes by a function.
function live(vs: Val[]): string[] {
  const xs = vs.map((v) => val(v));
  return xs.some((x) => /[A-Za-z_]/.test(x.replace(/bitcast<f32>|\b\d\w*/g,
    ""))) ? xs : [`f32_bits(bitcast<u32>(${xs[0]}))`, ...xs.slice(1)];
}

// The low word of most 64-bit results is the low words' own, and what is
// asked of a 64-bit value is most often no more: an index, a U32 in a Term.
function arith_64(op: string, a: Val, b: Val, s: boolean): Val {
  const t: Ty = { k: "int", w: 64, s };
  const n = a.n && b.n;
  const fn: Record<string, string> = { "+": "u64_add", "-": "u64_sub",
    "*": "u64_mul", "/": s ? "i64_div" : "u64_div", "%": s ? "i64_rem"
    : "u64_rem" };
  if (op === "/" || op === "%") {
    return n ? { ...low_val(arith(op, conv(a, U32), conv(b, U32), U32).s), t }
      : { s: `${fn[op]}(${a.s}, ${b.s})`, t };
  }
  const x = op === "+" ? ix_add(low(a), low(b)) : `(${low(a)} ${op} ${low(b)})`;
  const hi = op === "|" && b.n ? /^vec2<u32>\(0u, (\d+u)\)$/.exec(a.s) : null;
  if (hi !== null) {
    return { s: `vec2<u32>(${b.x}, ${hi[1]})`, t, x: b.x };
  }
  return (op === "&" ? a.n || b.n : n && (op === "|" || op === "^"))
    ? { ...low_val(x), t } : { s: fn[op] !== undefined ? `${fn[op]}(${a.s}, ${
      b.s})` : `(${a.s} ${op} ${b.s})`, t, x };
}

function shift_64(op: string, a: Val, b: Val, s: boolean): Val {
  const t: Ty = { k: "int", w: 64, s };
  const k = lit_val(b);
  const u = low(b);
  if (k !== null && k < 32n && op === "<<") {
    return { s: `u64_shl(${a.s}, ${u})`, t, x: `(${low(a)} << ${u})` };
  }
  if (k !== null && op === ">>" && !s && (a.n || k >= 32n)) {
    return { ...low_val(a.n ? k < 32n ? `(${a.x} >> ${u})` : "0u"
      : k === 32n ? `${a.s}.y` : `(${a.s}.y >> ${k - 32n}u)`), t };
  }
  return { s: `${op === "<<" ? "u64_shl" : s ? "i64_shr" : "u64_shr"}(${a.s
    }, ${u})`, t };
}

// Pointer arithmetic and comparison: an offset scales by the element's
// words; two pointers compare as indices.
function ex_ptr(op: string, a: Val, b: Val, t: Ty): Val {
  if (a.p !== undefined && b.p !== undefined) {
    return "ix" in a.p && "ix" in b.p && a.p.pk === b.p.pk && CMPS.includes(op)
      ? { s: `(${a.p.ix} ${op} ${b.p.ix})`, t, b: true }
      : die("two pointers in a " + op);
  }
  const [p, i] = a.p !== undefined ? [a, b] : [b, a];
  return op === "+" || op === "-" && a.p !== undefined
    ? { s: "", t, p: ptr_move(ptr_to(p), p.p!, i, op === "-") }
    : die("a pointer operator " + op);
}

function ptr_move(el: Ty, p: Ptr, i: Val, back: boolean): Ptr {
  const k = low(i);
  const d = back ? (/^\d+u$/.test(k) ? `${(-Number(k.slice(0, -1))) >>> 0}u`
    : `(0u - ${k})`) : k;
  switch (p.pk) {
    case "heap":
    case "own":
      return { pk: p.pk, ix: ix_add(p.ix, ix_mul(d, ty_words(el))) };
    case "arr":
      return { ...p, off: ix_add(p.off, d) };
    default:
      return k === "0u" ? p : die("a pointer to a scalar moved");
  }
}

// An assignment, plain or compound; its value is what was stored, held when
// it is asked for.
function ex_set(f: Fn, n: N, asked = true): Val {
  const [l, r] = n.inner!;
  let pl = place(f, l);
  if (needs(f.u, r) && (pl.lk === "heap" || pl.lk === "own")) {
    pl = { ...pl, ix: hold(f, { s: pl.ix, t: U32 }).s };
  }
  const v = n.opcode === "=" ? conv_as(ex(f, r), ty_of(f.u, l.type))
    : set_op(f, n, pl, r);
  const held = asked ? hold(f, v) : v;
  store(f, pl, held);
  return held;
}

function set_op(f: Fn, n: N, pl: Place, r: N): Val {
  const op = n.opcode.slice(0, -1);
  const old = load(f, pl);
  if (old.p !== undefined) {
    return { s: "", t: old.t, p: ptr_move(ptr_to(old), old.p, ex(f, r),
      op === "-") };
  }
  const lt = ty_of(f.u, n.computeLHSType);
  const rt = ty_of(f.u, n.computeResultType);
  return conv(arith(op, conv(old, lt), ex(f, r), rt), old.t);
}

function ex_un(f: Fn, n: N, t: Ty): Val {
  const x = n.inner![0];
  switch (n.opcode) {
    case "&":
      return { s: "", t, p: addr(place(f, x)) };
    case "++":
    case "--":
      return ex_step(f, n);
    case "!":
      return { s: not(cond(ex(f, x))), t, b: true };
    case "+":
      return ex(f, x);
    case "~":
      return { s: `(~${val(ex(f, x))})`, t };
    case "-": {
      const v = val(ex(f, x));
      return { s: wide(t) ? `u64_sub(vec2<u32>(), ${v})` : t.k === "int"
        && !t.s ? `(0u - ${v})` : `(-${v})`, t };
    }
    case "__extension__":
      return ex(f, x);
  }
  return die("a unary operator " + n.opcode);
}

// ++ and --: the new value stored; the expression is the new or the old.
function ex_step(f: Fn, n: N): Val {
  const pl = place(f, n.inner![0]);
  const old = hold(f, load(f, pl));
  const op = n.opcode === "++" ? "+" : "-";
  const one = lit(old.t.k === "int" ? old.t : I32, 1n);
  const nw = hold(f, old.p !== undefined ? { s: "", t: old.t, p: ptr_move(
    ptr_to(old), old.p, one, op === "-") } : arith(op, old, one, old.t));
  store(f, pl, nw);
  return n.isPostfix ? old : nw;
}

// An expression without the casts, the parentheses and the choices already
// made around it.
function bare(u: Unit, n: N): N {
  const c = n.kind === "ConditionalOperator" ? fold(u, n.inner![0]) : null;
  return c !== null ? bare(u, n.inner![c !== 0n ? 1 : 2])
    : n.kind === "ParenExpr" || n.kind.endsWith("CastExpr")
      ? bare(u, n.inner![0]) : n;
}

// c ? a : b. Where the runtime asks for an array's place, held or read, of a
// term that is no node here: the term's low word. Else a select when both
// sides are light, else an if.
function ex_sel(f: Fn, n: N, t: Ty): Val {
  const [c, a, b] = n.inner!;
  const [is, no] = [bare(f.u, c), bare(f.u, b)];
  if (is.opcode === "==" && no.kind === "CallExpr" && ["term_peek", "term_loc"]
    .includes(callee(no)) && ex(f, is.inner![0]).n) {
    return conv_as(ex(f, b), t);
  }
  const C = cond(ex(f, c));
  if (C === "true" || C === "false") {
    return conv_as(ex(f, C === "true" ? a : b), t);
  }
  if (!needs(f.u, n)) {
    const A = conv_as(ex(f, a), t);
    const B = conv_as(ex(f, b), t);
    return A.p !== undefined || B.p !== undefined
      ? die("a choice between pointers") : A.n && B.n
      ? low_val(`select(${B.x}, ${A.x}, ${C})`) : { s: `select(${val(B)}, ${
        val(A)}, ${C})`, t };
  }
  const v = tmp_new(f);
  const at = f.out.length;
  const got: Val[] = [];
  if_else(f, C, () => got.push(conv_as(ex(f, a), t)), () => got.push(
    conv_as(ex(f, b), t)));
  const n0 = got.every((x) => x.n);
  const s = f.out[at] as Blk;
  f.out.splice(at, 0, { line: `var ${v}: ${ty_wgsl(t, n0)};` });
  [s.kids, s.alt!].forEach((xs, i) => xs.push({ line: `${v} = ${n0
    ? got[i].x : val(got[i])};` }));
  return n0 ? low_val(v) : { s: v, t };
}

// Needs
// =====

// Does an expression need statements before it: an assignment, a step, a
// comma, a short-circuit whose second side does, or a choice that cannot
// be a select, a side of which calls what is not free to run for nothing?
function needs(u: Unit, n: N): boolean {
  switch (n.kind) {
    case "CompoundAssignOperator":
      return true;
    case "UnaryOperator":
      return n.opcode === "++" || n.opcode === "--" || needs(u, n.inner![0]);
    case "BinaryOperator":
      if (n.opcode === "=" || n.opcode === ",") {
        return true;
      }
      break;
    case "ConditionalOperator": {
      const [c, a, b] = n.inner!;
      const k = fold(u, c);
      return k !== null ? needs(u, k !== 0n ? a : b) : needs(u, c)
        || !light(u, a) || !light(u, b);
    }
  }
  return (n.inner ?? []).some((x) => needs(u, x));
}

// A light expression calls light functions alone, and reads no memory: what
// a choice does not take is not read.
function light(u: Unit, n: N): boolean {
  return !needs(u, n) && !(n.kind === "ArraySubscriptExpr"
    && n.inner![0].castKind !== "ArrayToPointerDecay")
    && (n.kind !== "CallExpr" || fn_light(u, callee(n)))
    && (n.inner ?? []).every((x) => light(u, x));
}

function fn_light(u: Unit, name: string): boolean {
  const hit = u.pure.get(name);
  if (hit === undefined) {
    const d = u.fns.get(name);
    u.pure.set(name, name in MATH || name in INLINE || name === "__clz"
      || name === "__popc" || !(name in HAND) && d !== undefined
      && !/"(For|While|Do|Switch)Stmt"/.test(JSON.stringify(d))
      && d.inner!.every((x) => light(u, x)));
  }
  return hit ?? u.pure.get(name)!;
}

function callee(n: N): string {
  let c = n.inner![0];
  while (c.kind !== "DeclRefExpr") {
    c = c.inner?.[0] ?? die("a call through a pointer");
  }
  return c.referencedDecl.name;
}

// Call
// ====

// The runtime's functions that are an expression here, or none at all of a
// value known to be no node.
const INLINE: Record<string, (vs: Val[]) => Val> = {
  f32_unbox: ([x]) => ({ s: `bitcast<f32>(${low(x)})`, t: F32 }),
  f32_rewrap: ([x]) => low_val(`bitcast<u32>(${val(x)})`),
  f32_to_u32: ([x]) => low_val(`f32_u32(bitcast<f32>(${low(x)}))`),
  term_loc: ([t]) => low_val(low(t)),
  term_tag: ([t]) => low_val(t.n ? "0u" : `((${t.s}.y >> 24u) & 127u)`),
  term_aux: ([t]) => ({ s: t.n ? "0u" : `((${t.s}.y >> 8u) & 65535u)`,
    t: U32 }),
  term_rfc: ([t]) => ({ s: t.n ? "false" : `(${t.s}.y >= 0x80000000u)`,
    t: BOOL }),
  blk_ptr: ([, loc, i]) => word_ptr(ix_add(ix_mul(low(loc), 2), low(i))),
  blk_cell: ([, loc, i]) => word_ptr(`marked(${ix_add(ix_mul(low(loc), 2),
    low(i))})`),
  __threadfence: () => ({ s: "", t: VOID }),
};

function word_ptr(ix: string): Val {
  return { s: "", t: { k: "ptr", to: U32 }, p: { pk: "heap", ix } };
}

const NODELESS: Record<string, (vs: Val[]) => Val> = {
  term_triv: () => ({ s: "true", t: BOOL }), term_peek: (vs) => vs[1],
  term_keep: (vs) => vs[1], term_sink: () => ({ s: "", t: VOID }),
};

// Arguments in order; one that needs statements first holds those before.
function ex_list(f: Fn, xs: N[]): Val[] {
  const vs: Val[] = [];
  for (const x of xs) {
    if (needs(f.u, x)) {
      vs.forEach((v, j) => vs[j] = hold(f, v));
    }
    vs.push(ex(f, x));
  }
  return vs;
}

function ex_call(f: Fn, n: N, t: Ty): Val {
  const name = callee(n);
  const vs = ex_list(f, n.inner!.slice(1));
  const given = (s: string, low?: boolean): Val => low ? low_val(s)
    : { s, t };
  if (name in INLINE) {
    return INLINE[name](vs);
  }
  if (name in NODELESS && vs[vs.length === 1 ? 0 : 1].n) {
    return NODELESS[name](vs);
  }
  const at = (v: Val): string => v.p !== undefined && "ix" in v.p ? v.p.ix
    : die("a pointer off the corpus passed to " + name);
  if (name in HAND) {
    const { as, low: l } = HAND[name];
    f.env ||= as[0] === "e";
    return given(`${name}(${vs.flatMap((v, i) => as[i] === "-" ? []
      : [as[i] === "e" ? "e" : as[i] === "p" ? at(v) : as[i] === "l" ? low(v)
        : val(v)]).join(", ")})`, l);
  }
  if (name.startsWith("atomic")) {
    return given(`${name}(&M[${at(vs[0])}], ${val(vs[1])})`);
  }
  if (name === "__clz") {
    return given(`countLeadingZeros(${val(vs[0])})`);
  }
  if (name === "__popc") {
    return given(`bitcast<i32>(countOneBits(${val(vs[0])}))`);
  }
  if (name in MATH) {
    return given(`${MATH[name]}(${live(vs.map((v) => conv(v, F32)))
      .join(", ")})`);
  }
  const g = fun_of(f.u, name, vs);
  f.env ||= g.env;
  f.loops ||= g.loops;
  return given(call_text(g, vs), wide(t) && !g.spin && g.res[0].low);
}

function call_text(g: Fun, vs: Val[]): string {
  return `${g.name}(${[...g.env ? ["e"] : [], ...vs.flatMap((v, i) => {
    const as = shape(v);
    return as === "e" || as === "z" || g.spin && i === 1 ? []
      : v.p === undefined ? [v.n ? v.x! : val(v)]
      : "ix" in v.p ? [v.p.ix] : v.p.pk === "tab" ? [] : [`&${v.p.r}`];
  })].join(", ")})`;
}

// What a function is made anew for: an Env and H itself are no argument (e,
// z), a pointer goes as what it is, a 64-bit value may go by its low word.
function shape(v: Val): string {
  const p = v.p;
  return v.t.k === "env" ? "e" : p === undefined ? v.n ? "l" : "w"
    : p.pk === "heap" ? p.ix === "0u" ? "z" : "h" : p.pk === "own" ? "s"
    : p.pk === "ref" ? "r" : p.pk === "arr" && p.off === "0u" ? "a" + p.n
    : die("a pointer into a table or an array passed on");
}

function fun_of(u: Unit, name: string, vs: Val[]): Fun {
  const spin = name.startsWith("spin_");
  const key = name + "|" + vs.map((v, i) => spin && i === 1 ? "o" : shape(v))
    .join(" ");
  const hit = u.done.get(key);
  if (hit !== undefined) {
    return hit;
  }
  const d = u.fns.get(name) ?? die("a call to " + name
    + ", which the device does not hold");
  const more = [...u.done.keys()].filter((k) => k.startsWith(name + "|"))
    .length;
  const both = new Set<string>();
  for (;;) {
    try {
      const g = fn_emit(u, `c_${name}${more ? "_v" + more : ""}`, d, vs, spin,
        both);
      u.done.set(key, g);
      return g;
    } catch (e) {
      if (!(e instanceof Wide)) {
        throw e;
      }
    }
  }
}

// Stmt
// ====

function stmt(f: Fn, n: N): void {
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "CompoundStmt":
      return body(f, n);
    case "DeclStmt":
      return xs.forEach((x) => decl(f, x));
    case "NullStmt":
      return;
    case "BreakStmt":
      return emit(f, "break;");
    case "ContinueStmt":
      return emit(f, "continue;");
    case "ReturnStmt":
      return st_ret(f, xs[0]);
    case "IfStmt":
      return st_if(f, n);
    case "ForStmt":
      return st_loop(f, xs[0], xs[2], xs[3], xs[4]);
    case "WhileStmt":
      return st_loop(f, undefined, xs[0], undefined, xs[1]);
    case "DoStmt":
      return st_loop(f, undefined, undefined, undefined, xs[0], xs[1]);
    case "SwitchStmt":
      return st_switch(f, n);
  }
  st_expr(f, n);
}

// A block's statements, up to one that leaves it. Every local has a name of
// its own in its function, so a block needs no braces.
function body(f: Fn, n: N): void {
  for (const x of n.kind === "CompoundStmt" ? n.inner ?? [] : [n]) {
    if (leaves(f.out)) {
      return;
    }
    stmt(f, x);
  }
}

function leaves(xs: Stm[]): boolean {
  const s = xs[xs.length - 1];
  return s !== undefined && ("line" in s ? /^(break|continue|return)\b/.test(
    s.line) : "slot" in s ? s.wide.startsWith("return")
    : s.alt !== undefined && leaves(s.kids) && leaves(s.alt));
}

// An expression for its effects: no value kept.
function st_expr(f: Fn, n: N): void {
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "ParenExpr":
      return st_expr(f, xs[0]);
    case "ImplicitCastExpr":
    case "CStyleCastExpr":
      return st_expr(f, xs[0]);
    case "BinaryOperator":
      if (n.opcode === ",") {
        xs.forEach((x) => st_expr(f, x));
      } else if (n.opcode === "=") {
        ex_set(f, n, false);
      }
      return;
    case "CompoundAssignOperator":
      ex_set(f, n, false);
      return;
    case "UnaryOperator":
      if (n.opcode === "++" || n.opcode === "--") {
        ex_step(f, n);
      }
      return;
    case "ConditionalOperator":
      return choose(f, cond(ex(f, xs[0])), () => st_expr(f, xs[1]),
        () => st_expr(f, xs[2]));
    case "CallExpr": {
      const v = ex(f, n);
      if (v.s !== "" && !(callee(n) in INLINE)) {
        emit(f, `${v.n ? v.x : v.s};`);
      }
    }
  }
}

function choose(f: Fn, c: string, yes: () => void, no?: () => void): void {
  if (c === "true" || c === "false") {
    (c === "true" ? yes : no)?.();
  } else if (no === undefined) {
    nest(f, `if (${c}) {`, yes);
  } else {
    if_else(f, c, yes, no);
  }
}

// What a spin returns in C says whether the bang goes on: a lane goes on to
// its next poll (spent), so here a spin returns its results alone.
function st_ret(f: Fn, x?: N): void {
  if (f.spin !== undefined) {
    f.out.push({ get line() { return back(f.res).length > 0 ? "return o;"
      : "return;"; } });
    return;
  }
  if (x === undefined || f.ret.k === "void") {
    x && st_expr(f, x);
    return emit(f, "return;");
  }
  const v = conv_as(ex(f, x), f.ret);
  wide(f.ret) ? result(f, 0, "return ", v) : emit(f, `return ${val(v)};`);
}

// if (spin(e, o, ..) == 0) { return 0; } declares o as what the spin
// returns.
function st_if(f: Fn, n: N): void {
  const [c, yes, no] = n.inner!;
  const call = c.opcode === "==" ? c.inner![0] : c;
  if (call.kind !== "CallExpr" || !callee(call).startsWith("spin_")) {
    const x = c.opcode === "==" && fold(f.u, c.inner![1]) === 0n
      ? decl_of(c.inner![0]) : undefined;
    return choose(f, cond(ex(f, c)), () => body(f, yes), !n.hasElse
      ? undefined : () => {
        x !== undefined && f.some.add(x);
        body(f, no);
      });
  }
  const l = f.locals.get(decl_of(call.inner![2])!)!;
  const vs = ex_list(f, call.inner!.slice(1).map((x, i) => i === 1
    ? { kind: "IntegerLiteral", value: "0", type: { qualType: "int" } } : x));
  const g = fun_of(f.u, callee(call), vs);
  f.env ||= g.env;
  f.loops ||= g.loops;
  l.out = g.res.map((r, j) => {
    if (typeof r.from !== "number") {
      f.sets.has(`${l.id}:${j}`) || f.fixed.add(field(l.name, g.res, j));
      return r;
    }
    const is = conv(hold(f, vs[r.from]), U64);
    const name = `${l.name}_${j}`;
    if (!f.sets.has(`${l.id}:${j}`)) {
      return { ...r, low: is.n === true, is };
    }
    emit(f, `var ${name} = ${is.n ? is.x : is.s};`);
    return { ...r, low: is.n === true, is: is.n ? low_val(name)
      : { ...is, s: name } };
  });
  emit(f, `${back(g.res).length === 0 ? "" : `${f.sets.has(l.id) ? "var"
    : "let"} ${l.name} = `}${call_text(g, vs)};`);
}

// Does a loop's body go on to its next turn from inside, or leave it
// before its end?
function jumps(n: N, kind: string): number {
  return n.kind === kind ? 1 : ["ForStmt", "WhileStmt", "DoStmt"].includes(
    n.kind) || n.kind === "SwitchStmt" && kind === "BreakStmt" ? 0
    : (n.inner ?? []).reduce((a, x) => a + jumps(x, kind), 0);
}

// for, while and do: turns counted by a constant (FUEL), the poll, the test,
// the body, the step. A body that always leaves is no loop: a switch gives its
// breaks something to leave.
function st_loop(f: Fn, init: N | undefined, c: N | undefined,
  step: N | undefined, b: N, until?: N): void {
  if (init?.kind !== undefined) {
    stmt(f, init);
  }
  const test = c?.kind === undefined ? 1n : fold(f.u, c);
  const more = until === undefined ? 1n : fold(f.u, until);
  const again = jumps(b, "ContinueStmt") > 0;
  if (test === 0n) {
    return;
  }
  if (!again && test !== null && (more === 0n || !falls([b]))) {
    const at = f.out;
    const s = nest(f, "default: {", () => body(f, b));
    if (leaves(s.kids) && "line" in s.kids[s.kids.length - 1]
      && (s.kids[s.kids.length - 1] as { line: string }).line === "break;") {
      s.kids.pop();
    }
    at.pop();
    at.push(...breaks(s.kids) ? [{ open: "switch 0u {", kids: [s] }] : s.kids);
    return;
  }
  const k = name_new(f, "k");
  const next = (): void => {
    if (step?.kind !== undefined) {
      st_expr(f, step);
    }
    if (more === null) {
      nest(f, `if (${not(cond(ex(f, until!)))}) {`, () => emit(f, "break;"));
    }
  };
  f.env = true;
  f.loops = false;
  nest(f, `for (var ${k} = 0u; ${k} < ${FUEL}u; ${k}++) {`, () => {
    const ask = nest(f, "", () => emit(f, "break;"));
    if (again && (step?.kind !== undefined || more === null)) {
      nest(f, `if (${k} != 0u) {`, next);
    }
    if (test === null) {
      choose(f, not(cond(ex(f, c!))), () => emit(f, "break;"));
    }
    body(f, b);
    if (!again && !leaves(f.out)) {
      next();
    }
    ask.open = f.loops ? `if ((${k} & 15u) == 15u && spent(${k}, e.x, 4u)) {`
      : `if ((${k} & 63u) == 63u && spent(${k}, e.x, 1u)) {`;
  });
  f.loops = true;
}

// Does a statement of these leave a switch around them?
function breaks(xs: Stm[]): boolean {
  return xs.some((s) => "line" in s ? s.line === "break;" : "open" in s
    && !/^(for|switch)\b/.test(s.open) && (breaks(s.kids)
    || s.alt !== undefined && breaks(s.alt)));
}

// A switch: labels grouped, and a group that can fall through runs the
// next group's statements after its own, as C falls into them.
function st_switch(f: Fn, n: N): void {
  const [c, b] = n.inner!;
  const sel = ex(f, c);
  const t = sel.t.k === "int" && sel.t.w < 64 ? sel.t
    : die("a switch on a " + sel.t.k);
  const groups: { labels: string[]; body: N[] }[] = [];
  for (let s of b.inner ?? []) {
    while (s.kind === "CaseStmt" || s.kind === "DefaultStmt") {
      if (groups.length === 0 || groups[groups.length - 1].body.length > 0) {
        groups.push({ labels: [], body: [] });
      }
      groups[groups.length - 1].labels.push(s.kind === "DefaultStmt"
        ? "default" : lit(t, fold(f.u, s.inner![0])
        ?? die("a case that does not fold")).s);
      s = s.inner![s.inner!.length - 1];
    }
    (groups[groups.length - 1] ?? die("a statement before a switch's first "
      + "case")).body.push(s);
  }
  nest(f, `switch (${val(sel)}) {`, () => {
    groups.forEach((g, i) => nest(f, `case ${g.labels.join(", ")}: {`, () => {
      for (let j = i; j < groups.length && !leaves(f.out); j += 1) {
        body(f, { kind: "CompoundStmt", inner: groups[j].body });
      }
    }));
    if (!groups.some((g) => g.labels.includes("default"))) {
      nest(f, "default: {", () => {});
    }
  });
}

// Can control run past the last statement?
function falls(xs: N[]): boolean {
  const last = xs.filter((x) => x.kind !== "NullStmt").pop();
  switch (last?.kind) {
    case "BreakStmt":
    case "ContinueStmt":
    case "ReturnStmt":
      return false;
    case "CompoundStmt":
      return falls(last.inner ?? []);
    case "IfStmt":
      return !last.hasElse || falls([last.inner![1]])
        || falls([last.inner![2]]);
  }
  return true;
}

// Decl
// ====

// A local that is never set again is a let, or the text it was given when
// that is a name or a literal already. The array a spin's results come in
// is declared by its call.
function decl(f: Fn, d: N): void {
  if (d.kind !== "VarDecl" || d.storageClass === "static") {
    return die("a local declaration it does not know in " + f.name);
  }
  const t = ty_of(f.u, d.type);
  const set = f.sets.has(d.id);
  const init = d.init !== undefined ? d.inner![0] : undefined;
  const v = init === undefined || init.kind === "InitListExpr" ? undefined
    : conv_as(ex(f, init), t);
  const name = name_new(f, d.name);
  const l: Local = { name, t, id: d.id };
  f.locals.set(d.id, l);
  if (t.k === "ptr") {
    const p = v?.p ?? die("a pointer from a non-pointer");
    l.p = set && "ix" in p ? { pk: p.pk, ix: name } : hold(f, v!).p;
    return set ? emit(f, `var ${name} = ${(p as { ix: string }).ix};`)
      : undefined;
  }
  if (t.k === "arr") {
    return f.outs.has(d.id) ? undefined : emit(f, `var ${name}: ${ty_wgsl(t)
      }${init === undefined ? "" : ` = ${init_list(f, t, init)}`};`);
  }
  if (v === undefined) {
    return emit(f, `var ${name}: ${ty_wgsl(t)};`);
  }
  l.n = v.n && !(set && f.wide.has(d.id));
  const s = l.n ? v.x! : val(v);
  if (!set && (f.fixed.has(s) || lit_val(v) !== null)) {
    l.name = s;
    return;
  }
  if (!set) {
    f.fixed.add(name);
  }
  emit(f, `${set ? "var" : "let"} ${name}: ${ty_wgsl(t, l.n)} = ${s};`);
}

function init_list(f: Fn, t: Ty & { k: "arr" }, n: N): string {
  const vs = ex_list(f, n.inner ?? []);
  return `${ty_wgsl(t)}(${[...Array(t.n).keys()].map((i) => i < vs.length
    ? val(conv_as(vs[i], t.of)) : zero(t.of)).join(", ")})`;
}

// Emit
// ====

// The locals a function sets after they are declared, or whose address it
// takes, and the arrays its spins' results come in.
function sets_of(n: N, sets: Set<string>, outs: Set<string>): void {
  const root = (x: N): string | undefined => x.kind === "ArraySubscriptExpr"
    && x.inner![0].castKind === "ArrayToPointerDecay" ? root(x.inner![0])
    : decl_of(x);
  if (n.kind === "CompoundAssignOperator" || n.kind === "BinaryOperator"
    && n.opcode === "=" || n.kind === "UnaryOperator" && ["&", "++", "--"]
    .includes(n.opcode)) {
    const id = root(n.inner![0]);
    id !== undefined && sets.add(id).add(`${id}:${n.inner![0].inner?.[1]
      ?.value}`);
  }
  if (n.kind === "CallExpr" && callee(n).startsWith("spin_")) {
    outs.add(decl_of(n.inner![2])!);
  }
  n.inner?.forEach((x) => sets_of(x, sets, outs));
}

// How many results a spin gives: one past the last it sets.
function slots_of(n: N, o: string): number {
  const [a, i] = n.kind === "ArraySubscriptExpr" ? n.inner! : [];
  return Math.max(a !== undefined && decl_of(a) === o
    ? Number(i.value ?? i.inner?.[0]?.value) + 1 : 0,
    ...(n.inner ?? []).map((x) => slots_of(x, o)));
}

function fn_emit(u: Unit, name: string, d: N, vs: Val[], spin: boolean,
  both: Set<string>): Fun {
  const ft: string = d.type.qualType;
  const ret = ty_str(u, ft.slice(0, ft.indexOf("(")).trim());
  const ps = d.inner!.filter((x) => x.kind === "ParmVarDecl");
  const b = d.inner!.find((x) => x.kind === "CompoundStmt")!;
  const o: string | undefined = spin ? ps[1].id : undefined;
  const f: Fn = { u, out: [], locals: new Map(), names: new Map(), tmp: 0, ret,
    name, sets: new Set(), outs: new Set(), fixed: new Set(), wide: both,
    res: Array.from(Array(spin ? slots_of(b, o!) : 1), () => ({ low: true })),
    spin: o, env: false, loops: false, given: new Map(), some: new Set() };
  sets_of(b, f.sets, f.outs);
  const params = ps.flatMap((p, i) => fn_param(f, p, vs[i], i));
  body(f, b);
  if (!spin) {
    f.res[0].from = null;
  }
  const rs = back(f.res);
  const type = !spin ? ret.k === "void" ? "" : ty_wgsl(ret, f.res[0].low
    && wide(ret)) : rs.length < 2 ? rs.map((r) => ty_wgsl(U64, r.low)).join("")
    : "O" + name.slice(1);
  if (type !== "" && !leaves(f.out)) {
    emit(f, `return ${spin ? "o" : type + "()"};`);
  }
  if (f.env) {
    params.unshift("e: vec2<u32>");
  }
  const fields = f.res.flatMap((r, j) => rs.includes(r) ? [`r${j}: ${
    ty_wgsl(U64, r.low)}`] : []);
  return { name, spin, env: f.env, loops: f.loops, res: f.res, text: `${spin && rs.length > 1
    ? `struct ${type} { ${fields.join(", ")} }\n` : ""}fn ${name}(${
    params.join(", ")})${type === "" ? "" : " -> " + type} {\n${spin
    && type !== "" ? `  var o: ${type};\n` : ""}${render(f, f.out, "  ")
    .join("\n")}\n}\n` };
}

// A parameter in WGSL, by the shape of what it is given; one that is set is
// copied into a variable.
function fn_param(f: Fn, p: N, v: Val, i: number): string[] {
  if (p.id === f.spin) {
    f.locals.set(p.id, { name: "o", t: VOID, id: p.id });
    return [];
  }
  const t = ty_of(f.u, p.type);
  const name = name_new(f, p.name ?? "p");
  const as = shape(v);
  const l: Local = { name, t, id: p.id, n: as === "l" };
  f.locals.set(p.id, l);
  if (as === "e") {
    return [];
  }
  if (as === "z") {
    l.p = v.p;
    return [];
  }
  if (v.p !== undefined && "r" in v.p) {
    const el = ty_wgsl((t as { to: Ty }).to);
    l.p = { ...v.p, r: `(*${name})` };
    return [`${name}: ptr<function, ${v.p.pk === "arr" ? `array<${el}, ${
      v.p.n}>` : el}>`];
  }
  if (v.p !== undefined && "ix" in v.p) {
    l.p = { pk: v.p.pk, ix: name };
  }
  if (!f.sets.has(p.id)) {
    f.fixed.add(name);
    v.p === undefined && f.given.set(name, i);
    return [`${name}: ${ty_wgsl(t, l.n)}`];
  }
  const given = `${name}_a: ${ty_wgsl(t, l.n)}`;
  const up = l.n && f.wide.has(p.id);
  l.n &&= !up;
  emit(f, `var ${name} = ${up ? `vec2<u32>(${name}_a, 0u)` : name + "_a"};`);
  return [given];
}

// Helpers
// =======

// What the translated C calls beyond WGSL's builtins: the words of the three
// buffers, the functions of HAND, 64-bit arithmetic, and libm's answers where
// WGSL's builtins give none (pow of a negative base, atan2 at the origin).
//
// A block of the host's (from LOW on) is never freed: what the host laid for
// the bang is counted, so that it knows if any is left.
// Free lists: a lane has one for each of the eight small classes; one that
// holds 256 words is full, as a larger block is alone. What it frees is its
// own to take again until its next dispatch, which begins by giving the full
// ones to their class's stack. A class has two stacks, one popped and one
// pushed, which the plan swaps: what is popped was written in an earlier
// dispatch.
//
// Nothing orders one lane's plain read of a shared node before another's
// use of its memory but a dispatch's end. So the last owner takes a node back
// at once only if it made the cell itself since the group's last barrier
// (the cell's high word in M); else the cell goes on the lane's late list,
// through the cell's words in M, which no reader looks at. When no task runs,
// before the first and after the last, none reads: it is calm.
const HELPERS = (atomics: boolean) => String.raw`
var<private> low: u32;
var<private> marks: u32;
var<private> calm: bool;

fn ld_P(i: u32) -> vec2<u32> {
  return vec2<u32>(P[i], P[i + 1u]);
}

fn st_P(i: u32, v: vec2<u32>) {
  P[i] = v.x;
  P[i + 1u] = v.y;
}

fn ld_S(i: u32) -> vec2<u32> {
  return vec2<u32>(S[i], S[i + 1u]);
}

fn st_S(i: u32, v: vec2<u32>) {
  S[i] = v.x;
  S[i + 1u] = v.y;
}

// a word of a U32 array
fn word(i: u32) -> u32 {
  return ${atomics ? "atomicLoad(&M[i])" : "P[i]"};
}

fn put(i: u32, v: u32) {
  ${atomics ? "atomicStore(&M[marked(i)], v)" : "P[marked(i)] = v"};
}

// The 4 KB of a word that a lane stores has its mark, at the end of M, where
// P has the free lists' stacks: the host knows what of its own copy is old.
fn marked(i: u32) -> u32 {
  atomicStore(&M[marks + (i >> 10u)], 1u);
  return i;
}
${atomics ? `
// Two words of a block, whichever of the two its kind keeps them in: the
// functions that copy one whole do not ask.
fn st_PM(i: u32, v: vec2<u32>) {
  st_P(i, v);
  atomicStore(&M[i], v.x);
  atomicStore(&M[i + 1u], v.y);
}

fn mv(i: u32, j: u32) {
  st_P(i, ld_P(j));
  atomicStore(&M[i], word(j));
  atomicStore(&M[i + 1u], word(j + 1u));
}
` : ""}
fn err_post(code: u32) {
  if (atomicLoad(&E[0]) == 0u) {
    atomicStore(&E[0], code);
  }
}

fn spent(k: u32, me: u32, n: u32) -> bool {
  if (k == ${FUEL - 1}u || atomicAdd(&M[STAT + me], n) >= ${FUEL - 1}u) {
    err_post(10u);
  }
  return atomicLoad(&E[0]) != 0u;
}

fn atomicCAS(i: u32, x: u32, v: u32) -> u32 {
  for (var k = 0u; k < ${FUEL}u; k++) {
    let r = atomicCompareExchangeWeak(&M[i], x, v);
    if (r.exchanged || r.old_value != x) {
      return r.old_value;
    }
  }
  err_post(10u);
  return ~x;
}

fn stk_full(i: u32) -> bool {
  return i >= arrayLength(&S);
}

fn lane_out(e: vec2<u32>, t: vec2<u32>) {
  st_S(2u * e.x + 17u * LANES, t);
}

fn term_triv(t: vec2<u32>) -> bool {
  return (t.y & 0x7E000000u) == 0u || t.x < HEAP / 2u
    || all(t == vec2<u32>(0xFFFFFFFFu));
}

fn term_peek(t: vec2<u32>) -> u32 {
  if (t.y < 0x80000000u) {
    return t.x;
  }
  let c = ld_P(2u * t.x);
  return (c.x >> 24u) | (c.y << 8u);
}

// The place in P of a class's stack s: the small ones hold lists of two
// pages, the others blocks.
fn bank_at(c: u32, s: u32) -> u32 {
  let cap = atomicLoad(&M[CAP]);
  let half = (cap + 1u) / 2u;
  let at = HEAP + cap * ${2 * PAGE}u;
  if (c < 8u) {
    return at + (2u * c + s) * half;
  }
  return at + 16u * half + 2u * (cap - (cap >> (c - 8u)))
    + s * (cap >> (c - 7u));
}

fn bank_push(c: u32, h: u32) {
  let s = ((atomicLoad(&M[SIDES]) >> c) & 1u) ^ 1u;
  P[bank_at(c, s) + atomicAdd(&M[BANK + 2u * c + s], 1u)] = h;
}

fn bank_pop(c: u32) -> u32 {
  let s = (atomicLoad(&M[SIDES]) >> c) & 1u;
  let n = BANK + 2u * c + s;
  if (atomicLoad(&M[n]) == 0u) {
    return 0u;
  }
  let t = atomicSub(&M[n], 1u);
  if (bitcast<i32>(t) > 0i) {
    return P[bank_at(c, s) + t - 1u];
  }
  atomicAdd(&M[n], 1u);
  return 0u;
}

fn full_put(e: vec2<u32>, c: u32, h: u32) {
  P[2u * h + 1u] = S[e.x + (20u + c) * LANES];
  S[e.x + (20u + c) * LANES] = h;
  S[e.x + 19u * LANES] = S[e.x + 19u * LANES] | (1u << c);
}

fn full_take(e: vec2<u32>, c: u32) -> u32 {
  let h = S[e.x + (20u + c) * LANES];
  if (h != 0u) {
    let next = P[2u * h + 1u];
    S[e.x + (20u + c) * LANES] = next;
    if (next == 0u) {
      S[e.x + 19u * LANES] = S[e.x + 19u * LANES] & ~(1u << c);
    }
  }
  return h;
}

fn heap_miss(e: vec2<u32>, c: u32) -> u32 {
  var h = full_take(e, c);
  if (h == 0u) {
    h = bank_pop(c);
  }
  var n = 256u >> min(c, 8u);
  if (h == 0u) {
    let pages = 1u << (max(c, 7u) - 7u);
    h = HEAP / 2u + atomicAdd(&M[BUMP], pages) * ${PAGE}u;
    if (h + pages * ${PAGE}u > low) {
      err_post(3u);
      return HEAP / 2u;
    }
    n = ${PAGE}u >> min(c, 7u);
    for (var i = 1u; i < ${PAGE + 1}u; i++) {
      if (i > n) {
        break;
      }
      P[2u * (h + ((i - 1u) << c))] = select(0u, h + (i << c), i < n);
    }
  }
  if (c < 8u) {
    S[e.x + c * LANES] = P[2u * h];
    S[e.x + (c + 8u) * LANES] = n - 1u;
  }
  return h;
}

fn heap_alloc(e: vec2<u32>, c: u32) -> u32 {
  if (c < 8u) {
    let h = S[e.x + c * LANES];
    if (h != 0u) {
      S[e.x + c * LANES] = P[2u * h];
      S[e.x + (c + 8u) * LANES] = S[e.x + (c + 8u) * LANES] - 1u;
      return h;
    }
  }
  return heap_miss(e, c);
}

fn heap_free(e: vec2<u32>, c: u32, h: u32) {
  if (h >= low) {
    if (h < atomicLoad(&M[HIGH])) {
      atomicAdd(&M[GONE], 1u);
    }
    return;
  }
  if (c >= 8u) {
    full_put(e, c, h);
    return;
  }
  var next = S[e.x + c * LANES];
  var n = S[e.x + (c + 8u) * LANES];
  if (n == 256u >> c) {
    full_put(e, c, next);
    next = 0u;
    n = 0u;
  }
  P[2u * h] = next;
  S[e.x + c * LANES] = h;
  S[e.x + (c + 8u) * LANES] = n + 1u;
}

fn rfc_wrap(e: vec2<u32>, t: vec2<u32>, n: u32) -> vec2<u32> {
  let tag = (t.y >> 24u) & 127u;
  if (tag == 3u || tag == 5u) {
    err_post(6u);
    return t;
  }
  let r = heap_alloc(e, 0u);
  st_P(2u * r, vec2<u32>(t.x << 24u, t.x >> 8u));
  atomicStore(&M[2u * r], n);
  atomicStore(&M[2u * r + 1u], e.y);
  return vec2<u32>(r, t.y | 0x80000000u);
}

fn rfc_last(e: vec2<u32>, t: vec2<u32>) -> vec2<u32> {
  let r = 2u * t.x;
  if (!calm && atomicLoad(&M[r + 1u]) != e.y) {
    atomicStore(&M[r], S[e.x + 16u * LANES]);
    atomicStore(&M[r + 1u], t.y);
    atomicStore(&M[LATE], 1u);
    S[e.x + 16u * LANES] = t.x;
    return vec2<u32>();
  }
  let loc = term_peek(t);
  heap_free(e, 0u, t.x);
  return vec2<u32>(loc, t.y & 0x7FFFFFFFu);
}

// What a lane does first: it gives its full lists, and drops the shared
// nodes it was the last to own.
fn late(e: vec2<u32>) {
  for (var k = 0u; k < ${FUEL}u; k++) {
    let full = S[e.x + 19u * LANES];
    if (full == 0u || ((k & 63u) == 63u && spent(k, e.x, 1u))) {
      break;
    }
    let c = countTrailingZeros(full);
    bank_push(c, full_take(e, c));
  }
  var r = S[e.x + 16u * LANES];
  S[e.x + 16u * LANES] = 0u;
  for (var k = 0u; k < ${FUEL}u; k++) {
    if (r == 0u || ((k & 63u) == 63u && spent(k, e.x, 1u))) {
      break;
    }
    let next = atomicLoad(&M[2u * r]);
    let t = vec2<u32>(r, atomicLoad(&M[2u * r + 1u]));
    let loc = term_peek(t);
    heap_free(e, 0u, r);
    c_term_drop(e, vec2<u32>(loc, t.y & 0x7FFFFFFFu));
    r = next;
  }
}

// A task's join count is an atomic's; the word over it is the mark of the
// group and round that forked it (one).
fn task_open(at: u32, n: u32) {
  atomicStore(&M[2u * at], n);
}

// a float WGSL has no constant for
fn f32_bits(x: u32) -> f32 {
  return bitcast<f32>(x);
}

fn f32_u32(x: f32) -> u32 {
  return select(0u, u32(x), x < 4294967296.0);
}

fn i2l(x: i32) -> vec2<u32> {
  return vec2<u32>(bitcast<u32>(x), select(0u, 0xFFFFFFFFu, x < 0i));
}

fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let lo = a.x + b.x;
  return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

// An f32 from a u64 (F32.from_nat): its top 32 bits, the last one set for
// what lies under them, so the one rounding is the conversion's.
fn u64_f32(a: vec2<u32>) -> f32 {
  let n = 32u - countLeadingZeros(a.y);
  let m = u64_shr(a, n);
  let r = select(0u, 1u, any(u64_shl(m, n) != a));
  return ldexp(f32(m.x | r), i32(n));
}

fn mul_hi(a: u32, b: u32) -> u32 {
  let a0 = a & 0xFFFFu;
  let a1 = a >> 16u;
  let b0 = b & 0xFFFFu;
  let b1 = b >> 16u;
  let p01 = a0 * b1;
  let p10 = a1 * b0;
  let mid = ((a0 * b0) >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
  return a1 * b1 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
}

fn u64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return vec2<u32>(a.x * b.x, mul_hi(a.x, b.x) + a.x * b.y + a.y * b.x);
}

fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
  let s = n & 63u;
  if (s == 0u) {
    return a;
  }
  if (s >= 32u) {
    return vec2<u32>(0u, a.x << (s - 32u));
  }
  return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
  let s = n & 63u;
  if (s == 0u) {
    return a;
  }
  if (s >= 32u) {
    return vec2<u32>(a.y >> (s - 32u), 0u);
  }
  return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

fn i64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
  let s = n & 63u;
  let hi = bitcast<i32>(a.y);
  if (s == 0u) {
    return a;
  }
  if (s >= 32u) {
    return vec2<u32>(bitcast<u32>(hi >> (s - 32u)), bitcast<u32>(hi >> 31u));
  }
  return vec2<u32>((a.x >> s) | (a.y << (32u - s)), bitcast<u32>(hi >> s));
}

fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  return a.y < b.y || (a.y == b.y && a.x < b.x);
}

fn i64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
  let x = bitcast<i32>(a.y);
  let y = bitcast<i32>(b.y);
  return x < y || (x == y && a.x < b.x);
}

// u32 division through i32's, exact for every u32 (a / 0 is a, a % 0 is 0,
// as WGSL has them): Metal's own took a dividend near 2^32 through an f32.
fn u32_div(a: u32, b: u32) -> u32 {
  let d = select(b, 1u, b == 0u);
  let q = u32(i32(a >> 1u) / i32(d & 0x7FFFFFFFu)) << 1u;
  return select(q + select(0u, 1u, a - q * d >= d), select(0u, 1u, a >= d),
    d >= 0x80000000u);
}

fn u32_rem(a: u32, b: u32) -> u32 {
  return select(a - u32_div(a, b) * b, 0u, b == 0u);
}

// Long division: q and r of a / b, a word pair when both fit one word.
fn u64_divmod(a: vec2<u32>, b: vec2<u32>) -> array<vec2<u32>, 2> {
  if ((a.y | b.y) == 0u) {
    return array<vec2<u32>, 2>(vec2<u32>(u32_div(a.x, b.x), 0u),
      vec2<u32>(u32_rem(a.x, b.x), 0u));
  }
  var q = vec2<u32>(0u);
  var r = vec2<u32>(0u);
  for (var i = 63i; i >= 0i; i -= 1i) {
    r = u64_shl(r, 1u) | vec2<u32>(u64_shr(a, u32(i)).x & 1u, 0u);
    if (!u64_lt(r, b)) {
      r = u64_sub(r, b);
      q = q | u64_shl(vec2<u32>(1u, 0u), u32(i));
    }
  }
  return array<vec2<u32>, 2>(q, r);
}

fn u64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return u64_divmod(a, b)[0];
}

fn u64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  return u64_divmod(a, b)[1];
}

fn i64_abs(a: vec2<u32>) -> vec2<u32> {
  return select(a, u64_sub(vec2<u32>(0u), a), bitcast<i32>(a.y) < 0i);
}

fn i64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let q = u64_div(i64_abs(a), i64_abs(b));
  return select(q, u64_sub(vec2<u32>(0u), q), ((a.y ^ b.y) >> 31u) != 0u);
}

fn i64_rem(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
  let r = u64_rem(i64_abs(a), i64_abs(b));
  return select(r, u64_sub(vec2<u32>(0u), r), (a.y >> 31u) != 0u);
}

fn log10_(x: f32) -> f32 {
  return log2(x) * 0.30102999566398120;
}

fn fmod_(x: f32, y: f32) -> f32 {
  return x - y * trunc(x / y);
}

fn atan2_(y: f32, x: f32) -> f32 {
  let pi = select(0.0, 3.14159265358979, (bitcast<u32>(x) >> 31u) != 0u);
  let s = bitcast<f32>((bitcast<u32>(pi) & 0x7FFFFFFFu)
    | (bitcast<u32>(y) & 0x80000000u));
  return select(atan2(y, x), s, y == 0.0 && x == x);
}

fn pow_(x: f32, y: f32) -> f32 {
  if (y == 0.0) {
    return 1.0;
  }
  if (x >= 0.0 || x != x) {
    return pow(x, y);
  }
  let odd = trunc(y) == y && fmod_(y, 2.0) != 0.0;
  let m = pow(-x, y);
  return select(select(f32_bits(0x7FC00000u), m, trunc(y) == y), -m,
    odd);
}
`;

// Rounds
// ======

// A round is a dispatch of the plan and one of the waves, 128 groups of 128
// lanes. A narrow one is one group's, a wide one deals a task a group in
// turn. A group grows its tasks a wave at a time, a barrier between two,
// until it has one for each lane or none that forks, then runs them whole and
// joins what they leave. Only a dispatch's end orders one group's writes
// before another's reads: a parent whose last kid ran waits for the barrier
// alone if every kid ran in this group and round (its mark), else for the
// next round. A task that cannot fork (its top bit) waits for a group's
// worth of its like, or for the wave that runs all; in a narrow round, for
// the next one, which deals it a group.
const CAP = 1008;

const KERNELS = (fid: number) => String.raw`
var<workgroup> Lq: array<vec2<u32>, ${2 * CAP}>;
var<workgroup> Lt: array<atomic<u32>, 2>;
var<workgroup> Lf: array<atomic<u32>, 2>;
var<workgroup> Ln: vec2<u32>;

@compute @workgroup_size(1)
fn plan() {
  var n = atomicLoad(&M[QUEUED]);
  let done = atomicLoad(&M[DONE]) != 0u;
  let first = vec2<u32>(atomicLoad(&M[FIRST]), atomicLoad(&M[FIRST + 1u]));
  if (atomicLoad(&M[STOP]) != 0u) {
    return;
  }
  if (n == 0u && first.y != 0u) {
    st_S(queue(atomicLoad(&M[SIDE]) ^ 1u, 0u), first);
    atomicStore(&M[FIRST + 1u], 0u);
    n = 1u;
  }
  if (n == 0u || done || atomicLoad(&E[0]) != 0u) {
    if (!done) {
      err_post(11u);
    }
    atomicStore(&M[STOP], 1u);
    atomicStore(&M[TASKS], 0u);
    return;
  }
  var sides = 0u;
  for (var c = 0u; c < 32u; c++) {
    let b = BANK + 2u * c;
    sides |= select(0u, 1u, atomicLoad(&M[b + 1u]) > atomicLoad(&M[b])) << c;
  }
  atomicStore(&M[SIDES], sides);
  atomicStore(&M[WIDE], select(0u, 1u, n >= ${GROUP}u
    || atomicLoad(&M[HELD]) == n));
  atomicStore(&M[HELD], 0u);
  atomicStore(&M[LATE], 0u);
  atomicStore(&M[QUEUED], 0u);
  atomicStore(&M[TASKS], n);
  atomicStore(&M[SIDE], atomicLoad(&M[SIDE]) ^ 1u);
  atomicAdd(&M[ROUND], 1u);
}

fn queue(side: u32, i: u32) -> u32 {
  return QUEUE + side * SIDE_LEN + 2u * i;
}

fn waits(t: vec2<u32>) -> bool {
  return t.y >= 0x80000000u;
}

fn gpush(t: vec2<u32>) {
  let at = atomicAdd(&M[QUEUED], 1u);
  if (at >= ${QCAP}u) {
    err_post(1u);
    return;
  }
  if (waits(t)) {
    atomicAdd(&M[HELD], 1u);
  }
  st_S(queue(atomicLoad(&M[SIDE]) ^ 1u, at), t);
}

fn lpush(q: u32, t: vec2<u32>) {
  let at = atomicAdd(&Lt[q], 1u);
  if (at >= ${CAP}u) {
    gpush(t);
    return;
  }
  Lq[q * ${CAP}u + at] = t;
  if (!waits(t)) {
    atomicAdd(&Lf[q], 1u);
  }
}

// What the host has to say of its share of the lanes' heap, before the bang's
// task: a cell has one more owner (a PAK), or it let go of a block, which
// waits as a task that cannot fork does, or of an Image, whose cell, if it
// has one, is told by the bit under that one. While its group grows an Image
// gives way to its parts.
fn shed(e: vec2<u32>, t: vec2<u32>, grow: bool, q: u32) {
  if (((t.y >> 24u) & 63u) == 1u) {
    atomicAdd(&M[2u * t.x], 1u);
    return;
  }
  var x = vec2<u32>(t.x, (t.y & 0x3FFFFFFFu) | ((t.y & 0x40000000u) << 1u));
  if (!grow || waits(t)) {
    c_term_drop(e, x);
    return;
  }
  if (x.y >= 0x80000000u) {
    if ((atomicSub(&M[2u * x.x], 1u) & 0xFFFFFFu) != 1u) {
      return;
    }
    x = rfc_last(e, x);
  }
  for (var j = 0u; j < 4u; j++) {
    let k = ld_P(2u * (x.x + j));
    if (!term_triv(k)) {
      lpush(q, vec2<u32>(k.x, (k.y & 0x7FFFFFFFu) | ((k.y >> 31u) << 30u)));
    }
  }
  heap_free(e, 2u, x.x);
}

fn one(e: vec2<u32>, t: vec2<u32>, seq: u32, home: u32, grow: bool,
  narrow: bool, q: u32) {
  if (((t.y >> 24u) & 63u) != 5u) {
    shed(e, t, grow, q);
    return;
  }
  atomicStore(&M[STAT + e.x], 0u);
  c_work_loop(e, STAK + 2u * e.x, vec2<u32>(t.x, t.y & 0x7FFFFFFFu), seq);
  let r = ld_S(2u * e.x + 17u * LANES);
  if (all(r == vec2<u32>())) {
    return;
  }
  lane_out(e, vec2<u32>());
  let ar = TAB[${fid}u + ((r.y >> 8u) & 65535u) * 4u];
  let join = 2u * (r.x + ar + 1u);
  if (atomicLoad(&M[join]) == 0u) {
    if (narrow || atomicLoad(&M[join + 1u]) == home) {
      lpush(q, r);
    } else {
      gpush(r);
    }
    return;
  }
  atomicStore(&M[join + 1u], home);
  for (var j = 0u; j < 256u; j++) {
    if (j >= ar) {
      break;
    }
    let k = ld_P(2u * (r.x + j));
    if (((k.y >> 24u) & 127u) == 5u) {
      let held = TAB[${fid + 3}u + ((k.y >> 8u) & 65535u) * 4u];
      let kid = vec2<u32>(k.x, k.y | (held << 31u));
      st_P(2u * (r.x + j), vec2<u32>(0xFFFFFFFFu));
      if (select(grow, held == 0u, narrow)) {
        lpush(q, kid);
      } else {
        gpush(kid);
      }
    }
  }
}

@compute @workgroup_size(${GROUP})
fn waves(@builtin(workgroup_id) w: vec3<u32>,
  @builtin(local_invocation_index) lane: u32) {
  let round = atomicLoad(&M[ROUND]);
  let me = w.x * ${GROUP}u + lane;
  low = atomicLoad(&M[LOW]);
  marks = arrayLength(&M) - (arrayLength(&M) >> 10u) - 1u;
  calm = atomicLoad(&M[FIRST + 1u]) != 0u || atomicLoad(&M[STOP]) != 0u;
  atomicStore(&M[STAT + me], 0u);
  late(vec2<u32>(me, (round << 8u) | 255u));
  if (lane == 0u) {
    Ln = vec2<u32>(atomicLoad(&M[TASKS]), atomicLoad(&M[WIDE]));
  }
  let n = workgroupUniformLoad(&Ln);
  let narrow = n.y == 0u;
  let home = ((round << 7u) | w.x) + 1u;
  if (!narrow || w.x == 0u) {
    for (var k = 0u; k < ${QCAP / LANES}u; k++) {
      let i = lane + ${GROUP}u * k;
      let j = select(w.x + ${LANES / GROUP}u * i, i, narrow);
      if (j >= n.x) {
        break;
      }
      let t = ld_S(queue(atomicLoad(&M[SIDE]), j));
      if (i >= ${CAP}u) {
        gpush(t);
        continue;
      }
      Lq[i] = t;
      atomicAdd(&Lt[0u], 1u);
      if (!waits(t)) {
        atomicAdd(&Lf[0u], 1u);
      }
    }
  }
  var grow = true;
  for (var wave = 0u; wave < 256u; wave++) {
    let p = wave & 1u;
    storageBarrier();
    let m = min(workgroupUniformLoad(&Lt[p]), ${CAP}u);
    let forks = workgroupUniformLoad(&Lf[p]);
    if (m == 0u) {
      break;
    }
    if (lane == 0u) {
      atomicStore(&Lt[p], 0u);
      atomicStore(&Lf[p], 0u);
    }
    let run = grow && (forks == 0u || forks >= ${GROUP}u);
    let hold = grow && !run && m - forks < ${GROUP}u;
    let flush = (run && narrow) || wave == 255u;
    let e = vec2<u32>(me, (round << 8u) | wave);
    let dead = atomicLoad(&E[0]) != 0u;
    for (var k = 0u; k < ${Math.ceil(CAP / GROUP)}u; k++) {
      let i = lane + ${GROUP}u * k;
      if (i >= m || dead) {
        break;
      }
      let t = Lq[p * ${CAP}u + i];
      if (flush) {
        gpush(t);
      } else if (hold && waits(t)) {
        lpush(p ^ 1u, t);
      } else {
        one(e, t, select(0u, 1u, run), home, grow && !run, narrow, p ^ 1u);
      }
    }
    if (flush) {
      break;
    }
    grow = grow && !run;
  }
}
`;

// Lane
// ====

// The shader of a program's `!`, one text; TAB's words; and its layout, by
// name, which the host builds its buffers and its first task from.
export type Lane = { text: string; tab: number[];
  layout: Record<string, unknown> };

export function lane(c: string, dir: string, cc: string): Lane {
  const atomics = /\ba32_\w+\(blk_ptr\(/.test(c);
  const u = unit_new(ast_of(c, dir, cc), atomics);
  const num = (k: string) => Number(new RegExp(`^#define ${k} (\\d+)$`, "m")
    .exec(c)?.[1] ?? die("the runtime has no " + k));
  const page = (n: number) => Math.ceil(n / PAGE) * PAGE;
  const stat = page(HEAD.ROOT / 2 + num("WL_RESW") + 96);
  const at = { ...HEAD, BANK: HEAD.ROOT + 2 * num("WL_RESW"),
    STAT: 2 * stat, STAT_LEN: 2 * num("STAT_LEN"),
    HEAP: 2 * (stat + page(Math.max(num("STAT_LEN"), LANES / 2))), LANES,
    QUEUE: OWN * LANES, SIDE_LEN: 2 * QCAP, STAK: OWN * LANES + 4 * QCAP };
  const val = (t: Ty, p?: Ptr): Val => ({ s: "", t, p });
  const env = val({ k: "env" });
  fun_of(u, "work_loop", [env, val(VOID, { pk: "own", ix: "sp" }), val(U64),
    val(U32)]);
  fun_of(u, "term_drop", [env, val(U64)]);
  const own = KERNELS(tab_of(u, "FID_T")) + HELPERS(atomics);
  const fns = new Map([...u.done.values()].map((g) => [g.name, g.text]));
  const live = new Set<string>();
  const reach = (s: string): void => (s.match(/\bc_\w+(?=\()/g) ?? [])
    .forEach((f) => {
      if (!live.has(f)) {
        live.add(f);
        reach(fns.get(f)!);
      }
    });
  reach(own.replace(/fn c_\w+/g, ""));
  const text = `${["read_write> M: array<atomic<u32>>",
    `read> TAB: array<u32, ${u.tab.length}>`, "read_write> P: array<u32>",
    "read_write> S: array<u32>", "read_write> E: array<atomic<u32>, 1>"].map((b, i) =>
    `@group(0) @binding(${i}) var<storage, ${b};\n`).join("")}${Object.entries(at).map(([k, v]) => `const ${k} = ${v}u;`).join("\n")}
${own}${[...live].map((f) => fns.get(f)).join("\n")}`;
  return { text, tab: u.tab, layout: { ...at, S: at.STAK, ROW, QCAP,
    PAGE: 2 * PAGE, BANK_PAGE: 10, BANK_END: 16, resw: num("WL_RESW"),
    atomics, kernels: [["plan", 1], ["waves", LANES / GROUP]], errors: ERRORS } };
}
