// Wgsl
// ====

// A page's `!` on WebGPU. WebGPU has no 64-bit integer, no fence between
// workgroups, no forward progress and no heap shared with the host
// (bendlang/bend#920), so this lane is not a port of bend_dev. The device C
// of the CUDA dialect goes through clang's typed AST into WGSL: a u64 is a
// vec2<u32>, the corpus one array<atomic<u32>>, a pointer an index into it.
// An atomic load skips the cache and made a round four times slower, so
// every store also goes to a plain mirror, P, where the u64 loads read.
// A round is one dispatch that runs each queued task on a lane and queues
// what it makes (a fork's kids, a parent its last kid joined) for the next,
// so no lane reads what another wrote in the same dispatch. A bang copies
// its arguments into a device arena, and its result back into the host's
// heap (GLUE).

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
  | { k: "int"; w: number; s: boolean }
  | { k: "f32" }
  | { k: "ptr"; to: Ty }
  | { k: "arr"; of: Ty; n: number }
  | { k: "rec"; name: string; union: boolean; fs: Fld[]; size: number;
      al: number };

type Fld = { name: string; t: Ty; off: number };

// Where a pointer points: into the corpus (a u32 index), at a WGSL
// variable or element (its reference), into a local array (its reference
// and an element offset), or into a table of TAB (its first word).
type Ptr =
  | { pk: "heap"; ix: string }
  | { pk: "ref"; r: string }
  | { pk: "arr"; r: string; off: string; n: number }
  | { pk: "tab"; at: number };

// A value: WGSL text in its type's representation, or a pointer. `b` marks
// a C int held as a WGSL bool (a comparison, a logical operator).
type Val = { s: string; t: Ty; b?: boolean; p?: Ptr };

// A place: a WGSL reference (a variable, a param's (*p), an element), the
// corpus at a u32 index, a table's word, or a union's member over its bits.
type Place =
  | { lk: "ref"; r: string; t: Ty }
  | { lk: "heap"; ix: string; t: Ty }
  | { lk: "tab"; at: string; t: Ty }
  | { lk: "bits"; r: string; t: Ty };

// A local: its WGSL name and C type.
type Local = { name: string; t: Ty };

// A statement as emitted: a line, or a block its opening line heads (an
// if's with its else).
type Stm = { line: string } | Blk;

type Blk = { open: string; kids: Stm[]; alt?: Stm[] };

// A call made from a state of Direct3D's (below): its callee, arguments,
// and the local that takes what it returns.
type Call = { inst: string; args: Val[]; t: Ty; dest: string };

type Unit = {
  tds: Map<string, N>;
  recs: Map<string, N>;
  tags: Map<string, string>;
  locs: Map<string, string>;
  fns: Map<string, N>;
  globs: Map<string, N>;
  tys: Map<string, Ty>;
  tabs: Map<string, number>;
  tab: number[];
  done: Map<string, string>;
  todo: [string, N, Ptr[]][];
  insts: Map<string, [N, Ptr[]]>;
  pure: Map<string, boolean>;
  mach: Set<string>;
  marked: Set<string>;
  pre: string;
  grp?: Set<number>;
};

type Fn = {
  u: Unit;
  out: Stm[];
  locals: Map<string, Local>;
  names: Map<string, number>;
  tmp: number;
  ret: Ty;
  name: string;
  alias: Map<string, Ptr>;
  calls?: Call[];
  to?: Set<string>;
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
  "signed char": { k: "int", w: 8, s: true },
  "unsigned char": { k: "int", w: 8, s: false },
  "short": { k: "int", w: 16, s: true },
  "unsigned short": { k: "int", w: 16, s: false },
  "int": I32, "unsigned int": U32,
  "long": { k: "int", w: 64, s: true }, "unsigned long": U64,
  "long long": { k: "int", w: 64, s: true }, "unsigned long long": U64,
}, null);

// The CUDA builtins the dialect calls, declared so clang types them; the
// math takes and gives f32, as CUDA's overloads do.
const MATH1 = ["sqrt", "exp", "log", "log2", "log10", "sin", "cos", "tan",
  "asin", "acos", "atan", "sinh", "cosh", "tanh", "floor", "ceil", "trunc",
  "fabs"];
const MATH2 = ["pow", "atan2", "fmod"];
const ATOMS = ["Add", "Sub", "And", "Or", "Xor", "Min", "Max"];

const PRELUDE = [
  ...ATOMS.map((a) => `unsigned atomic${a}(unsigned*, unsigned);`),
  "unsigned atomicCAS(unsigned*, unsigned, unsigned);",
  "void __threadfence(void);",
  "void __syncthreads(void);",
  "int __clz(int);",
  ...MATH1.map((m) => `float ${m}(float);`),
  ...MATH2.map((m) => `float ${m}(float, float);`),
].join("\n") + "\n";

// The turns a loop of a page's shader may take: past them its lane posts
// the ninth error (ERRS[9] in comp.ts), and every loop leaves at its next
// poll. A dispatch that does not end holds the GPU and the screen with it:
// Slash Boss split in kernels held a Mac's until its window server's
// watchdog ended the session (2026-10-01). WGSL has no recursion, so a
// shader whose every loop is bounded ends: 16384 lanes each in a loop
// without end fail their bang in 20 ms on an M5. A loop counts its own
// turns in a local and polls every 4096 (err_fuel, at err_spun's poll where
// the C has one), so the bound is a loop's, and a loop in a loop may take
// their product. A count a lane, a private word that every function then
// carries, cost Bendcraft's frame a fifth on Metal: 39 to 47 ms at 1470x796
// counted at the polls, 50 counted every turn.
const FUEL = 1 << 18;

// The rounds' words in the header's first line, which the host's runtime
// leaves free, and their queues, in the rings' region, which it leaves
// unused here.
const WG_DEFS = `
#define WG_SIDE  2
#define WG_NIN   3
#define WG_NOUT  4
#define WG_SEQ   5
#define WG_GRAB  6
#define WG_STOP  7
#define WG_ROUND 8
#define WG_ORD   9
#define WG_PACK  10
#define WG_PHI   11
#define WG_PTOP  12
#define WG_KEEP  13
#define WG_WIN   14
#define WG_PEND  0xFFFFFFFFu
#define WG_FWD   0x80000000u
#define WG_CHUNK 256u
#define WG_RING  16u
#define WG_BUDGET 64u
#define WG_BLK   (1ull << 63)
#define WG_LOCS  0x7FFFFFFFull
#define WG_QCAP  (65535u * 64u)
#define WG_PARKED (RING_OFF + LANES)
#define WG_WANT  (RING_OFF + LANES + 1)
#define wg_qat(s)  (RING_OFF + 2 * LANES + (u64)(s) * WG_QCAP)
#define wg_q(H, s) ((H) + wg_qat(s))
#if defined(CID_QUA) && !HOST_IMAGE
#define WG_IMAGE CID_QUA
#else
#define WG_IMAGE 0x10000
#endif
`;

// The rounds, in the runtime's own C: a plan flips the queues and sizes
// the next round, a lane a task up to the lanes, 0 when the root is done,
// an error was posted or nothing is queued. A lane runs its task, as
// monk_step does, then takes the next one nobody took, and queues what
// each leaves: a ready parent, a fork's kids. Tasks fork until there are
// four for each lane, then run whole, so the lanes finish together. Every
// handoff crosses a dispatch. The order a SIMD group runs its tasks in is
// worth 2 to 3 times, and which one wins is the program's: with WG_ORD a
// fork's kids take adjacent slots, so a group runs neighbours (Bendcraft's
// rays read the same blocks); without it a slot a kid, so a group runs the
// same kid of neighbouring parents (raytrace's hashed columns, alike in
// every row, cost alike).
//
// A lane that ran out of heap runs on over nodes that alias until it sees
// the error, and its stray writes can land in the header: no loop here
// trusts a count past the queue's room or runs on past an error: a
// dispatch that does not end can hold the GPU and the screen with it (a
// Mac froze, 2026-09-23, while a page's heap ran out bang after bang).
//
// Once the root is done, the rounds pack: they copy what the root's words
// reach into R, down from the corpus's end as the pack found it (WG_PHI),
// so the host reads R alone, and from where it can tell before the bang
// (webgpu_js_run). A job is a word to copy and where to (src << 32 | dst). A
// lane walks a job's nodes depth first, as many as a budget, and queues
// the rest, so a tree spreads a round at a time and a job's nodes lie
// together in R. A shared cell is copied by the lane that claims its high
// word (WG_PEND), which then holds the copy (WG_FWD | loc): a reference
// that finds it claimed takes the copy a round later. A bang's cells count
// what the result holds of them, so a copy keeps its count. A block is
// copied a chunk a lane: a chunk's job is WG_BLK, a bit for words alone,
// its source and its destination. When the host keeps Images on the
// device (WG_KEEP), the pack leaves an Image where the rounds built it,
// for the host to draw it there.
const ROUNDS = WG_DEFS + `
static void wg_push(Corpus H, Term t, u32 at) {
  if (at >= WG_QCAP) {
    err_post(H, ERR_RING);
    return;
  }
  wg_q(H, a32_load(a32_at(H, WG_SIDE)) ^ 1)[at] = t;
}

static bool wg_kept(Corpus H, Term t) {
  return a32_load(a32_at(H, WG_KEEP)) != 0 && term_tag(t) == TAG_CTR
    && !term_rfc(t) && term_aux(t) == WG_IMAGE;
}

static Loc wg_room(Corpus H, u32 words, Loc r0, Loc end) {
  u32 top = a32_add(a32_at(H, WG_PTOP), words) + words;
  if (r0 + top > end) {
    err_post(H, ERR_HEAP);
    return 0;
  }
  return end - top;
}

// A job's nodes, depth first from the one at s for d, WG_BUDGET at most,
// with a ring of WG_RING fields to visit: counted (base 0), or copied into
// R from base on. What the walk does not take is queued as jobs when it
// copies: a cell, a block longer than a chunk, the ring's oldest field when
// it is full, and the ring's fields at the budget. Both passes take the
// same path, so the count is the copy's words, and a job's nodes lie
// together in R, in the order the host walks them.
static u32 wg_walk(Corpus H, Loc s0, Loc d0, Loc base) {
  u64 ring[WG_RING];
  u32 lo   = 0;
  u32 hi   = 1;
  u32 used = 0;
  ring[0] = (s0 << 32) | d0;
  for (u32 b = 0; b < WG_BUDGET && hi != lo; b += 1) {
    hi -= 1;
    Loc  s   = ring[hi & (WG_RING - 1)] >> 32;
    Loc  d   = (u32)ring[hi & (WG_RING - 1)];
    Term t   = H[s];
    u64  tag = term_tag(t);
    u32  aux = (u32)term_aux(t);
    Loc  loc = term_loc(t);
    bool blk = tag == TAG_ARR || tag == TAG_BUF;
    if (!blk && tag != TAG_CTR && tag != TAG_CLO) {
      err_post(H, ERR_TAGS);
      return used;
    }
    u32 n  = tag == TAG_CTR ? cid_arity(aux) : tag == TAG_CLO
      ? fid_arity(aux) - 1 : 1u << blk_span(t);
    Loc nd = base + used;
    used += 1u << (blk ? blk_span(t) : cls_fit(n));
    if (base != 0) {
      H[d] = (t & ~LOC_MASK) | nd;
    }
    for (u32 j = 0; j < n; j += 1) {
      Term f  = H[loc + j];
      u64  ft = term_tag(f);
      u64  e  = ((loc + j) << 32) | (nd + j);
      if (tag == TAG_BUF || term_triv(f) || wg_kept(H, f)) {
        if (base != 0) {
          H[nd + j] = f;
        }
        continue;
      }
      if (term_rfc(f) || ((ft == TAG_ARR || ft == TAG_BUF)
        && (1u << blk_span(f)) > WG_CHUNK)) {
        if (base != 0) {
          wg_push(H, e, a32_add(a32_at(H, WG_NOUT), 1));
        }
        continue;
      }
      if (hi - lo == WG_RING) {
        if (base != 0) {
          wg_push(H, ring[lo & (WG_RING - 1)], a32_add(a32_at(H, WG_NOUT), 1));
        }
        lo += 1;
      }
      ring[hi & (WG_RING - 1)] = e;
      hi += 1;
    }
  }
  if (base != 0 && hi != lo) {
    u32 at = a32_add(a32_at(H, WG_NOUT), hi - lo);
    for (u32 i = lo; i != hi; i += 1) {
      wg_push(H, ring[i & (WG_RING - 1)], at + i - lo);
    }
  }
  return used;
}

// The term at s for d: a word as it is, a block longer than a chunk a
// chunk a job, else a walk counted, then copied into the room it takes.
static void wg_node(Corpus H, Loc s, Loc d, Loc r0, Loc end) {
  Term t   = H[s];
  u64  tag = term_tag(t);
  Loc  loc = term_loc(t);
  if (term_triv(t) || wg_kept(H, t)) {
    H[d] = t;
    return;
  }
  if ((tag == TAG_ARR || tag == TAG_BUF) && (1u << blk_span(t)) > WG_CHUNK) {
    u32 n  = 1u << blk_span(t);
    Loc nd = wg_room(H, n, r0, end);
    u32 at = a32_add(a32_at(H, WG_NOUT), n / WG_CHUNK);
    u64 bf = (u64)(tag == TAG_BUF) << 62;
    H[d] = (t & ~LOC_MASK) | nd;
    for (u32 c = 0; c < n && nd != 0; c += WG_CHUNK) {
      wg_push(H, WG_BLK | bf | ((loc + c) << 31) | (nd + c), at);
      at += 1;
    }
    return;
  }
  Loc base = wg_room(H, wg_walk(H, s, d, 0), r0, end);
  if (base != 0) {
    wg_walk(H, s, d, base);
  }
}

// A chunk of a block: its words as they are, its terms each a job.
static void wg_chunk(Corpus H, bool buf, Loc loc, Loc nd) {
  for (u32 j = 0; j < WG_CHUNK; j += 1) {
    Term f = H[loc + j];
    H[nd + j] = f;
    if (!buf && !term_triv(f)) {
      wg_push(H, ((loc + j) << 32) | (nd + j), a32_add(a32_at(H, WG_NOUT), 1));
    }
  }
}

// A cell's reference at s, for d. A max of WG_PEND claims the cell's high
// word, and the lane that finds it unclaimed copies the cell: the copy's
// word holds the content's term while it is walked, then the cell's word,
// the count kept. A reference that finds the copy takes it (and puts it
// back if its max hid it), and one that finds the cell claimed tries again
// a round later. A room at 0 is the heap run out, and word 0 the header's.
static void wg_cell(Corpus H, Loc s, Loc d, Loc r0, Loc end) {
  Term     t  = H[s];
  Loc      r  = term_loc(t);
  DEV u32* hi = a32_at(H, r) + 1;
  u32      v  = a32_load(hi);
  u32      o  = v < WG_FWD ? a32_max(hi, WG_PEND) : v;
  if (o != v && o != WG_PEND) {
    a32_store(hi, o);
  }
  if (o == WG_PEND) {
    wg_push(H, (s << 32) | d, a32_add(a32_at(H, WG_NOUT), 1));
    return;
  }
  if (o >= WG_FWD) {
    H[d] = (t & ~LOC_MASK) | (o & ~WG_FWD);
    return;
  }
  Loc c = wg_room(H, 1, r0, end);
  if (c == 0) {
    return;
  }
  u32  lo = a32_load(a32_at(H, r));
  Term ct = (t & ~(RFC_BIT | LOC_MASK)) | ((Loc)v << 8) | (lo >> 24);
  a32_store(hi, WG_FWD | (u32)c);
  H[d] = (t & ~LOC_MASK) | c;
  H[c] = ct;
  wg_node(H, c, c, r0, end);
  H[c] = (term_loc(H[c]) << 24) | (lo & RFC_CNT);
}

static void wg_pack(Corpus H, u64 job, Loc r0, Loc end) {
  Loc s = job >> 32;
  Loc d = (u32)job;
  if (job >> 63 != 0) {
    wg_chunk(H, (job >> 62 & 1) != 0, job >> 31 & WG_LOCS, job & WG_LOCS);
  } else if (term_rfc(H[s])) {
    wg_cell(H, s, d, r0, end);
  } else {
    wg_node(H, s, d, r0, end);
  }
}

// The root's words as the pack's first jobs, each copied onto itself.
static void wg_roots(Corpus H) {
  u32 n = 0;
  a32_store(a32_at(H, WG_PACK), 1);
  H[WG_PHI] = HEAP_OFF + ((Loc)a32_load(a32_at(H, H_CAP)) << PAGE_BITS);
  for (u32 j = 0; j < WL_RETW && j + 1 < a32_load(a32_at(H, H_ROOT_DONE)); j += 1) {
    Loc w = H_ROOT_WORD + j;
    if (!term_triv(H[w])) {
      wg_push(H, (w << 32) | w, n);
      n += 1;
    }
  }
  a32_store(a32_at(H, WG_NOUT), n);
}

// The queues flip once a round took every task in, and the rounds stop
// when nothing is queued and no lane is parked. A parked lane may have any
// index, so a round with one wakes them all. WG_WANT is how many lanes the
// round's kernels take: each is dispatched on every lane, since an indirect
// dispatch cost 0.6 ms on NVIDIA's Vulkan, a direct one 8 us.
static void wg_plan(Corpus H) {
  a32_store(a32_at(H, WG_WANT), 0);
  if (a32_load(a32_at(H, WG_STOP)) != 0) {
    return;
  }
  if (root_done(H) && a32_load(a32_at(H, WG_PACK)) == 0) {
    wg_roots(H);
  }
  u32  n      = a32_load(a32_at(H, WG_NOUT));
  u32  parked = a32_load(a32_at(H, WG_PARKED));
  bool flip   = a32_load(a32_at(H, WG_GRAB)) >= a32_load(a32_at(H, WG_NIN));
  if (flip && n > WG_QCAP) {
    err_post(H, ERR_RING);
  }
  if ((flip && n == 0 && parked == 0) || err_seen(H)) {
    a32_store(a32_at(H, WG_STOP), 1);
    return;
  }
  if (flip) {
    a32_store(a32_at(H, WG_SEQ), n >= 4 * LANES);
    a32_store(a32_at(H, WG_NOUT), 0);
    a32_store(a32_at(H, WG_NIN), n);
    a32_store(a32_at(H, WG_GRAB), 0);
    a32_store(a32_at(H, WG_SIDE), a32_load(a32_at(H, WG_SIDE)) ^ 1);
  }
  a32_add(a32_at(H, WG_ROUND), 1);
  u32 left = a32_load(a32_at(H, WG_NIN)) - a32_load(a32_at(H, WG_GRAB));
  a32_store(a32_at(H, WG_WANT), parked != 0 || left > LANES ? LANES : left);
}

// Whether the round's lane i packs or runs tasks, or neither.
static bool wg_takes(Corpus H, u32 i, bool pack) {
  return i < a32_load(a32_at(H, WG_WANT))
    && (a32_load(a32_at(H, WG_PACK)) != 0) == pack;
}

static void wg_task(Corpus H, u32 i, Term t, u32 seq) {
  Env  e = { H, H + ALC_OFF + i };
  work_loop(e, (Stk)(H + STAK_OFF + i), t, seq);
  Term r = H[WG_PARK + i];
  if (r == 0) {
    return;
  }
  if (term_tag(r) == TAG_PAK) {
    a32_add(a32_at(H, WG_PARKED), 1);
    return;
  }
  H[WG_PARK + i] = 0;
  Loc loc = term_loc(r);
  u32 ar  = fid_arity((u32)term_aux(r));
  if (a32_load(a32_at(H, loc + ar + 1)) == 0) {
    wg_push(H, r, a32_add(a32_at(H, WG_NOUT), 1));
    return;
  }
  bool adj = a32_load(a32_at(H, WG_ORD)) != 0;
  u32  at  = 0;
  if (adj) {
    u32 n = 0;
    for (u32 j = 0; j < ar; j += 1) {
      n += term_tag(H[loc + j]) == TAG_TSK;
    }
    at = a32_add(a32_at(H, WG_NOUT), n);
  }
  for (u32 j = 0; j < ar; j += 1) {
    Term k = H[loc + j];
    if (term_tag(k) == TAG_TSK) {
      if (!adj) {
        at = a32_add(a32_at(H, WG_NOUT), 1);
      }
      H[loc + j] = TERM_HOLE;
      wg_push(H, k, at);
      at += 1;
    }
  }
}

// Does this kernel's group hold the fid? Every fid does, but in a group's
// copy of the run, whose switches on fid keep the group's cases alone.
static bool wg_mine(Fid fid) {
#define WL_X(F) case F:
  switch (fid) {
  WL_TABLE WL_X(FID_ENTER)
    return true;
  }
#undef WL_X
  return false;
}

// A lane parked on a fid of this kernel's group runs on, and an idle one
// takes the tasks nobody took, until one parks; one call of wg_task, since
// every call inlines the work loop.
static void wg_run(Corpus H, u32 i) {
  if (!wg_takes(H, i, false)) {
    return;
  }
  u32      n    = a32_load(a32_at(H, WG_NIN));
  u32      seq  = a32_load(a32_at(H, WG_SEQ));
  u32      side = a32_load(a32_at(H, WG_SIDE));
  DEV u64* pk   = H + WG_PARK + i;
  Term     t    = *pk;
  if (t != 0) {
    if (!wg_mine((Fid)term_aux(t))) {
      return;
    }
    *pk = 0;
    a32_add(a32_at(H, WG_PARKED), 0xFFFFFFFFu);
  }
  while (*pk == 0 && !err_seen(H)) {
    if (t == 0) {
      u32 j = a32_add(a32_at(H, WG_GRAB), 1);
      if (j >= n) {
        return;
      }
      t = wg_q(H, side)[j];
    }
    wg_task(H, i, t, seq);
    t = 0;
  }
}

// The pack's rounds run in a kernel of their own: in the tasks' kernel the
// pack's code made Slash Boss 3D's first bang allocate past the heap in its
// eighth round, before any packing, on most runs (as a word the work loop
// returned did on Metal, before WL_OUT; not tried again since).
static void wg_packs(Corpus H, u32 i) {
  if (!wg_takes(H, i, true)) {
    return;
  }
  u32 n    = a32_load(a32_at(H, WG_NIN));
  u32 side = a32_load(a32_at(H, WG_SIDE));
  Loc r0   = HEAP_OFF + ((Loc)a32_load(a32_at(H, H_BUMP)) << PAGE_BITS);
  Loc end  = H[WG_PHI];
  for (u32 j = a32_add(a32_at(H, WG_GRAB), 1); j < n && !err_seen(H);
    j = a32_add(a32_at(H, WG_GRAB), 1)) {
    wg_pack(H, wg_q(H, side)[j], r0, end);
  }
}

// A kept Image's square, a lane a pixel, as the native window_dev draws
// it: WG_WIN holds its node, then the band's width and rows, the square's
// level and the band's first row; the pixels go to the third queue, a row
// every 64 words, as a copy into a texture takes them.
static void wg_window(Corpus H, u32 i) {
  u32 wh = a32_load(a32_at(H, WG_WIN + 1));
  u32 kr = a32_load(a32_at(H, WG_WIN + 1) + 1);
  u32 w  = wh & 0xFFFF;
  if (i < w * (wh >> 16)) {
    ((DEV u32*)wg_q(H, 2))[i / w * ((w + 63) & ~63u) + i % w] = window_pix(H,
      H[WG_WIN], kr & 0xFF, i % w, (kr >> 8) + i / w);
  }
}
`;

// Die
// ===

function die(m: string): never {
  throw new Error("WGSL lane: " + m);
}

// Ast
// ===

// The device C: the template's CUDA dialect with ROUNDS appended,
// preprocessed, its C++ kernels cut (the rounds replace them), and typed by
// clang; with WG_GROUPS when the run is split in groups.
function ast_of(c: string, dir: string, cc: string, groups: boolean): N {
  const src = path.join(dir, "dev.c");
  const pre = path.join(dir, "dev.i");
  const dev = path.join(dir, "dev2.c");
  fs.writeFileSync(src, c + ROUNDS);
  const run = (args: string[]): string => {
    const r = child.spawnSync(cc, args, { encoding: "utf8",
      maxBuffer: 2 ** 31 });
    if (r.status !== 0) {
      die(cc + " failed on the device C:\n" + (r.stderr ?? "").slice(0, 4000));
    }
    return r.stdout;
  };
  run(["-E", "-P", "-D__CUDACC_RTC__", "-DCUBE_LOG=7", `-DWG_FUEL=${FUEL}u`,
    ...groups ? ["-DWG_GROUPS"] : [], "-x", "c", src, "-o", pre]);
  const ls = fs.readFileSync(pre, "utf8").split("\n");
  const keep: string[] = [];
  for (let i = 0; i < ls.length; i += 1) {
    if (!ls[i].startsWith("extern \"C\"")) {
      keep.push(ls[i]);
      continue;
    }
    let depth = 0;
    let open = false;
    for (; i < ls.length; i += 1) {
      depth += ls[i].split("{").length - ls[i].split("}").length;
      open ||= ls[i].includes("{");
      if (open && depth === 0) {
        break;
      }
    }
  }
  fs.writeFileSync(dev, PRELUDE + keep.join("\n"));
  return JSON.parse(run(["-x", "c", "-std=c2x", "-fno-builtin",
    "-fsyntax-only", "-Wno-everything", "-Xclang", "-ast-dump=json", dev]));
}

// Unit
// ====

function unit_new(ast: N): Unit {
  const u: Unit = { tds: new Map(), recs: new Map(), tags: new Map(),
    locs: new Map(),
    fns: new Map(), globs: new Map(), tys: new Map(), tabs: new Map(),
    tab: [], done: new Map(), todo: [], insts: new Map(), pure: new Map(),
    mach: new Set(), marked: new Set(), pre: "c_" };
  const walk = (n: N): void => {
    const xs = n.inner ?? [];
    if (n.kind === "DeclStmt" || n.kind === "TranslationUnitDecl") {
      let rec: string | null = null;
      for (const x of xs) {
        if (x.kind === "RecordDecl") {
          rec = x.id;
          u.recs.set(x.id, x);
        } else if (x.kind === "VarDecl" && rec !== null) {
          for (const s of [x.type.qualType, x.type.desugaredQualType]) {
            if (s?.includes("(unnamed")) {
              u.locs.set(s, rec);
            }
          }
        }
      }
    }
    xs.forEach(walk);
  };
  walk(ast);
  for (const d of ast.inner ?? []) {
    if (d.kind === "TypedefDecl") {
      u.tds.set(d.name, d);
      const id = d.inner?.[0]?.ownedTagDecl?.id;
      if (id !== undefined && !u.tags.has(id)) {
        u.tags.set(id, d.name);
      }
    } else if (d.kind === "FunctionDecl" && d.inner?.some((x) =>
      x.kind === "CompoundStmt")) {
      u.fns.set(d.name, d);
    } else if (d.kind === "VarDecl") {
      u.globs.set(d.name, d);
    }
  }
  return u;
}

// Ty
// ==

function ty_of(u: Unit, q: { qualType: string; desugaredQualType?: string })
  : Ty {
  return ty_str(u, q.desugaredQualType ?? q.qualType);
}

function ty_str(u: Unit, s: string): Ty {
  const hit = u.tys.get(s);
  if (hit !== undefined) {
    return hit;
  }
  const q = s.replace(/\b(const|volatile|restrict)\b/g, " ")
    .replace(/\s+/g, " ").trim();
  const rec = u.locs.get(s) ?? u.locs.get(q);
  const m = /^(.*?) ?\[(\d+)\]$/.exec(q);
  const td = q.replace(/^(struct|union) /, "");
  const t: Ty = rec !== undefined ? ty_rec(u, rec)
    : q.endsWith("*") ? { k: "ptr", to: ty_str(u, q.slice(0, -1)) }
    : m !== null ? { k: "arr", of: ty_str(u, m[1]), n: Number(m[2]) }
    : SCALARS[q] ?? (u.tds.has(td) ? ty_td(u, u.tds.get(td)!)
      : die("a C type it does not know: " + s));
  u.tys.set(s, t);
  return t;
}

function ty_td(u: Unit, d: N): Ty {
  let id: string | undefined;
  const find = (n: N): void => {
    id ??= n.ownedTagDecl?.id ?? (n.kind === "RecordType" ? n.decl?.id
      : undefined);
    (n.inner ?? []).forEach(find);
  };
  find(d);
  return id !== undefined && u.recs.has(id) ? ty_rec(u, id)
    : ty_str(u, d.type.desugaredQualType ?? d.type.qualType);
}

// A record laid out as C lays it: a field at its alignment, the size
// rounded to the widest; named by its typedef where it has one, so the
// kernels can build an Env.
function ty_rec(u: Unit, id: string): Ty {
  const d = u.recs.get(id) ?? die("a record it cannot find: " + id);
  const union = d.tagUsed === "union";
  const fs: Fld[] = [];
  let size = 0;
  let al = 1;
  for (const f of d.inner ?? []) {
    if (f.kind !== "FieldDecl") {
      continue;
    }
    const t = ty_of(u, f.type);
    const [fz, fa] = ty_size(t);
    const off = union ? 0 : Math.ceil(size / fa) * fa;
    fs.push({ name: f.name, t, off });
    size = union ? Math.max(size, fz) : off + fz;
    al = Math.max(al, fa);
  }
  const tag = u.tags.get(id);
  return { k: "rec", name: tag !== undefined ? "S_" + tag : "R"
    + id.replace(/^0x/, ""), union, fs, size: Math.ceil(size / al) * al, al };
}

function ty_size(t: Ty): [number, number] {
  switch (t.k) {
    case "int":
      return [t.w / 8, t.w / 8];
    case "f32":
      return [4, 4];
    case "ptr":
      return [8, 8];
    case "arr": {
      const [z, a] = ty_size(t.of);
      return [z * t.n, a];
    }
    case "rec":
      return [t.size, t.al];
    default:
      return [1, 1];
  }
}

// Its size in the corpus's u32 words: what the heap holds is whole words.
function ty_words(t: Ty): number {
  const z = ty_size(t)[0];
  return z % 4 === 0 ? z / 4 : die("a corpus access under a word wide");
}

function ty_wide(t: Ty): boolean {
  return t.k === "int" && t.w === 64;
}

// Its WGSL type: an int of 32 bits or less is a u32 or i32 holding a value
// of its range, a 64-bit one a vec2<u32> (low, high), a union its bits, a
// pointer into the corpus a u32 index.
function ty_wgsl(t: Ty): string {
  switch (t.k) {
    case "bool":
      return "bool";
    case "int":
      return t.w === 64 ? "vec2<u32>" : t.s ? "i32" : "u32";
    case "f32":
      return "f32";
    case "ptr":
      return "u32";
    case "arr":
      return `array<${ty_wgsl(t.of)}, ${t.n}>`;
    case "rec":
      return t.union ? "u32" : t.name;
    default:
      return die("a value of type void");
  }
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
    return { s: `vec2<u32>(${x & 0xFFFFFFFFn}u, ${x >> 32n}u)`, t };
  }
  return { s: !t.s ? `${BigInt.asUintN(32, v)}u` : v === -(2n ** 31n)
    ? "i32(-2147483647 - 1)" : v < 0n ? `(${v}i)` : `${v}i`, t };
}

// Fn
// ==

function fn_new(u: Unit, name: string, ret: Ty): Fn {
  return { u, out: [], locals: new Map(), names: new Map(), tmp: 0, ret, name,
    alias: new Map() };
}

function emit(f: Fn, line: string): void {
  f.out.push({ line });
}

function nest(f: Fn, open: string, go: () => void): void {
  const s: Stm = { open, kids: [] };
  const out = f.out;
  out.push(s);
  f.out = s.kids;
  go();
  f.out = out;
}

function if_else(f: Fn, c: string, yes: () => void, no: () => void): void {
  const s: Stm = { open: `if (${c}) {`, kids: [], alt: [] };
  const out = f.out;
  out.push(s);
  f.out = s.kids;
  yes();
  f.out = s.alt!;
  no();
  f.out = out;
}

function render(xs: Stm[], ind: string, line = (l: string) => l): string[] {
  return xs.flatMap((s) => "line" in s ? [ind + line(s.line)] : [ind + line(s.open),
    ...render(s.kids, ind + "  ", line), ...s.alt ? [ind + "} else {",
    ...render(s.alt, ind + "  ", line)] : [], ind + "}"]);
}

// A C name without its leading underscores (WGSL reserves __), one kept
// before a digit (the C emitter's _11_0), counted by what it becomes.
function name_new(f: Fn, base: string): string {
  const stem = base.replace(/^_+/, "").replace(/^(?=\d)/, "_");
  const k = (f.names.get(stem) ?? 0) + 1;
  f.names.set(stem, k);
  return stem + "_" + k;
}

// A value held in a `let`, so what runs after cannot change it.
function hold(f: Fn, v: Val): Val {
  const simple = (s: string): boolean => /^[\w.]*$/.test(s) && !/^[a-z]/i
    .test(s.replace(/^\d+[ui]?$/, "")) || /^vec2<u32>\(\d+u, \d+u\)$/.test(s);
  if (v.p !== undefined) {
    const p = v.p;
    const keep = (s: string): string => simple(s) ? s : hold(f,
      { s, t: U32 }).s;
    return p.pk === "heap" ? { ...v, p: { pk: "heap", ix: keep(p.ix) } }
      : p.pk === "arr" ? { ...v, p: { ...p, off: keep(p.off) } } : v;
  }
  if (simple(v.s)) {
    return v;
  }
  const n = "t" + f.tmp++;
  emit(f, `let ${n}: ${v.b ? "bool" : ty_wgsl(v.t)} = ${v.s};`);
  return { ...v, s: n };
}

// Val
// ===

// Its value in its type's representation: a bool-held int as 0 or 1.
function val(v: Val): string {
  if (!v.b) {
    return v.s;
  }
  const t = v.t;
  return t.k === "bool" ? v.s : t.k === "int" && t.w === 64
    ? `select(vec2<u32>(0u), vec2<u32>(1u, 0u), ${v.s})`
    : `select(0${int_sfx(t)}, 1${int_sfx(t)}, ${v.s})`;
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
    return v.p.pk === "heap" ? `(${v.p.ix} != 0u)` : "true";
  }
  return t.k === "f32" ? `(${v.s} != 0.0)` : t.k === "int" && t.w === 64
    ? `any(${v.s} != vec2<u32>(0u))` : `(${v.s} != 0${int_sfx(t)})`;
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
    if (from.k === "f32") {
      return { s: v.s, t };
    }
    if (v.b || from.k === "bool") {
      return { s: `select(0.0, 1.0, ${cond(v)})`, t };
    }
    return from.k === "int" && from.w < 64 ? { s: `f32(${v.s})`, t }
      : die("an f32 from a 64-bit integer");
  }
  if (t.k !== "int") {
    return die("a conversion to a non-arithmetic type");
  }
  if (v.b || from.k === "bool") {
    return { s: val({ s: cond(v), t, b: true }), t };
  }
  if (from.k === "f32") {
    return t.w === 64 ? die("a 64-bit integer from an f32")
      : conv({ s: `${t.s ? "i32" : "u32"}(${v.s})`, t: t.s ? I32 : U32 }, t);
  }
  if (from.k !== "int") {
    return die("a conversion from a non-arithmetic type");
  }
  if (t.w === 64) {
    return { s: from.w === 64 ? v.s : from.s ? `i2l(${v.s})`
      : `vec2<u32>(${v.s}, 0u)`, t };
  }
  const s = from.w === 64 ? `${v.s}.x` : v.s;
  const signed = from.w < 64 && from.s;
  const bits = signed ? `bitcast<u32>(${s})` : s;
  if (t.w < 32) {
    const k = 32 - t.w;
    return { s: t.s ? `((bitcast<i32>(${bits}) << ${k}u) >> ${k}u)`
      : `(${bits} & ${2 ** t.w - 1}u)`, t };
  }
  return { s: t.s === signed ? s : t.s ? `bitcast<i32>(${s})` : bits, t };
}

// An int's low 32 bits as a u32: an index, an offset, a shift count.
function low(v: Val): string {
  return conv(v, U32).s;
}

// An f32 by its bits; WGSL refuses a constant infinity or NaN, so those
// read NZ, a zero no constant can see through.
function f32_lit(x: number): string {
  const d = new DataView(new ArrayBuffer(4));
  d.setFloat32(0, x);
  return `bitcast<f32>(0x${d.getUint32(0).toString(16)}u${Number.isFinite(x)
    ? "" : " | NZ"})`;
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
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "ParenExpr":
      return place(f, xs[0]);
    case "DeclRefExpr": {
      const d = n.referencedDecl;
      const l = f.locals.get(d.id);
      if (l !== undefined) {
        return { lk: "ref", r: l.name, t };
      }
      if (f.u.globs.has(d.name)) {
        return { lk: "tab", at: `${tab_of(f.u, d.name)}u`, t };
      }
      return die("a reference it cannot see: " + d.name);
    }
    case "ArraySubscriptExpr": {
      const b = ex(f, xs[0]);
      const i = ex(f, xs[1]);
      return b.p !== undefined ? elem(b.p, i, t)
        : die("a subscript whose base is not a pointer");
    }
    case "UnaryOperator": {
      const p = n.opcode === "*" ? ex(f, xs[0]).p : undefined;
      return p !== undefined ? elem(p, lit(U32, 0n), t)
        : die("a place of a unary " + n.opcode);
    }
    case "MemberExpr": {
      const base = n.isArrow ? null : place(f, xs[0]);
      const rt = n.isArrow ? ptr_to(ex(f, xs[0])) : base!.t;
      const fld = rt.k === "rec" ? rt.fs.find((x) => x.name === n.name)
        : undefined;
      if (fld === undefined || rt.k !== "rec") {
        return die("a member it cannot find: " + n.name);
      }
      if (n.isArrow) {
        const p = ex(f, xs[0]).p!;
        return p.pk === "heap" ? { lk: "heap", ix: ix_add(p.ix,
          `${fld.off / 4}u`), t } : die("a member through a local pointer");
      }
      const b = base!;
      return rt.union ? (b.lk === "ref" ? { lk: "bits", r: b.r, t }
        : die("a union outside a local"))
        : b.lk === "ref" ? { lk: "ref", r: `${b.r}.f_${n.name}`, t }
        : b.lk === "heap" ? { lk: "heap", ix: ix_add(b.ix, `${fld.off / 4}u`),
          t } : die("a member of a table");
    }
  }
  return die("a place of " + n.kind);
}

function ptr_to(v: Val): Ty {
  return v.t.k === "ptr" ? v.t.to : die("a -> on a non-pointer");
}

// The element i past where p points.
function elem(p: Ptr, i: Val, t: Ty): Place {
  const k = low(i);
  switch (p.pk) {
    case "heap":
      return { lk: "heap", ix: ix_add(p.ix, ix_mul(k, ty_words(t))), t };
    case "ref":
      return k === "0u" ? { lk: "ref", r: p.r, t }
        : die("an offset from a pointer to a scalar");
    case "arr":
      return { lk: "ref", r: `${p.r}[${ix_add(p.off, k)}]`, t };
    case "tab":
      return { lk: "tab", at: ix_add(`${p.at}u`, ix_mul(k, t.k === "int"
        && t.w === 64 ? 2 : 1)), t };
  }
}

function addr(pl: Place): Ptr {
  switch (pl.lk) {
    case "ref":
      return { pk: "ref", r: pl.r };
    case "heap":
      return { pk: "heap", ix: pl.ix };
    case "tab":
      return { pk: "tab", at: Number(/^(\d+)u$/.exec(pl.at)?.[1] ?? die(
        "a table address at a moving index")) };
    default:
      return die("the address of a union member");
  }
}

function load(f: Fn, pl: Place): Val {
  const t = pl.t;
  if (t.k === "ptr") {
    return pl.lk === "ref" ? { s: "", t, p: f.alias.get(pl.r)
      ?? { pk: "heap", ix: pl.r } } : die("a pointer read from memory");
  }
  switch (pl.lk) {
    case "ref":
      return { s: pl.r, t };
    case "bits":
      return { s: t.k === "f32" ? `bitcast<f32>(${pl.r})` : t.k === "int"
        && t.s ? `bitcast<i32>(${pl.r})` : pl.r, t };
    case "tab":
      return { s: t.k === "int" && t.w === 64
        ? `vec2<u32>(TAB[${pl.at}], TAB[${ix_add(pl.at, "1u")}])`
        : t.k === "f32" ? `bitcast<f32>(TAB[${pl.at}])` : t.k === "int"
        && t.s ? `bitcast<i32>(TAB[${pl.at}])` : `TAB[${pl.at}]`, t };
    case "heap":
      return t.k === "int" && t.w === 64 ? { s: `ld64(${pl.ix})`, t }
        : t.k === "int" && t.w === 32 ? { s: t.s
          ? `bitcast<i32>(atomicLoad(&M[${pl.ix}]))`
          : `atomicLoad(&M[${pl.ix}])`, t }
        : t.k === "f32" ? { s: `bitcast<f32>(atomicLoad(&M[${pl.ix}]))`, t }
        : die("a corpus load of a " + t.k);
  }
}

function store(f: Fn, pl: Place, v: Val): void {
  const t = pl.t;
  if (t.k === "ptr") {
    if (pl.lk !== "ref" || f.alias.has(pl.r) || v.p?.pk !== "heap") {
      die("a pointer stored somewhere other than a corpus index variable");
    }
    emit(f, `${pl.r} = ${v.p.ix};`);
    return;
  }
  const x = val(conv_as(v, t));
  switch (pl.lk) {
    case "ref":
      emit(f, `${pl.r} = ${x};`);
      return;
    case "bits":
      emit(f, `${pl.r} = ${t.k === "f32" || t.k === "int" && t.s
        ? `bitcast<u32>(${x})` : x};`);
      return;
    case "heap":
      emit(f, t.k === "int" && t.w === 64 ? `st64(${pl.ix}, ${x});`
        : t.k === "int" && t.w === 32 || t.k === "f32"
        ? `st32(${pl.ix}, ${t.k === "int" && !t.s ? x
          : `bitcast<u32>(${x})`});` : die("a corpus store of a " + t.k));
      return;
    default:
      die("a store into a table");
  }
}

// A value made the type t: arithmetic converted, a record or a pointer as
// it is.
function conv_as(v: Val, t: Ty): Val {
  return (t.k === "int" || t.k === "bool" || t.k === "f32")
    && (v.t.k === "int" || v.t.k === "bool" || v.t.k === "f32") ? conv(v, t)
    : v;
}

// Tab
// ===

// A global table's first word in TAB, its initializer folded: a u64 row
// is two words, an f32 its bits.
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
  for (const x of init) {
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
      return ex_set(f, n, true);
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
    case "BooleanToSignedIntegral":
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
    case "NullToPointer":
      return { s: "", t, p: { pk: "heap", ix: "0u" } };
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
    return ex_set(f, n, false);
  }
  if (op === ",") {
    stmt(f, l);
    return ex(f, r);
  }
  if (op === "&&" || op === "||") {
    const k = fold(f.u, l);
    if (k !== null) {
      return { s: cond(ex(f, r)), t, b: true };
    }
    const a = cond(ex(f, l));
    if (!needs(f.u, r)) {
      return { s: `(${a} ${op} ${cond(ex(f, r))})`, t, b: true };
    }
    const v = "t" + f.tmp++;
    emit(f, `var ${v}: bool = ${a};`);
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
    return ex_ptr(f, op, a, b, t);
  }
  return CMPS.includes(op) ? { s: cmp(op, a, b), t, b: true }
    : arith(op, a, b, t);
}

function cmp(op: string, a: Val, b: Val): string {
  const t = a.b ? b.t : a.t;
  const A = val(a);
  const B = val(b);
  if (t.k !== "int" || t.w !== 64) {
    return `(${A} ${op} ${B})`;
  }
  const lt = t.s ? "i64_lt" : "u64_lt";
  switch (op) {
    case "==": return `all(${A} == ${B})`;
    case "!=": return `any(${A} != ${B})`;
    case "<": return `${lt}(${A}, ${B})`;
    case ">": return `${lt}(${B}, ${A})`;
    case "<=": return `!${lt}(${B}, ${A})`;
    default: return `!${lt}(${A}, ${B})`;
  }
}

function arith(op: string, a: Val, b: Val, t: Ty): Val {
  const A = val(conv_as(a, t));
  if (op === "<<" || op === ">>") {
    const k = low(b);
    if (t.k === "int" && t.w === 64) {
      return { s: `${op === "<<" ? "u64_shl" : t.s ? "i64_shr" : "u64_shr"}`
        + `(${A}, ${k})`, t };
    }
    return { s: `(${A} ${op} ${k})`, t };
  }
  const B = val(conv_as(b, t));
  if (t.k === "int" && t.w < 64 && !t.s && (op === "/" || op === "%")) {
    const k = lit_val(conv_as(b, t));
    return k !== null && k > 0n && (k & (k - 1n)) === 0n ? { s: op === "/"
      ? `(${A} >> ${k.toString(2).length - 1}u)` : `(${A} & ${k - 1n}u)`, t }
      : { s: `${op === "/" ? "u32_div" : "u32_rem"}(${A}, ${B})`, t };
  }
  if (t.k === "int" && t.w === 64) {
    const fn: Record<string, string> = { "+": "u64_add", "-": "u64_sub",
      "*": "u64_mul", "/": t.s ? "i64_div" : "u64_div", "%": t.s ? "i64_rem"
      : "u64_rem" };
    return fn[op] !== undefined ? { s: `${fn[op]}(${A}, ${B})`, t }
      : { s: `(${A} ${op} ${B})`, t };
  }
  return { s: `(${A} ${op} ${B})`, t };
}

// Pointer arithmetic and comparison: an offset scales by the element's
// words; two pointers compare and subtract as corpus indices.
function ex_ptr(f: Fn, op: string, a: Val, b: Val, t: Ty): Val {
  if (a.p !== undefined && b.p !== undefined) {
    return a.p.pk !== "heap" || b.p.pk !== "heap"
      ? die("two pointers off the corpus")
      : CMPS.includes(op) ? { s: `(${a.p.ix} ${op} ${b.p.ix})`, t, b: true }
      : op === "-" ? conv({ s: `((i32(${a.p.ix}) - i32(${b.p.ix})) / ${
        ty_words(ptr_to(a))})`, t: I32 }, t)
      : die("a pointer operator " + op);
  }
  const [p, i] = a.p !== undefined ? [a, b] : [b, a];
  if (op !== "+" && !(op === "-" && a.p !== undefined)) {
    return die("a pointer operator " + op);
  }
  return { s: "", t, p: ptr_move(ptr_to(p), p.p!, i, op === "-") };
}

function ptr_move(el: Ty, p: Ptr, i: Val, back: boolean): Ptr {
  const k = low(i);
  const d = back ? (/^\d+u$/.test(k) ? `${(-Number(k.slice(0, -1))) >>> 0}u`
    : `(0u - ${k})`) : k;
  switch (p.pk) {
    case "heap":
      return { pk: "heap", ix: ix_add(p.ix, ix_mul(d, ty_words(el))) };
    case "arr":
      return { ...p, off: ix_add(p.off, d) };
    case "tab":
      return /^\d+u$/.test(d) ? { pk: "tab", at: p.at + Number(d.slice(0, -1))
        * (el.k === "int" && el.w === 64 ? 2 : 1) }
        : die("a table pointer moved by a variable");
    default:
      return k === "0u" ? p : die("a pointer to a scalar moved");
  }
}

// An assignment, plain or compound; its value is what was stored.
function ex_set(f: Fn, n: N, compound: boolean): Val {
  const [l, r] = n.inner!;
  let pl = place(f, l);
  if (needs(f.u, r) && pl.lk === "heap") {
    pl = { ...pl, ix: hold(f, { s: pl.ix, t: U32 }).s };
  }
  const v = hold(f, compound ? set_op(f, n, pl, r) : conv_as(ex(f, r), pl.t));
  store(f, pl, v);
  return v.p !== undefined ? v : { ...v, s: val(v), b: false, t: pl.t };
}

function set_op(f: Fn, n: N, pl: Place, r: N): Val {
  const op = n.opcode.slice(0, -1);
  const old = load(f, pl);
  if (old.p !== undefined) {
    return { s: "", t: pl.t, p: ptr_move(ptr_to(old), old.p, ex(f, r),
      op === "-") };
  }
  const lt = ty_of(f.u, n.computeLHSType);
  const rt = ty_of(f.u, n.computeResultType);
  return conv(arith(op, conv(old, lt), ex(f, r), rt), pl.t);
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
      return { s: `!${cond(ex(f, x))}`, t, b: true };
    case "+":
      return ex(f, x);
    case "~": {
      const v = val(ex(f, x));
      return { s: `(~${v})`, t };
    }
    case "-": {
      const v = val(ex(f, x));
      return { s: t.k === "int" && t.w === 64 ? `u64_sub(vec2<u32>(0u), ${v})`
        : t.k === "int" && !t.s ? `(0u - ${v})` : `(-${v})`, t };
    }
  }
  return die("a unary operator " + n.opcode);
}

// ++ and --: the new value stored; the expression is the new or the old.
function ex_step(f: Fn, n: N): Val {
  const pl0 = place(f, n.inner![0]);
  const pl = pl0.lk === "heap" ? { ...pl0, ix: hold(f, { s: pl0.ix, t: U32 })
    .s } : pl0;
  const old = hold(f, load(f, pl));
  const one = lit(pl.t.k === "int" ? pl.t : I32, 1n);
  const op = n.opcode === "++" ? "+" : "-";
  const nw = old.p !== undefined ? { s: "", t: pl.t, p: ptr_move(ptr_to(old),
    old.p, one, op === "-") } : hold(f, pl.t.k === "f32" ? { s: `(${old.s} `
    + `${op} 1.0)`, t: F32 } : arith(op, old, one, pl.t));
  store(f, pl, nw);
  return n.isPostfix ? old : nw;
}

// c ? a : b: a select when both sides are light and pure, else an if.
function ex_sel(f: Fn, n: N, t: Ty): Val {
  const [c, a, b] = n.inner!;
  const k = fold(f.u, c);
  if (k !== null) {
    return ex(f, k !== 0n ? a : b);
  }
  if (!needs(f.u, n)) {
    const C = cond(ex(f, c));
    const A = conv_as(ex(f, a), t);
    const B = conv_as(ex(f, b), t);
    if (A.p !== undefined || B.p !== undefined) {
      return A.p?.pk === "heap" && B.p?.pk === "heap" ? { s: "", t, p: {
        pk: "heap", ix: `select(${B.p.ix}, ${A.p.ix}, ${C})` } }
        : die("a choice between pointers off the corpus");
    }
    return { s: `select(${val(B)}, ${val(A)}, ${C})`, t };
  }
  const C = cond(ex(f, c));
  const v = "t" + f.tmp++;
  emit(f, `var ${v}: ${ty_wgsl(t)};`);
  const arm = (x: N): void => {
    const y = conv_as(ex(f, x), t);
    emit(f, `${v} = ${y.p !== undefined ? (y.p.pk === "heap" ? y.p.ix
      : die("a chosen pointer off the corpus")) : val(y)};`);
  };
  if_else(f, C, () => arm(a), () => arm(b));
  return t.k === "ptr" ? { s: "", t, p: { pk: "heap", ix: v } } : { s: v, t };
}

// Needs
// =====

// Does an expression need statements before it: an assignment, a step, a
// comma, a short-circuit whose second side does, or a choice that cannot
// be a select (a side neither light nor pure)?
function needs(u: Unit, n: N): boolean {
  switch (n.kind) {
    case "CompoundAssignOperator":
      return true;
    case "CallExpr":
      if (u.marked.has(callee(n))) {
        return true;
      }
      break;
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

// A light expression calls only light functions (pure, loop-free) and
// writes nothing: a select may run it for nothing.
function light(u: Unit, n: N): boolean {
  if (n.kind === "CallExpr") {
    const name = callee(n);
    if (!(MATH1.includes(name) || MATH2.includes(name) || name === "__clz"
      || fn_light(u, name))) {
      return false;
    }
  }
  return !needs(u, n) && (n.inner ?? []).every((x) => light(u, x));
}

function fn_light(u: Unit, name: string): boolean {
  const hit = u.pure.get(name);
  if (hit !== undefined) {
    return hit;
  }
  u.pure.set(name, false);
  const d = u.fns.get(name);
  const ok = (n: N): boolean => !["ForStmt", "WhileStmt", "DoStmt",
    "SwitchStmt"].includes(n.kind) && !(n.kind === "CallExpr"
    && !light(u, n)) && !((n.kind === "BinaryOperator" && n.opcode === "=")
    || n.kind === "CompoundAssignOperator" || (n.kind === "UnaryOperator"
    && (n.opcode === "++" || n.opcode === "--"))) && (n.inner ?? []).every(ok);
  const res = d !== undefined && (d.inner ?? []).every((x) => x.kind
    === "ParmVarDecl" || ok(x));
  u.pure.set(name, res);
  return res;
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
  const heap = (v: Val): string => v.p?.pk === "heap" ? v.p.ix
    : die("an atomic off the corpus");
  if (name === "atomicCAS") {
    return { s: `c_cas(${heap(vs[0])}, ${val(vs[1])}, ${val(vs[2])})`, t };
  }
  if (name.startsWith("atomic")) {
    return { s: `${name}(&M[${heap(vs[0])}], ${val(vs[1])})`, t };
  }
  if (name === "__threadfence") {
    return { s: "", t };
  }
  if (name === "__clz") {
    return { s: `countLeadingZeros(${val(vs[0])})`, t };
  }
  if (MATH1.includes(name) || MATH2.includes(name)) {
    const w = { fabs: "abs", log10: "c_log10", pow: "c_pow", atan2: "c_atan2",
      fmod: "c_fmod" }[name] ?? name;
    return { s: `${w}(${vs.map((v) => val(conv(v, F32))).join(", ")})`, t };
  }
  if (!f.u.fns.has(name)) {
    return die("a call to " + name + ", which the device does not hold");
  }
  if (f.calls !== undefined) {
    const got = f.u.done.get(inst_key(f.u, name, vs.map((v) => v.p)));
    if (got !== undefined && f.to!.has(got)) {
      const dest = t.k === "void" ? "" : "t" + f.tmp++;
      emit(f, "@call " + f.calls.length);
      f.calls.push({ inst: got, args: vs, t, dest });
      return t.k === "ptr" ? { s: "", t, p: { pk: "heap", ix: dest } }
        : { s: dest, t };
    }
  }
  const inst = inst_of(f.u, name, vs.map((v) => v.p));
  const s = `${inst}(${vs.flatMap((v) => v.p === undefined ? [val(v)]
    : v.p.pk === "heap" ? [v.p.ix] : v.p.pk === "ref" ? [`&(${v.p.r})`]
    : v.p.pk === "arr" ? [`&(${v.p.r})`, v.p.off]
    : die("a table passed to " + name)).join(", ")})`;
  return t.k === "ptr" ? { s: "", t, p: { pk: "heap", ix: s } } : { s, t };
}

// A function's instance for where its pointer arguments point: a pointer
// into the corpus is an index, one at a local a WGSL pointer.
// Its pointer arguments' shapes.
function shape(name: string, ps: (Ptr | undefined)[]): string[] {
  return ps.map((p) => p === undefined || p.pk === "heap" ? "h"
    : p.pk === "ref" ? "r" : p.pk === "arr" ? "a" + p.n
    : die("a table passed to " + name));
}

// A group's kernel copies the run down to the switch on fid; the rest it
// shares.
const GROUPED = ["wg_run", "wg_task", "work_loop", "wg_mine"];

function inst_key(u: Unit, name: string, ps: (Ptr | undefined)[]): string {
  return (GROUPED.includes(name) ? u.pre : "") + name + "|"
    + shape(name, ps).join("");
}

function inst_of(u: Unit, name: string, ps: (Ptr | undefined)[]): string {
  const shape_ = shape(name, ps);
  const key = inst_key(u, name, ps);
  const hit = u.done.get(key);
  if (hit !== undefined) {
    return hit;
  }
  const pre = u.grp === undefined || GROUPED.includes(name) ? u.pre : "c_";
  const inst = pre + name + (shape_.some((s) => s !== "h") ? "_"
    + shape_.join("") : "");
  u.done.set(key, inst);
  u.todo.push([inst, u.fns.get(name)!, ps as Ptr[]]);
  u.insts.set(inst, [u.fns.get(name)!, ps as Ptr[]]);
  return inst;
}

// Stmt
// ====

function stmt(f: Fn, n: N): void {
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "CompoundStmt":
      nest(f, "{", () => xs.forEach((x) => stmt(f, x)));
      return;
    case "DeclStmt":
      xs.forEach((x) => decl(f, x));
      return;
    case "NullStmt":
      return;
    case "BreakStmt":
      emit(f, "break;");
      return;
    case "ContinueStmt":
      emit(f, "continue;");
      return;
    case "ReturnStmt":
      return st_ret(f, xs[0]);
    case "IfStmt":
      return st_if(f, n);
    case "ForStmt":
      return st_loop(f, xs[0], xs[2], xs[3], xs[4]);
    case "WhileStmt":
      return st_loop(f, undefined, xs[xs.length - 2], undefined,
        xs[xs.length - 1]);
    case "DoStmt":
      return st_do(f, xs[0], xs[1]);
    case "SwitchStmt":
      return st_switch(f, n);
  }
  st_expr(f, n);
}

function body(f: Fn, n: N): void {
  (n.kind === "CompoundStmt" ? n.inner ?? [] : [n]).forEach((x) => stmt(f,
    x));
}

// An expression for its effects: no value kept.
function st_expr(f: Fn, n: N): void {
  const xs = n.inner ?? [];
  switch (n.kind) {
    case "ParenExpr":
      return st_expr(f, xs[0]);
    case "ImplicitCastExpr":
    case "CStyleCastExpr":
      if (n.castKind === "ToVoid") {
        return st_expr(f, xs[0]);
      }
      break;
    case "BinaryOperator":
      if (n.opcode === ",") {
        st_expr(f, xs[0]);
        return st_expr(f, xs[1]);
      }
      if (n.opcode === "=") {
        const pl0 = place(f, xs[0]);
        const pl = needs(f.u, xs[1]) && pl0.lk === "heap" ? { ...pl0,
          ix: hold(f, { s: pl0.ix, t: U32 }).s } : pl0;
        return store(f, pl, conv_as(ex(f, xs[1]), pl.t));
      }
      break;
    case "CompoundAssignOperator": {
      const pl = place(f, xs[0]);
      return store(f, pl, set_op(f, n, pl, xs[1]));
    }
    case "UnaryOperator":
      if (n.opcode === "++" || n.opcode === "--") {
        ex_step(f, n);
        return;
      }
      break;
    case "ConditionalOperator": {
      const k = fold(f.u, xs[0]);
      if (k !== null) {
        return st_expr(f, xs[k !== 0n ? 1 : 2]);
      }
      return if_else(f, cond(ex(f, xs[0])), () => st_expr(f, xs[1]),
        () => st_expr(f, xs[2]));
    }
    case "CallExpr": {
      const v = ex(f, n);
      const s = v.p?.pk === "heap" ? v.p.ix : v.s;
      if (new RegExp(`^(c_|${f.u.pre}|atomic)\\w*\\(`).test(s)) {
        emit(f, s + ";");
      }
      return;
    }
  }
  const v = ex(f, n);
  if (new RegExp(`\\b(c_|${f.u.pre})\\w+\\(|\\batomic\\w+\\(`).test(v.s)) {
    emit(f, `_ = ${val(v)};`);
  }
}

function st_ret(f: Fn, x?: N): void {
  if (x === undefined) {
    return emit(f, "return;");
  }
  if (f.ret.k === "void") {
    st_expr(f, x);
    return emit(f, "return;");
  }
  const v = conv_as(ex(f, x), f.ret);
  emit(f, `return ${v.p === undefined ? val(v) : v.p.pk === "heap" ? v.p.ix
    : die("a pointer returned off the corpus")};`);
}

function st_if(f: Fn, n: N): void {
  const [c, yes, no] = n.inner!;
  const k = fold(f.u, c);
  if (k !== null) {
    const b = k !== 0n ? yes : n.hasElse ? no : undefined;
    if (b !== undefined) {
      nest(f, "{", () => body(f, b));
    }
    return;
  }
  const C = cond(ex(f, c));
  if (n.hasElse) {
    return if_else(f, C, () => body(f, yes), () => body(f, no));
  }
  nest(f, `if (${C}) {`, () => body(f, yes));
}

// for, while: a loop whose test breaks and whose step is its continuing,
// where a continue lands, as in C.
function st_loop(f: Fn, init: N | undefined, c: N | undefined,
  step: N | undefined, b: N): void {
  const has = (x?: N): x is N => x?.kind !== undefined;
  nest(f, "{", () => {
    if (has(init)) {
      stmt(f, init);
    }
    const k = has(c) ? fold(f.u, c) : 1n;
    if (k === 0n) {
      return;
    }
    fueled(f, b, () => {
      if (k === null) {
        nest(f, `if (!(${cond(ex(f, c!))})) {`, () => emit(f, "break;"));
      }
      nest(f, "{", () => body(f, b));
      if (has(step)) {
        nest(f, "continuing {", () => st_expr(f, step));
      }
    });
  });
}

function st_do(f: Fn, b: N, c: N): void {
  const k = fold(f.u, c);
  const turn = (): void => {
    nest(f, "{", () => body(f, b));
    if (k === null || k === 0n) {
      nest(f, "continuing {", () => emit(f, `break if !(${k === 0n ? "false"
        : cond(ex(f, c))});`));
    }
  };
  k === 0n ? nest(f, "loop {", turn) : fueled(f, b, turn);
}

// Does a loop's body poll (err_spun) in its own statements, not in a loop
// inside it?
function polls(n: N): boolean {
  return n.kind === "CallExpr" ? callee(n) === "err_fuel"
    : !["ForStmt", "WhileStmt", "DoStmt"].includes(n.kind)
      && (n.inner ?? []).some(polls);
}

// A loop that does not poll counts its turns and polls every 4096, leaving
// once the bang is over (see FUEL); C's do ... while (0) is no loop.
function fueled(f: Fn, b: N, turn: () => void): void {
  if (polls(b)) {
    return nest(f, "loop {", turn);
  }
  const k = name_new(f, "turns");
  const out = inst_of(f.u, "err_fuel", [undefined, undefined]);
  emit(f, `var ${k}: u32 = 0u;`);
  nest(f, "loop {", () => {
    emit(f, `${k} += 1u;`);
    nest(f, `if ((${k} & 4095u) == 0u && ${out}(0u, ${k})) {`, () =>
      emit(f, "break;"));
    turn();
  });
}

// A switch: labels grouped, and a group that can fall through runs the
// next group's statements after its own, as C falls into them. In a group's
// copy of the run, a switch on fid keeps the group's labels alone.
function st_switch(f: Fn, n: N): void {
  const [c, b] = n.inner!;
  const sel = ex(f, c);
  const t = sel.t;
  if (t.k !== "int" || t.w === 64) {
    return die("a switch on a " + t.k);
  }
  const grp = f.name.startsWith(f.u.pre) && var_of(c) === "fid" ? f.u.grp
    : undefined;
  const groups: { labels: string[]; body: N[] }[] = [];
  let cur: { labels: string[]; body: N[] } | null = null;
  for (let s of b.inner ?? []) {
    while (s.kind === "CaseStmt" || s.kind === "DefaultStmt") {
      if (cur === null || cur.body.length > 0) {
        cur = { labels: [], body: [] };
        groups.push(cur);
      }
      const k = s.kind === "DefaultStmt" ? null : fold(f.u, s.inner![0])
        ?? die("a case that does not fold");
      if (k === null || grp === undefined || grp.has(Number(k))) {
        cur.labels.push(k === null ? "default" : lit(t, k).s);
      }
      s = s.inner![s.inner!.length - 1];
    }
    (cur ?? die("a statement before a switch's first case")).body.push(s);
  }
  nest(f, `switch (${val(sel)}) {`, () => {
    groups.forEach((g, i) => g.labels.length > 0 && nest(f,
      `case ${g.labels.join(", ")}: {`, () => {
      for (let j = i; j < groups.length; j += 1) {
        groups[j].body.forEach((x) => stmt(f, x));
        if (!falls(groups[j].body)) {
          break;
        }
      }
    }));
    if (!groups.some((g) => g.labels.includes("default"))) {
      nest(f, "default: {", () => {});
    }
  });
}

// The variable an expression reads, if it is one.
function var_of(n: N): string | undefined {
  return n.kind === "DeclRefExpr" ? n.referencedDecl?.name
    : n.kind === "ImplicitCastExpr" ? var_of(n.inner![0]) : undefined;
}

// Can control run past the last statement?
function falls(xs: N[]): boolean {
  const ys = xs.filter((x) => x.kind !== "NullStmt");
  const last = ys[ys.length - 1];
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

function decl(f: Fn, d: N): void {
  if (d.kind === "RecordDecl" || d.kind === "TypedefDecl") {
    return;
  }
  if (d.kind !== "VarDecl" || d.storageClass === "static") {
    return die("a local declaration it does not know in " + f.name);
  }
  const t = ty_of(f.u, d.type);
  const init = d.init !== undefined ? d.inner![0] : undefined;
  if (t.k === "ptr") {
    const p = init !== undefined ? ex(f, init).p
      ?? die("a pointer from a non-pointer") : { pk: "heap", ix: "0u" } as Ptr;
    const name = name_new(f, d.name);
    f.locals.set(d.id, { name, t });
    if (p.pk === "heap") {
      emit(f, `var ${name}: u32 = ${p.ix};`);
    } else {
      f.alias.set(name, hold(f, { s: "", t, p }).p!);
    }
    return;
  }
  const x = init === undefined ? "" : " = " + (init.kind === "InitListExpr"
    ? init_list(f, t, init) : val(conv_as(ex(f, init), t)));
  const name = name_new(f, d.name);
  f.locals.set(d.id, { name, t });
  emit(f, `var ${name}: ${ty_wgsl(t)}${x};`);
}

function init_list(f: Fn, t: Ty, n: N): string {
  const vs = ex_list(f, n.inner ?? []);
  const as = (v: Val, ft: Ty): string => v.p === undefined
    ? val(conv_as(v, ft)) : v.p.pk === "heap" ? v.p.ix
    : die("a pointer off the corpus in a record");
  if (t.k === "rec" && t.union) {
    const ft = t.fs.find((x) => x.name === n.field?.name)?.t
      ?? die("a union initialized by a member it cannot find");
    const x = as(vs[0], ft);
    return ft.k === "f32" || ft.k === "int" && ft.s ? `bitcast<u32>(${x})` : x;
  }
  if (t.k === "rec") {
    return `${ty_wgsl(t)}(${t.fs.map((fl, i) => i < vs.length ? as(vs[i],
      fl.t) : zero(fl.t)).join(", ")})`;
  }
  if (t.k === "arr") {
    return `${ty_wgsl(t)}(${[...Array(t.n)].map((_, i) => i < vs.length
      ? as(vs[i], t.of) : zero(t.of)).join(", ")})`;
  }
  return die("an initializer list for a " + t.k);
}

function zero(t: Ty): string {
  return t.k === "bool" ? "false" : t.k === "f32" ? "0.0" : t.k === "ptr"
    ? "0u" : t.k === "int" ? (t.w === 64 ? "vec2<u32>(0u)" : t.s ? "0i" : "0u")
    : `${ty_wgsl(t)}()`;
}

// Emit
// ====

function fn_emit(u: Unit, inst: string, d: N, ps: (Ptr | undefined)[])
  : string {
  const f = fn_of(u, inst, d);
  const { params, copies } = fn_params(f, d, ps);
  fn_body(f, d);
  return `fn ${inst}(${params.join(", ")})${f.ret.k === "void" ? ""
    : " -> " + ty_wgsl(f.ret)} {\n${[...copies, ...render(f.out, "  ")]
    .join("\n")}\n}\n`;
}

function fn_of(u: Unit, inst: string, d: N): Fn {
  const ft: string = d.type.qualType;
  return fn_new(u, inst, ty_str(u, ft.slice(0, ft.indexOf("(")).trim()));
}

// Its parameters in WGSL, and the copies that make its values variables.
function fn_params(f: Fn, d: N, ps: (Ptr | undefined)[])
  : { params: string[]; copies: string[] } {
  const u = f.u;
  const params: string[] = [];
  const copies: string[] = [];
  d.inner!.filter((x) => x.kind === "ParmVarDecl").forEach((p, i) => {
    const t = ty_of(u, p.type);
    const name = name_new(f, p.name ?? "p");
    const sh = ps[i];
    f.locals.set(p.id, { name, t });
    if (t.k === "ptr" && sh !== undefined && sh.pk !== "heap") {
      const el = ty_wgsl(t.to);
      if (sh.pk === "ref") {
        params.push(`${name}: ptr<function, ${el}>`);
        f.alias.set(name, { pk: "ref", r: `(*${name})` });
      } else if (sh.pk === "arr") {
        params.push(`${name}: ptr<function, array<${el}, ${sh.n}>>`,
          `${name}_o: u32`);
        f.alias.set(name, { pk: "arr", r: `(*${name})`, off: `${name}_o`,
          n: sh.n });
      }
      return;
    }
    params.push(`${name}_a: ${ty_wgsl(t)}`);
    copies.push(`  var ${name} = ${name}_a;`);
  });
  return { params, copies };
}

// Its body, ending in a return when it returns a value.
function fn_body(f: Fn, d: N): void {
  const b = d.inner!.find((x) => x.kind === "CompoundStmt")!;
  body(f, b);
  const last = (b.inner ?? []).filter((x) => x.kind !== "NullStmt").pop();
  if (f.ret.k !== "void" && last?.kind !== "ReturnStmt") {
    emit(f, `return ${zero(f.ret)};`);
  }
}

// The device program: the functions the plan, the packing and the window
// reach and the records the rounds pass by value; its run, with the
// functions only it reaches; and TAB's words. The run is one kernel of
// every fid, or with gs, the groups of fids of Direct3D's program
// (webgpu_page), a kernel a group, run_0.., and for one group a copy made
// to inline within BUDGET (run_d3d). With like, TAB goes on from like's,
// its tables where like's run reads them.
type Device = { code: string; run: string; tab: number[];
  tabs: Map<string, number> };

function device_of(ast: N, helpers: string, gs?: Set<number>[],
  like?: Device): Device {
  const u = { ...unit_new(ast), ...like && { tab: like.tab,
    tabs: like.tabs } };
  ["wg_plan", "wg_packs", "wg_window"].forEach((f) =>
    inst_of(u, f, []));
  inst_of(u, "err_fuel", [undefined, undefined]);
  const fns = translated(u);
  const kernels = (grps: (Set<number> | undefined)[]): string => {
    const v: Unit = { ...u, done: new Map(u.done), todo: [],
      insts: new Map(u.insts) };
    const all = new Map(fns);
    const es = grps.map((grp, g) => {
      const w: Unit = { ...v, pre: grp ? `g${g}_` : "c_", grp };
      const run = inst_of(w, "wg_run", []);
      translated(w, all);
      return ["@compute @workgroup_size(64)",
        `fn run_${g}(@builtin(global_invocation_id) g: vec3<u32>) {`,
        `  ${run}(0u, g.x);`, "}"].join("\n");
    });
    return [...es, ...[...all.values()].slice(fns.size)].join("\n");
  };
  const copy = (): string => {
    const d: Unit = { ...u, done: new Map(), todo: [], insts: new Map(),
      mach: new Set(), marked: new Set(), pre: "d_" };
    inst_of(d, "wg_run", []);
    return run_d3d(d, helpers, translated(d));
  };
  const run = gs?.length === 1 ? copy() : kernels(gs ?? [undefined]);
  const recs = [...u.recs.keys()].map((id) => ty_rec(u, id)).filter((t) =>
    t.k === "rec" && !t.union && t.fs.length > 0).map((t) => t.k === "rec"
    ? `struct ${ty_wgsl(t)} { ${t.fs.map((x) => `f_${x.name}: `
      + ty_wgsl(x.t)).join(", ")} }\n` : "");
  return { code: recs.join("") + [...fns.values()].join("\n"), run,
    tab: u.tab, tabs: u.tabs };
}

// Its functions translated, by instance.
function translated(u: Unit, fns = new Map<string, string>())
  : Map<string, string> {
  while (u.todo.length > 0) {
    const [inst, d, ps] = u.todo.pop()!;
    fns.set(inst, fn_emit(u, inst, d, ps));
  }
  return fns;
}

// Direct3D
// ========

// Direct3D's compilers (DXC, FXC) inline every call, and compile about
// 0.1 ms a line of the result (Chrome on Windows, an RTX 3050): the spins
// the Bend compiler fuses call each other from many places, and Bendcraft's
// run, 21 thousand lines of WGSL, is 160 million inlined. run_d3d runs a
// copy of wg_run's functions (d_) made to inline within BUDGET lines. First
// a function calls a callee it calls twice or more from one place: its body
// becomes states of a loop of its own, and a call sets the callee's
// arguments and the state to come back to and jumps to the state that calls
// it (merges). Then, if still past BUDGET, the functions that blow it up
// run once, as states of one loop: their locals live in frames of their
// own (WGSL has no recursion, so each runs one call at a time), a call
// sets its parameters and the state to come back to and jumps to its first
// state, a return jumps back, and a pointer into the caller's locals is
// copied in and out (machine). Direct3D's program compiles the copy when
// its run is one group (device_of). Within 175 thousand lines, DXC -O3 on a Mac (four times the pace above) compiles
// Slash Boss's merges in 6.2 s and Bendcraft's machine in 21 s; within 50
// thousand every function of Bendcraft was a state, 22 thousand calls into
// states a pixel where 175 thousand leaves a thousand.
const BUDGET = 175000;
const CALL = 6;
const BASE = "        ";

// A function of run_d3d: its variables' prefix, first state, parameters,
// statements with its calls, and variables with their WGSL types.
type Mfn = { pre: string; entry: number; params: MPar[]; ret: Ty;
  body: Stm[]; calls: Call[]; vars: Map<string, string> };

type MPar = { name: string; t: string; k: "val" | "ref" | "arr" };

type St = { id: number; lines: string[] };

// Where a state's code goes on: the state, the indent, and the switches it
// is inside there (whose break is its own).
type Cur = { st: St; ind: string; nat: number[] };

// Where a break or continue lands: its switch or loop, and the state after
// it, made when first needed; nat once a break stayed in the switch's state.
type Tgt = { id: number; st: () => number; nat?: boolean };

type Cx = { brk?: Tgt; cnt?: Tgt };

// A callee called from one place: its state, the variables of its
// arguments and of what it returns, and of the state to come back to.
type Nat = { st: St; args: string[]; res: string; k: string };

// A loop of states: its functions (none when local, a merged function's
// own), its callees called from one place and their variables, the
// function being taken apart and its variables' renaming.
type Mx = { u: Unit; fns: Map<string, Mfn>; sts: St[]; ids: number;
  fn: Mfn; rn: (l: string) => string; hot: WeakMap<Stm, boolean>;
  local: boolean; nats: Map<string, Nat>; vars: Map<string, string> };

// Each function's lines once every call in it is inlined, and whom it
// calls, a callee once a site: WGSL has no recursion, so the calls form a
// DAG.
function inlining(src: string): { size: (f: string, own?: boolean) => number;
  calls: Map<string, string[]> } {
  const body = new Map(src.split(/^(?=fn \w+\()/m).map((b): [string, string] =>
    [/^fn (\w+)/.exec(b)?.[1] ?? "", b]));
  const calls = new Map([...body].map(([f, b]): [string, string[]] => [f,
    [...b.slice(b.indexOf("{")).matchAll(/\b(\w+)\(/g)].map((m) => m[1])
      .filter((c) => c !== f && body.has(c))]));
  const memo = new Map<string, number>();
  const size = (f: string, own = false): number => {
    if (own) {
      return body.get(f)!.split("\n").length;
    }
    const n = memo.get(f) ?? calls.get(f)!.reduce((a, c) => a + size(c),
      size(f, true));
    memo.set(f, n);
    return n;
  };
  return { size, calls };
}

// The callees each function calls from one place while wg_run inlines
// past BUDGET lines: one at a time, of those a function calls twice or
// more, the one that saves the most lines a call it merges, the largest.
function merges(src: string, root: string, own: (f: string) => boolean)
  : Map<string, Set<string>> {
  const { size, calls } = inlining(src);
  const order: string[] = [];
  const n = new Map<string, Map<string, number>>();
  const walk = (f: string): void => {
    if (!n.has(f)) {
      n.set(f, new Map());
      calls.get(f)!.forEach((c) => {
        walk(c);
        n.get(f)!.set(c, (n.get(f)!.get(c) ?? 0) + 1);
      });
      order.push(f);
    }
  };
  walk(root);
  const out = new Map<string, Set<string>>();
  for (;;) {
    const big = new Map<string, number>();
    order.forEach((f) => big.set(f, [...n.get(f)!].reduce((a, [c, k]) =>
      a + big.get(c)! * (out.get(f)?.has(c) ? 1 : k), size(f, true))));
    const all = order.flatMap((f) => [...n.get(f)!].filter(([c, k]) => k > 1
      && own(c) && !out.get(f)?.has(c)).map(([c]) => [f, c]));
    if (big.get(root)! <= BUDGET || all.length === 0) {
      return out;
    }
    const [f, c] = all.reduce((a, b) => big.get(b[1])! > big.get(a[1])! ? b
      : a);
    out.set(f, new Set([...out.get(f) ?? [], c]));
  }
}

// A function whose calls to `to` are each made from one place: its body
// the states of a loop of its own.
function fn_merged(u: Unit, inst: string, to: Set<string>): string {
  const [d, ps] = u.insts.get(inst)!;
  const f = fn_of(u, inst, d);
  const { params, copies } = fn_params(f, d, ps);
  const g = fn_marked(f, d, to, "", []);
  const mx: Mx = { u, fns: new Map(), sts: [], ids: 0, fn: g, rn: (l) => l,
    hot: new WeakMap(), local: true, nats: new Map(), vars: new Map() };
  const e = part(mx, g.body, {}, { st: st_new(mx), ind: BASE, nat: [] });
  if (e !== null && f.ret.k === "void") {
    put(e, "return;");
  }
  return [`fn ${inst}(${params.join(", ")})${f.ret.k === "void" ? ""
    : " -> " + ty_wgsl(f.ret)} {`, ...copies,
    ...[...g.vars, ...mx.vars].map(([n, t]) => `  var ${n}: ${t};`),
    "  var pc = 1u;",
    "  var turns = 0u;",
    "  loop {",
    "    turns += 1u;",
    "    if ((turns & 4095u) == 0u && c_err_fuel(0u, turns)) {",
    `      return${f.ret.k === "void" ? "" : " " + zero(f.ret)};`,
    "    }",
    ...pick(mx.sts, "    "),
    "  }",
    "}", ""].join("\n");
}

// Its body with its calls to `to` marked, and its variables: its locals,
// the calls' results, and the parameters given.
function fn_marked(f: Fn, d: N, to: Set<string>, pre: string,
  params: MPar[]): Mfn {
  const u = f.u;
  f.calls = [];
  f.to = to;
  u.marked = new Set([...to].map((i) => u.insts.get(i)![0].name));
  fn_body(f, d);
  u.marked = new Set();
  const vars = new Map(params.flatMap((p): [string, string][] => p.k === "arr"
    ? [[p.name, p.t], [p.name + "_o", "u32"]] : [[p.name, p.t]]));
  const walk = (xs: Stm[]): void => xs.forEach((s) => {
    if ("line" in s) {
      const m = /^(?:var|let) (\w+): ([^=;]+?)(?: = .*)?;$/.exec(s.line);
      if (m !== null) {
        vars.set(m[1], m[2]);
      }
    } else {
      walk([...s.kids, ...s.alt ?? []]);
    }
  });
  walk(f.out);
  f.calls.filter((c) => c.dest !== "").forEach((c) => vars.set(c.dest,
    ty_wgsl(c.t)));
  return { pre, entry: 0, params, ret: f.ret, body: f.out, calls: f.calls,
    vars };
}

// The functions run_d3d runs as states: none while wg_run inlines within
// BUDGET lines, else wg_run and, a few at a time, the ones that save the
// most lines a function they add, a call into states costing CALL lines.
// A caller of one is one too, since its own calls would inline it whole;
// the helpers never are. Weighing a function by its copies once all is
// inlined, as a guess at how often it runs, took 79 functions and 380
// calls a pixel into states for Bendcraft within 150 thousand lines where
// counting them took 67 and 164 (a CPU build's profile of a frame).
function machine(src: string, root: string, own: (f: string) => boolean)
  : string[] {
  const { size, calls } = inlining(src);
  const order: string[] = [];
  const up = new Map<string, Set<string>>();
  const walk = (f: string): void => {
    if (!up.has(f)) {
      up.set(f, new Set());
      calls.get(f)!.forEach((c) => {
        walk(c);
        up.get(c)!.add(f);
      });
      order.push(f);
    }
  };
  walk(root);
  const total = (m: Set<string>): number => {
    const cost = new Map<string, number>();
    order.forEach((f) => cost.set(f, calls.get(f)!.reduce((a, c) =>
      a + (m.has(c) ? CALL : cost.get(c)!), size(f, true))));
    return [...m].reduce((a, f) => a + cost.get(f)!, 0);
  };
  const m = new Set(size(root) > BUDGET ? [root] : []);
  let t = total(m);
  while (t > BUDGET && order.some((f) => !m.has(f) && own(f))) {
    let best = { rate: -Infinity, fs: new Set<string>(), t };
    order.filter((f) => !m.has(f) && own(f)).forEach((f) => {
      const fs = new Set<string>();
      const go = (x: string): void => {
        if (!m.has(x) && !fs.has(x)) {
          fs.add(x);
          up.get(x)!.forEach(go);
        }
      };
      go(f);
      const t2 = total(new Set([...m, ...fs]));
      const rate = (t - t2) / fs.size;
      if (rate > best.rate) {
        best = { rate, fs, t: t2 };
      }
    });
    best.fs.forEach((f) => m.add(f));
    t = best.t;
  }
  return [...m];
}

// run_d3d, and the functions of Direct3D's copy, merged, with the machine's
// frames.
function run_d3d(u: Unit, helpers: string, fns: Map<string, string>)
  : string {
  const root = u.pre + "wg_run";
  const own = (f: string): boolean => u.insts.has(f);
  const src = (): string => helpers + [...fns.values()].join("\n");
  merges(src(), root, own).forEach((to, f) => fns.set(f, fn_merged(u, f, to)));
  translated(u, fns);
  machine(src(), root, own).forEach((f) => u.mach.add(f));
  const code = (decls: string[], run: string[]): string => [...fns.values(),
    ...decls, "@compute @workgroup_size(64)",
    "fn run_d3d(@builtin(global_invocation_id) g: vec3<u32>) {", ...run,
    "}", ""].join("\n");
  if (u.mach.size === 0) {
    return code([], [`  ${root}(0u, g.x);`]);
  }
  const mx: Mx = { u, fns: new Map(), sts: [], ids: 0, fn: undefined!,
    rn: (l) => l, hot: new WeakMap(), local: false, nats: new Map(),
    vars: new Map() };
  [...u.mach].forEach((f, i) => mx.fns.set(f, fn_mach(u, f, "m" + i + "_")));
  translated(u, fns);
  mx.fns.forEach((g) => g.entry = st_new(mx).id);
  mx.fns.forEach((g) => {
    mx.fn = g;
    mx.rn = (l) => l.replace(/(?<![\w.])[A-Za-z_]\w*/g, (x) => g.vars.has(x)
      ? g.pre + x : x);
    const e = part(mx, g.body, {}, { st: mx.sts[g.entry - 1], ind: BASE,
      nat: [] });
    if (e !== null) {
      go_to(e, g.pre + "ret");
    }
  });
  const w = mx.fns.get(root)!;
  const pin: [string, string][] = [[w.pre + w.params[0].name, "0u"],
    [w.pre + w.params[1].name, "g.x"], [w.pre + "ret", "0u"]];
  const fr = frames(mx, root, pin.map(([x]) => x));
  return code(fr.decls, [...fr.locals,
    ...pin.map(([x, v]) => `  ${fr.at(x)} = ${v};`),
    `  var pc = ${w.entry}u;`,
    "  var turns = 0u;",
    "  loop {",
    "    turns += 1u;",
    "    if (pc == 0u || ((turns & 4095u) == 0u && c_err_fuel(0u, turns))) {",
    "      break;",
    "    }",
    ...pick(mx.sts, "    "),
    "    pc = 0u;",
    "  }"]);
}

// The machine's variables. One that two states use lives in a slot of a
// private array of its type, indexed past NZ so that no compiler keeps it
// in a register across the loop (DXC took 16 s over nbody's machine with a
// variable a slot, 3.7 s with arrays); the rest are a state's locals. A
// state loads the slots it reads before it sets them, and stores a slot
// where it writes its variable: a store at each jump of all a state sets
// wrote a callee's stale arguments over those of its sibling, whose slots
// are the same. A function's slots come past those of every function that
// calls it, so functions never running at once share theirs; the callees'
// arguments come last. A state's locals are renamed to variables of their
// type that all states share (DXC's mem2reg took half of 22 s over the
// 9748 locals of Bendcraft's machine, whose states use 296 at most).
function frames(mx: Mx, root: string, pin: string[])
  : { decls: string[]; locals: string[]; at: (x: string) => string } {
  const ty = new Map(mx.vars);
  const owner = new Map<string, Mfn | null>([...mx.vars.keys()].map((x) =>
    [x, null]));
  mx.fns.forEach((g) => [...g.vars, ["ret", "u32"], ...g.ret.k === "void"
    ? [] : [["res", ty_wgsl(g.ret)]]].forEach(([n, t]) => {
    ty.set(g.pre + n, t);
    owner.set(g.pre + n, g);
  }));
  const ids = (l: string): string[] => (l.match(/(?<![\w.])[A-Za-z_]\w*/g)
    ?? []).filter((x) => ty.has(x));
  const writes = (l: string): string[] => [/^\s*(\w+)(?:\[[^\]]*\]|\.\w+)* = /
    .exec(l)?.[1], ...[...l.matchAll(/&\(?(\w+)/g)].map((m) => m[1])]
    .filter((x): x is string => x !== undefined && ty.has(x));
  // Each state's variables, and whether it sets one whole before all else,
  // so that its slot needs no load.
  const use = mx.sts.map((st) => {
    const first = new Map<string, boolean>();
    let out = false;
    st.lines.forEach((l) => {
      const w = /^(\s*)(\w+) = (.*);$/.exec(l);
      const whole = w !== null && ty.has(w[2]) ? w[2] : undefined;
      ids(whole !== undefined ? w![3] : l).forEach((x) => first.has(x)
        || first.set(x, false));
      if (whole !== undefined) {
        first.has(whole) || first.set(whole, w![1] === BASE && !out);
      }
      out ||= /^\s*pc = /.test(l);
    });
    return first;
  });
  const states = new Map<string, number>();
  use.forEach((first) => first.forEach((_, x) => states.set(x,
    (states.get(x) ?? 0) + 1)));
  const slotted = new Set([...pin.filter((x) => ty.has(x)), ...[...states]
    .filter(([, n]) => n > 1).map(([x]) => x)]);
  const kinds = new Map<string, number>();
  const kind = (x: string): number => kinds.get(ty.get(x)!)
    ?? (kinds.set(ty.get(x)!, kinds.size), kinds.size - 1);
  const size = new Map<Mfn | null, number[]>();
  const slot = new Map<string, [number, number]>();
  slotted.forEach((x) => {
    const k = kind(x);
    const n = size.get(owner.get(x)!) ?? [];
    slot.set(x, [k, n[k] ?? 0]);
    n[k] = (n[k] ?? 0) + 1;
    size.set(owner.get(x)!, n);
  });
  const order: Mfn[] = [];
  const seen = new Set<Mfn>();
  const walk = (g: Mfn): void => {
    if (!seen.has(g)) {
      seen.add(g);
      g.calls.filter((c) => mx.fns.has(c.inst)).forEach((c) =>
        walk(mx.fns.get(c.inst)!));
      order.push(g);
    }
  };
  walk(mx.fns.get(root)!);
  const off = new Map<Mfn | null, number[]>();
  const top: number[] = [];
  order.reverse().forEach((g) => {
    const o = off.get(g) ?? [];
    off.set(g, o);
    const end = [...kinds.values()].map((k) => (o[k] ?? 0)
      + (size.get(g)?.[k] ?? 0));
    end.forEach((v, k) => top[k] = Math.max(top[k] ?? 0, v));
    g.calls.filter((c) => mx.fns.has(c.inst)).forEach((c) => {
      const to = off.get(mx.fns.get(c.inst)!) ?? [];
      end.forEach((v, k) => to[k] = Math.max(to[k] ?? 0, v));
      off.set(mx.fns.get(c.inst)!, to);
    });
  });
  off.set(null, top);
  const at = (x: string): string => `FR${slot.get(x)![0]}[${
    (off.get(owner.get(x)!)![slot.get(x)![0]] ?? 0) + slot.get(x)![1]}u + NZ]`;
  const ind = (l: string): string => /^\s*/.exec(l)![0];
  const pool = new Map<string, number>();
  mx.sts.forEach((st, i) => {
    const put = new Map<number, string[]>();
    const add = (j: number, xs: string[], d: string): void => {
      put.set(j, [...put.get(j) ?? [], ...xs.map((x) =>
        `${d}${at(x)} = ${x};`)]);
    };
    st.lines.forEach((l, j) => {
      const w = writes(l).filter((x) => slot.has(x));
      if (w.length > 0 && l.endsWith("{")) {
        const end = st.lines.findIndex((m, k) => k > j && m === ind(l) + "}");
        add(j, w, ind(l) + "  ");
        st.lines.slice(j, end).forEach((m, k) => m === ind(l) + "} else {"
          && add(j + k, w, ind(l) + "  "));
        add(end, w, ind(l));
      } else if (w.length > 0) {
        add(j, w, ind(l));
      }
    });
    const n = new Map<string, number>();
    const nm = new Map([...use[i].keys()].map((x): [string, string] => {
      const t = ty.get(x)!;
      n.set(t, (n.get(t) ?? 0) + 1);
      pool.set(t, Math.max(pool.get(t) ?? 0, n.get(t)!));
      return [x, `L${[...pool.keys()].indexOf(t)}_${n.get(t)! - 1}`];
    }));
    st.lines = [...[...use[i]].filter(([x, f]) => slot.has(x) && !f)
      .map(([x]) => `${BASE}${nm.get(x)} = ${at(x)};`),
    ...st.lines.flatMap((l, j) => [l, ...put.get(j) ?? []]).map((l) =>
      l.replace(/(?<![\w.])[A-Za-z_]\w*/g, (x) => nm.get(x) ?? x))];
  });
  const n = (k: number): number => Math.max(1, (top[k] ?? 0)
    + (size.get(null)?.[k] ?? 0));
  return { decls: [...kinds].map(([t, k]) =>
    `var<private> FR${k}: array<${t}, ${n(k)}>;`), at,
    locals: [...pool].flatMap(([t, m], k) => [...Array(m).keys()].map((j) =>
      `  var L${k}_${j}: ${t};`)) };
}

// A function of run_d3d as the translation gives it, its calls into
// run_d3d marked, its pointer parameters copies of its own.
function fn_mach(u: Unit, inst: string, pre: string): Mfn {
  const [d, ps] = u.insts.get(inst)!;
  const f = fn_of(u, inst, d);
  const params: MPar[] = [];
  d.inner!.filter((x) => x.kind === "ParmVarDecl").forEach((p, i) => {
    const t = ty_of(u, p.type);
    const name = name_new(f, p.name ?? "p");
    const sh = ps[i];
    f.locals.set(p.id, { name, t });
    if (t.k === "ptr" && sh?.pk === "ref") {
      params.push({ name, t: ty_wgsl(t.to), k: "ref" });
      f.alias.set(name, { pk: "ref", r: name });
    } else if (t.k === "ptr" && sh?.pk === "arr") {
      params.push({ name, t: `array<${ty_wgsl(t.to)}, ${sh.n}>`, k: "arr" });
      f.alias.set(name, { pk: "arr", r: name, off: name + "_o", n: sh.n });
    } else {
      params.push({ name, t: ty_wgsl(t), k: "val" });
    }
  });
  return fn_marked(f, d, u.mach, pre, params);
}

// A declaration made an assignment: its variable is the loop's.
function mach_line(l: string): string {
  const m = /^(?:var|let) (\w+): ([^=;]+?)(?: = (.*))?;$/.exec(l);
  return m === null ? l : `${m[1]} = ${m[3] ?? m[2] + "()"};`;
}

// The states' code picked by a switch on pc, the last state its default.
// DXC compiled Bendcraft's machine in 22 s so, in 109 s picked by a tree of
// ifs; Metal, which never runs this copy, hung on a switch in the loop.
function pick(sts: St[], ind: string): string[] {
  return [`${ind}switch pc {`, ...sts.flatMap((st, i) => [i < sts.length - 1
    ? `${ind}  case ${st.id}u: {` : `${ind}  default: {`,
  ...st.lines.map((l) => ind + "    " + l.slice(BASE.length)), `${ind}  }`]),
  `${ind}}`];
}

function st_new(mx: Mx): St {
  const st = { id: mx.sts.length + 1, lines: [] };
  mx.sts.push(st);
  return st;
}

function put(c: Cur, line: string): void {
  c.st.lines.push(c.ind + line);
}

function go_to(c: Cur, pc: string | number): null {
  put(c, `pc = ${typeof pc === "number" ? pc + "u" : pc};`);
  put(c, "continue;");
  return null;
}

// Must it be taken apart into states: does it call into run_d3d, return,
// or break or continue out of itself?
function hot(mx: Mx, s: Stm, loops = 0, sws = 0): boolean {
  const top = loops + sws === 0;
  const hit = top ? mx.hot.get(s) : undefined;
  if (hit !== undefined) {
    return hit;
  }
  const lp = "open" in s && s.open === "loop {" ? loops + 1 : loops;
  const sw = "open" in s && s.open.startsWith("switch ") ? sws + 1 : sws;
  const l = "line" in s ? s.line : "";
  const h = "line" in s ? l.startsWith("@call ")
    || !mx.local && l.startsWith("return")
    || l === "break;" && top || (l === "continue;" || l.startsWith("break if "))
    && loops === 0 : [...s.kids, ...s.alt ?? []].some((k) => hot(mx, k, lp,
    sw));
  if (top) {
    mx.hot.set(s, h);
  }
  return h;
}

// Its statements from c on: where what follows them goes on, or null when
// nothing does.
function part(mx: Mx, xs: Stm[], cx: Cx, c: Cur | null): Cur | null {
  for (const s of xs) {
    if (c === null) {
      return null;
    }
    c = part1(mx, s, cx, c);
  }
  return c;
}

function part1(mx: Mx, s: Stm, cx: Cx, c: Cur): Cur | null {
  if (!hot(mx, s)) {
    c.st.lines.push(...render([s], c.ind, (l) => mx.rn(mach_line(l))));
    return c;
  }
  if ("line" in s) {
    return part_line(mx, s.line, cx, c);
  }
  return s.open === "{" ? part(mx, s.kids, cx, c) : s.open === "loop {"
    ? part_loop(mx, s, cx, c) : s.open.startsWith("switch ")
    ? part_switch(mx, s, cx, c) : s.open.startsWith("if ")
    ? part_if(mx, s, cx, c) : die("a block it cannot take apart: " + s.open);
}

function part_line(mx: Mx, l: string, cx: Cx, c: Cur): Cur | null {
  const g = mx.fn;
  if (l.startsWith("@call ")) {
    return part_call(mx, g.calls[Number(l.slice(6))], c);
  }
  if (l.startsWith("return")) {
    const x = l.slice(6, -1).trim();
    if (x !== "") {
      put(c, `${g.pre}res = ${mx.rn(x)};`);
    }
    return go_to(c, g.pre + "ret");
  }
  if (l === "break;" && c.nat.includes(cx.brk!.id)) {
    cx.brk!.nat = true;
    put(c, "break;");
    return null;
  }
  if (l === "break;" || l === "continue;") {
    return go_to(c, (l === "break;" ? cx.brk! : cx.cnt!).st());
  }
  if (l.startsWith("break if ")) {
    put(c, `if (${mx.rn(l.slice(9, -1))}) {`);
    go_to({ ...c, ind: c.ind + "  " }, cx.brk!.st());
    put(c, "}");
    return c;
  }
  put(c, mx.rn(mach_line(l)));
  return c;
}

// A call: the arguments into the callee's parameters, the state after it
// its return's, then what it returns and its pointers' copies back.
function part_call(mx: Mx, k: Call, c: Cur): Cur {
  const g = mx.fns.get(k.inst);
  if (g === undefined) {
    return part_nat(mx, k, c);
  }
  const back: string[] = [];
  g.params.forEach((p, i) => {
    const v = k.args[i];
    const to = g.pre + p.name;
    if (p.k === "val") {
      put(c, `${to} = ${mx.rn(v.p?.pk === "heap" ? v.p.ix : val(v))};`);
    } else if (v.p?.pk === "ref" || v.p?.pk === "arr") {
      put(c, `${to} = ${mx.rn(v.p.r)};`);
      if (v.p.pk === "arr") {
        put(c, `${to}_o = ${mx.rn(v.p.off)};`);
      }
      back.push(`${mx.rn(v.p.r)} = ${to};`);
    } else {
      die("a pointer argument off the frame for " + k.inst);
    }
  });
  const r = st_new(mx);
  put(c, `${g.pre}ret = ${r.id}u;`);
  go_to(c, g.entry);
  const n: Cur = { st: r, ind: BASE, nat: [] };
  if (k.dest !== "") {
    put(n, `${mx.rn(k.dest)} = ${g.pre}res;`);
  }
  back.forEach((l) => put(n, l));
  return n;
}

// A call through its callee's one place: the arguments into its
// variables, pointers' copies in and out.
function part_nat(mx: Mx, k: Call, c: Cur): Cur {
  const n = nat_of(mx, k.inst);
  const back: string[] = [];
  k.args.forEach((v, i) => {
    const a = n.args[i];
    if (v.p?.pk === "ref" || v.p?.pk === "arr") {
      put(c, `${a} = ${mx.rn(v.p.r)};`);
      if (v.p.pk === "arr") {
        put(c, `${a}_o = ${mx.rn(v.p.off)};`);
      }
      back.push(`${mx.rn(v.p.r)} = ${a};`);
    } else {
      put(c, `${a} = ${mx.rn(v.p?.pk === "heap" ? v.p.ix : val(v))};`);
    }
  });
  const r = st_new(mx);
  put(c, `${n.k} = ${r.id}u;`);
  go_to(c, n.st.id);
  const e: Cur = { st: r, ind: BASE, nat: [] };
  if (k.dest !== "") {
    put(e, `${mx.rn(k.dest)} = ${n.res};`);
  }
  back.forEach((l) => put(e, l));
  return e;
}

// A callee's one place, made at its first call: its state calls it and
// goes back.
function nat_of(mx: Mx, inst: string): Nat {
  const got = mx.nats.get(inst);
  if (got !== undefined) {
    return got;
  }
  const [d, ps] = mx.u.insts.get(inst)!;
  const j = mx.nats.size;
  const pars = d.inner!.filter((x) => x.kind === "ParmVarDecl").map((p, i)
    : [Ty, Ptr | undefined] => [ty_of(mx.u, p.type), ps[i]]);
  const ret = fn_of(mx.u, inst, d).ret;
  const n: Nat = { st: st_new(mx), args: pars.map((_, i) => `n${j}_${i}`),
    res: ret.k === "void" ? "" : `n${j}_r`, k: `n${j}_k` };
  mx.nats.set(inst, n);
  const vars = mx.vars;
  pars.forEach(([t, sh], i) => {
    if (t.k === "ptr" && sh?.pk === "arr") {
      vars.set(n.args[i], `array<${ty_wgsl(t.to)}, ${sh.n}>`);
      vars.set(n.args[i] + "_o", "u32");
    } else {
      vars.set(n.args[i], t.k === "ptr" && sh?.pk === "ref" ? ty_wgsl(t.to)
        : ty_wgsl(t));
    }
  });
  vars.set(n.k, "u32");
  if (n.res !== "") {
    vars.set(n.res, ty_wgsl(ret));
  }
  const call = `${inst}(${pars.flatMap(([t, sh], i) => t.k !== "ptr"
    || sh?.pk === "heap" ? [n.args[i]] : sh?.pk === "arr"
    ? [`&${n.args[i]}`, n.args[i] + "_o"] : [`&${n.args[i]}`]).join(", ")})`;
  const c: Cur = { st: n.st, ind: BASE, nat: [] };
  put(c, n.res === "" ? call + ";" : `${n.res} = ${call};`);
  go_to(c, n.k);
  return n;
}

// An if in c's state, its sides there up to a call; a side that went on in
// another state, and the state's own way past the if, meet after it.
function part_if(mx: Mx, s: Blk, cx: Cx, c: Cur)
  : Cur | null {
  const inner = { ...c, ind: c.ind + "  " };
  put(c, mx.rn(s.open));
  const ends = [part(mx, s.kids, cx, inner)];
  if (s.alt !== undefined) {
    put(c, "} else {");
    ends.push(part(mx, s.alt, cx, inner));
  }
  put(c, "}");
  const through = s.alt === undefined || ends.some((e) => e?.st === c.st);
  const away = ends.filter((e): e is Cur => e !== null && e.st !== c.st);
  if (away.length === 0) {
    return through ? c : null;
  }
  const j = st_new(mx);
  away.forEach((e) => go_to(e, j.id));
  if (through) {
    go_to(c, j.id);
  }
  return { st: j, ind: BASE, nat: [] };
}

// A switch in c's state, as an if with a side a case; a break stays a
// break while in the switch's state.
function part_switch(mx: Mx, s: Blk, cx: Cx, c: Cur)
  : Cur | null {
  let j: St | undefined;
  const t: Tgt = { id: mx.ids++, st: () => (j ??= st_new(mx)).id };
  const ci = { ...c, ind: c.ind + "  " };
  const inner = { st: c.st, ind: c.ind + "    ", nat: [...c.nat, t.id] };
  let through = false;
  put(c, mx.rn(s.open));
  for (const k of s.kids) {
    const kk = "open" in k ? k : die("a switch's line outside its cases");
    put(ci, kk.open);
    const e = part(mx, kk.kids, { ...cx, brk: t }, inner);
    if (e !== null && e.st !== c.st) {
      go_to(e, t.st());
    }
    through ||= e?.st === c.st;
    put(ci, "}");
  }
  put(c, "}");
  through ||= t.nat === true;
  if (j === undefined) {
    return through ? c : null;
  }
  if (through) {
    go_to(c, j.id);
  }
  return { st: j, ind: BASE, nat: [] };
}

// A loop: its head a state, its continuing another, the state after it
// where its breaks land.
function part_loop(mx: Mx, s: Blk, cx: Cx, c: Cur)
  : Cur | null {
  const cont = s.kids.find((k) => "open" in k && k.open === "continuing {");
  const h = st_new(mx);
  const back = cont !== undefined ? st_new(mx) : h;
  let x: St | undefined;
  const id = mx.ids++;
  const inner: Cx = { brk: { id, st: () => (x ??= st_new(mx)).id },
    cnt: { id, st: () => back.id } };
  go_to(c, h.id);
  const e = part(mx, s.kids.filter((k) => k !== cont), inner, { st: h,
    ind: BASE, nat: [] });
  if (e !== null) {
    go_to(e, back.id);
  }
  if (cont !== undefined && "open" in cont) {
    const e2 = part(mx, cont.kids, inner, { st: back, ind: BASE, nat: [] });
    if (e2 !== null) {
      go_to(e2, h.id);
    }
  }
  return x === undefined ? null : { st: x, ind: BASE, nat: [] };
}

// Helpers
// =======

// What the translated C calls beyond WGSL's builtins: the corpus's u64
// words, a strong CAS over WGSL's weak one, 64-bit arithmetic, and libm's
// answers where WGSL's builtins give none (pow of a negative base, atan2 at
// the origin). A u64 load reads the mirror, which an atomic's change never
// reaches: the runtime reads such a word by its atomic, or reads its bits
// that no atomic changes (a cell's target, a task's slot), but a clone of
// an array reads what array atomics changed, so a program with them reads
// the corpus.
const HELPERS = (mirror: boolean) => String.raw`
var<private> NZ: u32;

fn ld64(i: u32) -> vec2<u32> {
  return ${mirror ? "vec2<u32>(P[i], P[i + 1u])"
    : "vec2<u32>(atomicLoad(&M[i]), atomicLoad(&M[i + 1u]))"};
}

fn st32(i: u32, v: u32) {
  atomicStore(&M[i], v);
  P[i] = v;
}

fn st64(i: u32, v: vec2<u32>) {
  st32(i, v.x);
  st32(i + 1u, v.y);
}

fn c_cas(i: u32, x: u32, v: u32) -> u32 {
  var turns = 0u;
  loop {
    turns += 1u;
    if ((turns & 4095u) == 0u && c_err_fuel(0u, turns)) {
      return ~x;
    }
    let r = atomicCompareExchangeWeak(&M[i], x, v);
    if (r.exchanged || r.old_value != x) {
      return r.old_value;
    }
  }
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

fn mulhi(a: u32, b: u32) -> u32 {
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
  return vec2<u32>(a.x * b.x, mulhi(a.x, b.x) + a.x * b.y + a.y * b.x);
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

// u32 division through i32's, exact for every u32 (a / 0 is a, a % 0 is
// 0, as WGSL has them): Chrome's Metal lane wraps each u32 division in a
// read of a volatile zero (metal_fix_u32_div_mod, crbug.com/517225032), and
// with it the low word a lane returned read 0 across whole SIMD groups of
// Bendcraft's frame, where Dawn without the workaround was right.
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

fn c_log10(x: f32) -> f32 {
  return log2(x) * 0.30102999566398120;
}

fn c_fmod(x: f32, y: f32) -> f32 {
  return x - y * trunc(x / y);
}

fn c_atan2(y: f32, x: f32) -> f32 {
  let pi = select(0.0, 3.14159265358979, (bitcast<u32>(x) >> 31u) != 0u);
  let s = bitcast<f32>((bitcast<u32>(pi) & 0x7FFFFFFFu)
    | (bitcast<u32>(y) & 0x80000000u));
  return select(atan2(y, x), s, y == 0.0 && x == x);
}

fn c_pow(x: f32, y: f32) -> f32 {
  if (y == 0.0) {
    return 1.0;
  }
  if (x >= 0.0 || x != x) {
    return pow(x, y);
  }
  let odd = trunc(y) == y && c_fmod(y, 2.0) != 0.0;
  let m = pow(-x, y);
  return select(select(bitcast<f32>(0x7FC00000u | NZ), m, trunc(y) == y), -m,
    odd);
}
`;

// Kernels
// =======

// The corpus and its mirror, as long as the buffers bound (they grow,
// gpu_grow; a length fixed in the shader read no faster), and the tables.
const KERNELS = (tab: number) => String.raw`
@group(0) @binding(0) var<storage, read_write> M: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> TAB: array<u32, ${tab}>;
@group(0) @binding(2) var<storage, read_write> P: array<u32>;

@compute @workgroup_size(1)
fn plan() {
  c_wg_plan(0u);
}

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) g: vec3<u32>) {
  c_wg_packs(0u, g.x);
}

@compute @workgroup_size(64)
fn window(@builtin(global_invocation_id) g: vec3<u32>) {
  c_wg_window(0u, g.x);
}
`;

// Glue
// ====

// The host's side, included by the template's Gpu section in a page build
// (BEND_WEBGPU). The device's corpus is a buffer of its own, laid out as
// the host's, so a bang copies its task and arguments in, as an image its
// heap starts with, runs rounds until they stop, and copies the result out
// of R, where the rounds packed it, into the host's heap (a result of words
// alone, a Unit or a number, reads nothing back). An Image stays on the
// device when the host never opens one (HOST_IMAGE), as native Metal's
// shared heap keeps it: Window.frame draws it there, a drop uncounts it,
// and a later bang's copy takes it from the device's words. A copy walks a
// node at a time off a stack of (term, slot) jobs and keeps a shared cell
// once, its count the references it met. WebGPU lives on the page's main
// thread: the program posts a request there and waits on its first word,
// 1 when done and 2 when WebGPU failed (the console says why).
const GLUE = String.raw`
#include <emscripten.h>
#include <emscripten/threading.h>
${WG_DEFS}
#define GPU_IMG  (HEAP_OFF + PAGE_LEN)
// A corpus starts with 512 MiB of heap over its fixed part (392 MiB): the
// demos' frames reach 106 MiB, most runtime benches 304, and it grows.
#define GPU_START (HEAP_OFF + (512ull << 17))
#define GPU_HEAD (H_BANK + 3 * NCLS_ALL)

typedef struct { u32 at; u32 ptr; u32 words; } GpuPut;

typedef struct {
  u32    done;
  GpuPut put[4];
  u32    zero_at;
  u32    zero_words;
  u32    stop;
  u32    back;
  u32    back_words;
  u32    fid;
  u32    ord;
  u32    heap;
  u32    page;
  u32    words;
  u32    res;
} GpuReq;

typedef struct {
  const u64* src;
  u64        src_at;
  u64        src_len;
  u64*       dst;
  u64        dst_at;
  u64        top;
  u64        cap;
  Env        e;
  u64*       job;
  u32        jobs;
  u32        job_cap;
  u64*       key;
  u64*       val;
  u32        keys;
  u32        key_cap;
  bool       keep;
} Seam;

static u32    gpu_words;
static u32    gpu_most;
static u64    gpu_peak;
static GpuReq gpu_req;
static u32    gpu_compiled;
static Seam   gpu_seam;
static u64    gpu_head[GPU_HEAD];
static u64*   gpu_arena;
static u64    gpu_arena_len;
static u64    gpu_live;

#define gpu_span()  (1ull << 30)
#define gpu_ready() (a32_load_acq(&gpu_compiled) == 1)
#define gpu_make(p) true
#define gpu_load(b)

EM_JS(void, webgpu_js_open, (const char* src, const char* src_run,
  const char* src_one, const u32* tab, u32 n, GpuReq* q, u32* ready, u32 win,
  u32 pix, u32 least, u32 start, u32 groups),
  {
  var end = function(v, why) {
    if (why) {
      Module.bendOn = "the ! on the cores: " + why;
      console.warn("bend: " + Module.bendOn);
    }
    Atomics.store(HEAP32, q >> 2, v);
    Atomics.notify(HEAP32, q >> 2);
  };
  (async function() {
    var text = UTF8ToString(src_run);
    var runs = text.match(/fn run_[a-z0-9]+/g).map(function(f) {
      return f.slice(3);
    });
    // A workgroup's lanes, 64 unless the URL says (?wg=32, 128 or 256):
    // which a device runs best is for a run on it to tell.
    var url = new URLSearchParams(location.search);
    var wg = [32, 128, 256].indexOf(Number(url.get("wg"))) < 0 ? 64
      : Number(url.get("wg"));
    // A laptop with two GPUs hands out its integrated one by default, the
    // one that also draws the screen; a software adapter (SwiftShader, let
    // through by a flag) runs the rounds on the CPU, slower than the cores.
    var ad = navigator.gpu && await navigator.gpu.requestAdapter({
      powerPreference: "high-performance" });
    if (!ad || ad.info.isFallbackAdapter) {
      return end(2, "no hardware WebGPU adapter");
    }
    var L = ad.limits;
    var dev = await ad.requestDevice({ requiredLimits: {
      maxBufferSize: L.maxBufferSize,
      maxStorageBufferBindingSize: L.maxStorageBufferBindingSize } });
    var G = { dev: dev, bad: null, ks: {}, ords: {}, res: {},
      stat: [0, 0, 0] };
    dev.addEventListener("uncapturederror", function(ev) {
      G.bad = G.bad || ev.error.message;
      console.error("bend: WebGPU: " + ev.error.message);
    });
    dev.lost.then(function(info) { G.bad = G.bad || "device lost: " + info.message; });
    var U = GPUBufferUsage;
    var C = GPUShaderStage.COMPUTE;
    G.T = dev.createBuffer({ size: Math.max(n, 1) * 4,
      usage: U.STORAGE | U.COPY_DST });
    dev.queue.writeBuffer(G.T, 0, HEAPU32.slice(tab >> 2, (tab >> 2) + n));
    var b0 = dev.createBindGroupLayout({ entries: [
      { binding: 0, visibility: C, buffer: { type: "storage" } },
      { binding: 1, visibility: C, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: C, buffer: { type: "storage" } }] });
    // The corpus and its mirror, bytes each, the last ones' first keep bytes
    // carried over and the rest zeroed now: WebGPU zeroes a buffer at its
    // first use, and a ! would pay it (~100 ms for 4 GiB on an M5). False
    // when the device has no room.
    G.make = async function(bytes, keep) {
      dev.pushErrorScope("out-of-memory");
      var M = dev.createBuffer({ size: bytes,
        usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
      var P = dev.createBuffer({ size: bytes,
        usage: U.STORAGE | U.COPY_SRC | U.COPY_DST });
      if (await dev.popErrorScope()) {
        M.destroy();
        P.destroy();
        return false;
      }
      var old = [G.M, G.P].filter(Boolean);
      var enc = dev.createCommandEncoder();
      enc.clearBuffer(M, keep);
      enc.clearBuffer(P, keep);
      old.forEach(function(b, i) {
        enc.copyBufferToBuffer(b, 0, [M, P][i], 0, keep);
      });
      dev.queue.submit([enc.finish()]);
      old.forEach(function(b) { b.destroy(); });
      G.M = M;
      G.P = P;
      G.g0 = dev.createBindGroup({ layout: b0, entries: [
        { binding: 0, resource: { buffer: M } },
        { binding: 1, resource: { buffer: G.T } },
        { binding: 2, resource: { buffer: P } }] });
      return true;
    };
    // A corpus of least words holds the fixed part and a page a lane, no
    // heap: under it the program would run the ! on the cores anyway.
    G.most = Math.floor(Math.min(L.maxBufferSize,
      L.maxStorageBufferBindingSize, 2 ** 31) / 65536) * 65536;
    if (G.most <= least * 8
      || !await G.make(Math.min(Math.ceil(start / 8192) * 65536, G.most), 0)) {
      return end(2, "no room for a corpus and its mirror");
    }
    // A band of a kept Image's square drawn into the third queue
    // (wg_window): its node, then its size and level, in four words.
    G.band = function(lo, hi, a, b) {
      var args = new Uint32Array([lo, hi, a, b]);
      dev.queue.writeBuffer(G.M, win * 8, args);
      dev.queue.writeBuffer(G.P, win * 8, args);
      var enc = dev.createCommandEncoder();
      var pass = enc.beginComputePass();
      pass.setPipeline(G.win);
      pass.setBindGroup(0, G.g0);
      pass.dispatchWorkgroups(Math.ceil((a & 0xFFFF) * (a >>> 16) / wg));
      pass.end();
      return enc;
    };
    G.pix = pix * 8;
    G.groups = groups * 64 / wg;
    // What comes back is read through one buffer, bytes at least. A !'s
    // result read with its header stays mapped there (G.got) until the
    // host asks for it.
    G.back = function(bytes) {
      if (G.got) {
        G.rb.unmap();
        G.got = null;
      }
      if (!G.rb || G.rb.size < bytes) {
        if (G.rb) {
          G.rb.destroy();
        }
        G.rb = dev.createBuffer({ size: Math.max(bytes, 1 << 20),
          usage: U.MAP_READ | U.COPY_DST });
      }
    };
    // Direct3D takes seconds to minutes to compile a program's shader, off
    // the page's thread: the program waits a second for it (or the URL's
    // ?grace= milliseconds: a run that measures the GPU waits it out), then
    // starts with its ! on the cores, and the ! moves to the GPU when its
    // pipelines are ready (gpu_ready), the status line counting the seconds.
    var t0 = performance.now();
    var secs = function() {
      return ((performance.now() - t0) / 1000).toFixed(1) + " s";
    };
    var count = function() {
      Module.bendOn = "the ! on the cores while its shader compiles: "
        + secs();
    };
    count();
    var tick = setInterval(count, 1000);
    var set = function(v, on) {
      clearInterval(tick);
      Module.bendOn = on;
      Atomics.store(HEAP32, ready >> 2, v);
    };
    var build = async function(run, names) {
      var mod = dev.createShaderModule({ code: (UTF8ToString(src) + run)
        .split("workgroup_size(64)").join("workgroup_size(" + wg + ")") });
      var bad = (await mod.getCompilationInfo()).messages.filter(function(m) {
        return m.type === "error";
      });
      if (bad.length > 0) {
        throw "the WGSL fails at " + bad[0].lineNum + ": " + bad[0].message;
      }
      return Promise.all(names.map(function(name) {
        return dev.createComputePipelineAsync({ compute: { module: mod,
          entryPoint: name }, layout: dev.createPipelineLayout({
          bindGroupLayouts: [b0] }) });
      }));
    };
    // A split program's run compiles again as one kernel while the split
    // one runs, and takes its place at a bang's edge: on a visitor's NVIDIA
    // Ampere on Linux Bendcraft's frame at 512x512 is 13.1 ms of GPU in
    // seven kernels and 7.8 in one, which took 48 s to compile where the
    // seven took 15, and under a second each from the browser's cache. Only
    // where a driver is known to take it, Linux so far: Direct3D's has hung
    // a device on a kernel too large, and a device lost takes the program
    // with it. ?one=1 tries it anywhere, ?one=0 nowhere; a device lost
    // while it compiled is remembered, and the page does not try again. A
    // program that waits for its shader (?grace) waits for this one too.
    var tier = async function(on) {
      var key = "bend-one:" + location.pathname;
      var mark = function(v) {
        try {
          return v ? localStorage.setItem(key, v) : localStorage.getItem(key);
        } catch (e) {
          return null;
        }
      };
      var one = UTF8ToString(src_one);
      var want = url.get("one") || (/X11; Linux/.test(navigator.userAgent)
        && !mark() ? "1" : "0");
      if (want !== "1" || !/fn run_0/.test(one)) {
        return;
      }
      var open = true;
      dev.lost.then(function() {
        if (open) {
          mark("lost");
        }
      });
      Module.bendOn = on + ", one kernel compiling";
      G.next = await build(one, ["run_0"]);
      open = false;
      Module.bendOn = on + ", one kernel after " + secs();
    };
    var compiled = build(text, ["plan", "pack", "window"].concat(runs))
      .then(function(ps) {
      [G.plan, G.pack, G.win] = ps;
      G.runs = ps.slice(3);
      var on = "the ! on " + [ad.info.vendor, ad.info.architecture,
        ad.info.description].filter(Boolean).join(" ") + ", compiled in "
        + secs();
      set(1, on);
      return tier(on).catch(function(e) {
        Module.bendOn = on;
        console.warn("bend: one kernel: " + e);
      });
    }, function(e) {
      set(2, "the ! on the cores: " + e);
      console.warn("bend: " + Module.bendOn);
      // A GPU process that dies compiling takes the device, and the frames
      // the canvas shows with it: they go to a new device.
      dev.lost.then(async function() {
        G.dev = await (await navigator.gpu.requestAdapter()).requestDevice();
        if (Module.bendWg) {
          Module.bendWg.configure(Object.assign(
            Module.bendWg.getConfiguration(), { device: G.dev }));
        }
      });
    });
    await Promise.race([compiled, new Promise(function(r) {
      setTimeout(r, Number(url.get("grace")) || 1000);
    })]);
    await dev.queue.onSubmittedWorkDone();
    Module.bendGpu = G;
    HEAPU32[(q >> 2) + 3] = G.M.size / 8;
    HEAPU32[(q >> 2) + 6] = G.most / 8;
    end(1);
  })().catch(function(e) { end(2, String(e)); });
});

// The rounds, as many a submit as the last bang of the same function
// planned (the count after the stop word; 16 at first) and doubling to 256, the header read back
// after each submit until its stop word is set. A wait on the header costs
// about a millisecond, and so do some twenty rounds past the stop. The
// first four bangs of a function alternate the kids' order (WG_ORD), from
// a slot a kid, and the later ones keep the order of the fastest. A heap
// past three quarters of its cap between two submits grows fourfold, the
// whole corpus carried over (G.make), and the device's cap with it.
// The result rides the same submit: the pack leaves it under the corpus's
// end, so as many bytes there as the last bang of the function gave, and an
// eighth more, are copied behind the header and mapped with it, and the
// host's read of a result that fits finds it mapped (G.got). A read of its
// own is a second trip to the browser's GPU process: 3 to 4 ms on a
// visitor's NVIDIA on Linux, of a 19 ms frame of Bendcraft.
// G.stat counts the bangs, their rounds and their milliseconds, for a page
// that measures.
EM_JS(void, webgpu_js_run, (GpuReq* q), {
  var G = Module.bendGpu;
  var w = function(k) { return HEAPU32[(q >> 2) + k]; };
  var end = function(v) {
    Atomics.store(HEAP32, q >> 2, v);
    Atomics.notify(HEAP32, q >> 2);
  };
  (async function() {
    var dq = G.dev.queue;
    var bw = w(17) * 8;
    if (G.next) {
      G.runs = G.next;
      G.next = null;
      G.ks = {};
      G.ords = {};
    }
    var runs = G.runs;
    var enc = G.dev.createCommandEncoder();
    for (var i = 0; i < 4; i += 1) {
      var p = w(2 + 3 * i);
      var at = w(1 + 3 * i) * 8;
      var n = w(3 + 3 * i) * 8;
      if (n > 0) {
        dq.writeBuffer(G.M, at, HEAPU8.slice(p, p + n));
        enc.copyBufferToBuffer(G.M, at, G.P, at, n);
      }
    }
    var o = G.ords[w(18)] || (G.ords[w(18)] = { n: 0, t: [Infinity, Infinity] });
    var ord = o.n < 4 ? o.n & 1 : Number(o.t[1] < o.t[0]);
    dq.writeBuffer(G.M, w(19) * 8, new Uint32Array([ord]));
    var t0 = performance.now();
    enc.clearBuffer(G.M, w(13) * 8, w(14) * 8);
    enc.clearBuffer(G.P, w(13) * 8, w(14) * 8);
    for (var k = G.ks[w(18)] || 16; !G.bad; k = Math.min(k * 2, 256)) {
      var pass = enc.beginComputePass();
      for (var r = 0; r < k; r += 1) {
        pass.setPipeline(G.plan);
        pass.setBindGroup(0, G.g0);
        pass.dispatchWorkgroups(1);
        runs.concat([G.pack]).forEach(function(k) {
          pass.setPipeline(k);
          pass.setBindGroup(0, G.g0);
          pass.dispatchWorkgroups(G.groups);
        });
      }
      pass.end();
      var hi = (w(20) + Math.floor((w(22) - w(20)) / w(21)) * w(21)) * 8;
      var room = Math.min(G.res[w(18)] || 0, hi);
      G.back(bw + room);
      enc.copyBufferToBuffer(G.M, 0, G.rb, 0, bw);
      if (room > 0) {
        enc.copyBufferToBuffer(G.M, hi - room, G.rb, bw, room);
      }
      dq.submit([enc.finish()]);
      await G.rb.mapAsync(GPUMapMode.READ, 0, bw + room);
      var m = G.rb.getMappedRange(0, bw + room);
      var h = new Uint32Array(m, 0, bw / 4);
      HEAPU32.set(h, w(16) >> 2);
      var stop = h[2 * w(15)] !== 0;
      var used = h[2 * w(15) + 2] + 1;
      var bump = h[0];
      var cap = h[2];
      var len = h[2 * w(23) + 2] * 8;
      if (stop && len > 0 && len <= room && h[2 * w(23)] * 8 === hi) {
        G.got = { at: hi - len,
          view: new Uint8Array(m, bw + room - len, len) };
      } else {
        G.rb.unmap();
      }
      if (stop) {
        G.res[w(18)] = Math.ceil(len * 9 / 32768) * 4096;
        var ms = performance.now() - t0;
        G.ks[w(18)] = Math.min(used, 256);
        G.stat = [G.stat[0] + 1, G.stat[1] + used, G.stat[2] + ms];
        o.t[ord] = Math.min(o.t[ord], ms);
        o.n += 1;
        return end(1);
      }
      if (4 * bump > 3 * cap && G.M.size < G.most && await G.make(Math.min(G.most,
        (w(20) + 4 * cap * w(21)) * 8), G.M.size)) {
        HEAPU32[(q >> 2) + 22] = G.M.size / 8;
        var c = new Uint32Array([(w(22) - w(20)) / w(21), 0]);
        dq.writeBuffer(G.M, 8, c);
        dq.writeBuffer(G.P, 8, c);
      }
      enc = G.dev.createCommandEncoder();
    }
    end(2);
  })().catch(function(e) {
    console.error("bend: WebGPU: " + e);
    end(2);
  });
});

// The corpus and its mirror grown to words each, their first keep words
// carried over (G.make).
EM_JS(void, webgpu_js_grow, (GpuReq* q, u32 words, u32 keep), {
  Module.bendGpu.make(words * 8, keep * 8).then(function(ok) {
    Atomics.store(HEAP32, q >> 2, ok ? 1 : 2);
    Atomics.notify(HEAP32, q >> 2);
  });
});

EM_JS(void, webgpu_js_read, (GpuReq* q), {
  var G = Module.bendGpu;
  var at = HEAPU32[(q >> 2) + 1] * 8;
  var to = HEAPU32[(q >> 2) + 2];
  var n = HEAPU32[(q >> 2) + 3] * 8;
  var end = function(v) {
    Atomics.store(HEAP32, q >> 2, v);
    Atomics.notify(HEAP32, q >> 2);
  };
  (async function() {
    if (G.got && G.got.at === at && G.got.view.length === n) {
      HEAPU8.set(G.got.view, to);
      G.back(0);
      return end(G.bad ? 2 : 1);
    }
    G.back(n);
    var enc = G.dev.createCommandEncoder();
    enc.copyBufferToBuffer(G.M, at, G.rb, 0, n);
    G.dev.queue.submit([enc.finish()]);
    await G.rb.mapAsync(GPUMapMode.READ, 0, n);
    HEAPU8.set(new Uint8Array(G.rb.getMappedRange(0, n)), to);
    G.rb.unmap();
    end(G.bad ? 2 : 1);
  })().catch(function(e) {
    console.error("bend: WebGPU: " + e);
    end(2);
  });
});

// A band of a kept Image's square drawn where it lives and its rows read
// back into the frame, stride words apart.
EM_JS(void, webgpu_js_window, (GpuReq* q, u32 lo, u32 hi, u32 a, u32 b,
  u32* out, u32 stride), {
  var G = Module.bendGpu;
  var sw = (a & 0xFFFF) * 4;
  var pw = ((a & 0xFFFF) + 63 & ~63) * 4;
  var n = pw * (a >>> 16);
  var end = function(v) {
    Atomics.store(HEAP32, q >> 2, v);
    Atomics.notify(HEAP32, q >> 2);
  };
  (async function() {
    G.back(n);
    var enc = G.band(lo, hi, a, b);
    enc.copyBufferToBuffer(G.M, G.pix, G.rb, 0, n);
    G.dev.queue.submit([enc.finish()]);
    await G.rb.mapAsync(GPUMapMode.READ, 0, n);
    var m = new Uint8Array(G.rb.getMappedRange(0, n));
    for (var j = 0; j < n; j += pw) {
      HEAPU8.set(m.subarray(j, j + sw), out + j / pw * stride * 4);
    }
    G.rb.unmap();
    end(G.bad ? 2 : 1);
  })().catch(function(e) {
    console.error("bend: WebGPU: " + e);
    end(2);
  });
});

static bool gpu_wait(GpuReq* q) {
  while (a32_load_acq(&q->done) == 0) {
    emscripten_futex_wait(&q->done, 0, 1000);
  }
  return q->done == 1;
}

static void gpu_done(GpuReq* q) {
  if (!gpu_wait(q)) {
    err_fail("the GPU failed (WebGPU; the console says why)");
  }
}

static void gpu_ask(GpuReq* q, bool run) {
  if (run) {
    MAIN_THREAD_ASYNC_EM_ASM({ webgpu_js_run($0); }, q);
  } else {
    MAIN_THREAD_ASYNC_EM_ASM({ webgpu_js_read($0); }, q);
  }
  gpu_done(q);
}

static bool gpu_probe(void) {
  MAIN_THREAD_ASYNC_EM_ASM({ webgpu_js_open($0, $1, $2, $3, $4, $5, $6,
    $7, $8, $9, $10, $11); }, GPU_SRC, GPU_RUN, GPU_ONE, GPU_TAB,
    sizeof GPU_TAB / 4,
    &gpu_req, &gpu_compiled, WG_WIN, (u32)wg_qat(2),
    (u32)(GPU_IMG + CUBE * PAGE_LEN), (u32)GPU_START, (u32)(LANES / 64));
  bool ok = gpu_wait(&gpu_req);
  gpu_words = gpu_req.put[0].words;
  gpu_most  = gpu_req.put[1].words;
  return ok;
}

// The corpus grown to words, the device's limit at most, with what the
// kept Images use carried over: false when it cannot grow.
static bool gpu_grow(u64 words) {
  words = words < gpu_most ? words : gpu_most;
  if (words <= gpu_words) {
    return false;
  }
  gpu_req = (GpuReq){ 0 };
  MAIN_THREAD_ASYNC_EM_ASM({ webgpu_js_grow($0, $1, $2); }, &gpu_req,
    (u32)words, (u32)gpu_live);
  if (!gpu_wait(&gpu_req)) {
    return false;
  }
  gpu_words = (u32)words;
  return true;
}

static void* seam_grow(void* p, u64 bytes) {
  p = realloc(p, bytes);
  if (p == NULL) {
    err_fail("the GPU seam ran out of memory");
  }
  return p;
}

// The device's words from at on, into the arena.
static void gpu_read(Loc at, u64 len) {
  GpuReq* q = &gpu_req;
  if (len > gpu_arena_len) {
    gpu_arena_len = len;
    gpu_arena     = seam_grow(gpu_arena, len * 8);
  }
  *q = (GpuReq){ 0 };
  q->put[0] = (GpuPut){ (u32)at, (u32)(uintptr_t)gpu_arena, (u32)len };
  gpu_ask(q, false);
}

#define seam_src(s, w) (s)->src[(w) - (s)->src_at]
#define seam_dst(s, w) (s)->dst[(w) - (s)->dst_at]

// A node's room: its class in the host's heap, else the image's next words.
static Loc seam_alloc(Seam* s, Cls c) {
  if (s->top == 0) {
    return heap_alloc(s->e, c);
  }
  Loc l   = s->top;
  s->top += 1ull << c;
  if (s->top - s->dst_at > s->cap) {
    s->cap = 2 * (s->top - s->dst_at);
    s->dst = seam_grow(s->dst, s->cap * 8);
  }
  return l;
}

static void seam_job(Seam* s, Term t, Loc slot) {
  if (term_triv(t)) {
    seam_dst(s, slot) = t;
    return;
  }
  if (s->jobs == s->job_cap) {
    s->job_cap = s->job_cap ? 2 * s->job_cap : 1024;
    s->job     = seam_grow(s->job, s->job_cap * 16ull);
  }
  s->job[2 * s->jobs]     = t;
  s->job[2 * s->jobs + 1] = slot;
  s->jobs += 1;
}

// An Image the copy out keeps where it is (keep, WG_KEEP): the host holds
// its term with the device's node past GPU_FAR.
static bool seam_kept(Seam* s, Term t) {
  return s->keep && term_tag(t) == TAG_CTR && term_aux(t) == WG_IMAGE;
}

static Loc seam_keep(Loc at) {
  gpu_owed += 1;
  return GPU_FAR | at;
}

static Loc seam_far(Seam* s, Term t, Loc at);

static Loc seam_node(Seam* s, Term t, Loc at) {
  u64  tag = term_tag(t);
  u32  aux = (u32)term_aux(t);
  bool blk = tag == TAG_ARR || tag == TAG_BUF;
  u32  n   = tag == TAG_CTR ? cid_arity(aux) : tag == TAG_CLO
    ? fid_arity(aux) - 1 : 1u << blk_span(t);
  if ((!blk && tag != TAG_CTR && tag != TAG_CLO) || at < s->src_at
    || at + n > s->src_at + s->src_len) {
    err_fail("a term the GPU seam cannot copy");
  }
  Loc l = seam_alloc(s, blk ? blk_span(t) : cls_fit(n));
  if (tag == TAG_BUF) {
    memcpy(&seam_dst(s, l), &seam_src(s, at), n * 8ull);
  } else {
    for (u32 j = 0; j < n; j += 1) {
      seam_job(s, seam_src(s, at + j), l + j);
    }
  }
  return l;
}

// A node's copy: a kept Image's from the device's words, one the copy out
// keeps as its node there, else the node itself.
static Loc seam_copy(Seam* s, Term t, Loc at) {
  return at >= GPU_FAR ? seam_far(s, t, at & ~GPU_FAR)
    : seam_kept(s, t) ? seam_keep(at) : seam_node(s, t, at);
}

// A shared cell: copied at its first reference, counted at the others.
static Loc seam_cell(Seam* s, Term t) {
  Loc r = term_loc(t);
  if (2 * (s->keys + 1) > s->key_cap) {
    u64* ks = s->key;
    u64* vs = s->val;
    u32  kn = s->key_cap;
    s->key_cap = kn ? 2 * kn : 1024;
    s->key     = calloc(s->key_cap, 8);
    s->val     = seam_grow(NULL, s->key_cap * 8ull);
    if (s->key == NULL) {
      err_fail("the GPU seam ran out of memory");
    }
    for (u32 i = 0; i < kn; i += 1) {
      u32 h = (u32)(ks[i] * 0x9E3779B97F4A7C15ull >> 40) & (s->key_cap - 1);
      while (ks[i] != 0 && s->key[h] != 0) {
        h = (h + 1) & (s->key_cap - 1);
      }
      if (ks[i] != 0) {
        s->key[h] = ks[i];
        s->val[h] = vs[i];
      }
    }
    free(ks);
    free(vs);
  }
  u32 h = (u32)(r * 0x9E3779B97F4A7C15ull >> 40) & (s->key_cap - 1);
  while (s->key[h] != 0 && s->key[h] != r) {
    h = (h + 1) & (s->key_cap - 1);
  }
  if (s->key[h] == r) {
    if ((seam_dst(s, s->val[h]) & RFC_CNT) == RFC_CNT) {
      err_post(s->e.mem, ERR_RFCS);
    }
    seam_dst(s, s->val[h]) += 1;
    return s->val[h];
  }
  if (r < s->src_at || r >= s->src_at + s->src_len) {
    err_fail("a term the GPU seam cannot copy");
  }
  s->keys  += 1;
  s->key[h] = r;
  s->val[h] = seam_alloc(s, 0);
  Loc nt = seam_copy(s, t, seam_src(s, r) >> 24);
  seam_dst(s, s->val[h]) = ((u64)nt << 24) | 1;
  return s->val[h];
}

static void seam_run(Seam* s) {
  while (s->jobs > 0) {
    s->jobs -= 1;
    Term t    = s->job[2 * s->jobs];
    Loc  slot = s->job[2 * s->jobs + 1];
    Loc  l    = term_rfc(t) ? seam_cell(s, t) : seam_copy(s, t, term_loc(t));
    seam_dst(s, slot) = (t & ~LOC_MASK) | l;
  }
  if (s->keys > 0) {
    memset(s->key, 0, s->key_cap * 8ull);
    s->keys = 0;
  }
}

// A kept Image in a !'s argument: the device's live words come back and
// its tree is copied from them into the argument's image, the host's term
// left as it was.
static Loc seam_far(Seam* s, Term t, Loc at) {
  static Seam f;
  gpu_read(GPU_IMG, gpu_live - GPU_IMG);
  f = (Seam){ gpu_arena, GPU_IMG, gpu_live - GPU_IMG, s->dst, s->dst_at,
    s->top, s->cap, s->e, f.job, 0, f.job_cap, f.key, f.val, 0, f.key_cap,
    false };
  Loc l = seam_node(&f, t, at);
  seam_run(&f);
  s->dst = f.dst;
  s->top = f.top;
  s->cap = f.cap;
  return l;
}

// A bang's task and the arguments its def owns, dropped where they are:
// the device has copies. The boxes it borrows (BANG_BRW) stay the
// caller's, which drops them again later.
static void seam_sink(Env e, Fid fid, Loc a, u32 ar) {
  for (u32 j = 0; j < ar; j += 1) {
    bool brw = false;
    for (u32 i = 0; i < BANG_BRWS; i += 1) {
      brw = brw || (BANG_BRW[2 * i] == fid && BANG_BRW[2 * i + 1] == j);
    }
    if (!brw) {
      term_sink(e, e.mem[a + j]);
    }
  }
  heap_free(e, cls_fit(ar + 2), a);
}

// A kept Image's term on the device, else 0.
static Term gpu_root(Term t) {
  Loc l = term_rfc(t) ? CORPUS[term_loc(t)] >> 24 : term_loc(t);
  return term_tag(t) == TAG_CTR && l >= GPU_FAR
    ? (t & ~(RFC_BIT | LOC_MASK)) | (l & ~GPU_FAR) : 0;
}

// A kept Image's square at (x, y) in an Image the host built, of side 2^i
// and clipped to the w x h frame, drawn where it lives, a band of rows a
// dispatch: only its pixels come back (window_host_at's, on a page).
static void gpu_window(Term t, u32 i, u32 x, u32 y, u32 w, u32 h, u32* out) {
  Term n    = gpu_root(t);
  u32  sw   = (1u << i) < w - x ? 1u << i : w - x;
  u32  sh   = (1u << i) < h - y ? 1u << i : h - y;
  u32  band = 65535 * 64 / ((sw + 63) & ~63u);
  for (u32 r = 0; r < sh; r += band) {
    u32 rows = band < sh - r ? band : sh - r;
    gpu_req = (GpuReq){ 0 };
    MAIN_THREAD_ASYNC_EM_ASM({ webgpu_js_window($0, $1, $2, $3, $4, $5,
      $6); }, &gpu_req, (u32)n, (u32)(n >> 32), sw | rows << 16, i | r << 8,
      out + (u64)(y + r) * w + x, w);
    gpu_done(&gpu_req);
  }
}

// The bang cube_run hands the GPU: its task alone on the host's ring 0. A
// def that returns Unit gives Unit{} (fid_unit), so its bang needs no
// device.
static void gpu_pass(u32 f) {
  Corpus H   = CORPUS;
  Env    e   = { H, ALC[0] };
  u32*   get = ring_get(H, 0);
  Term   t   = *ring_slot(H, 0, *get) & ~RFC_BIT;
  Seam*  s   = &gpu_seam;
  *get += 1;
  Fid    fid = (u32)term_aux(t);
  u32    ar  = fid_arity(fid);
  Loc    a   = term_loc(t);
  if (fid_unit(fid)) {
    seam_sink(e, fid, a, ar);
    H[H_ROOT_WORD] = term_pak(CID_UNIT, 0);
    a32_store_rel(a32_at(H, H_ROOT_DONE), 2);
    return;
  }
  // One generation of kept Images at a time: while the host holds one,
  // this bang's image starts past them and it keeps nothing of its own.
  bool   keep = gpu_owed == 0;
  s->src     = H;
  s->src_at  = 0;
  s->src_len = ~0ull >> 1;
  s->dst_at  = keep ? GPU_IMG : gpu_live;
  s->top     = s->dst_at;
  s->e       = e;
  Loc tl = seam_alloc(s, cls_fit(ar + 2));
  for (u32 j = 0; j < ar; j += 1) {
    seam_job(s, H[a + j], tl + j);
  }
  seam_run(s);
  seam_dst(s, tl + ar)     = TERM_HOLE;
  seam_dst(s, tl + ar + 1) = 0;
  seam_sink(e, fid, a, ar);
  static u64 task;
  task = term_tsk(fid, tl);
  // The corpus grows before a bang to twice the heap the highest bang
  // reached, this one's image among them, and during one between submits
  // (webgpu_js_run); a bang that runs out anyway, a burst within a submit,
  // its lanes stopped by the error, runs again in the largest corpus the
  // device allows (13 bangs run out on purpose, six programs, none ran on:
  // 2026-09-23).
  gpu_peak = s->top > gpu_peak ? s->top : gpu_peak;
  gpu_grow(2 * gpu_peak - HEAP_OFF);
  GpuReq* q = &gpu_req;
  do {
    memset(gpu_head, 0, sizeof gpu_head);
    gpu_head[H_BUMP]  = (s->top - HEAP_OFF + PAGE_LEN - 1) >> PAGE_BITS;
    gpu_head[H_CAP]   = (gpu_words - HEAP_OFF) >> PAGE_BITS;
    gpu_head[WG_NOUT] = 1;
    gpu_head[WG_KEEP] = keep;
    if (gpu_head[H_BUMP] >= gpu_head[H_CAP]) {
      err_post(H, ERR_HEAP);
    }
    *q = (GpuReq){ 0 };
    q->put[0] = (GpuPut){ 0, (u32)(uintptr_t)gpu_head, GPU_HEAD };
    q->put[1] = (GpuPut){ STAT_OFF, (u32)(uintptr_t)(H + STAT_OFF),
      STAT_LEN };
    q->put[2] = (GpuPut){ (u32)s->dst_at, (u32)(uintptr_t)s->dst,
      (u32)(s->top - s->dst_at) };
    q->put[3] = (GpuPut){ (u32)wg_qat(1), (u32)(uintptr_t)&task, 1 };
    q->zero_at    = ALC_OFF;
    q->zero_words = RING_OFF - ALC_OFF + 2 * LANES;
    q->stop       = WG_STOP;
    q->back       = (u32)(uintptr_t)gpu_head;
    q->back_words = GPU_HEAD;
    q->fid        = fid;
    q->ord        = WG_ORD;
    q->heap       = HEAP_OFF;
    q->page       = PAGE_LEN;
    q->words      = gpu_words;
    q->res        = WG_PHI;
    gpu_ask(q, true);
    gpu_words = q->words;
  } while ((u32)gpu_head[H_ERROR_CODE] == ERR_HEAP && gpu_grow(gpu_most));
  if ((u32)gpu_head[H_ERROR_CODE] != 0) {
    err_post(H, (u32)gpu_head[H_ERROR_CODE]);
  }
  u32 done = (u32)gpu_head[H_ROOT_DONE];
  if (done == 0) {
    err_fail("frontier drained without a result");
  }
  u64 len = (u32)gpu_head[WG_PTOP];
  Loc r0  = (u32)gpu_head[WG_PHI] - len;
  Loc top = HEAP_OFF + ((Loc)(u32)gpu_head[H_BUMP] << PAGE_BITS);
  gpu_peak = top + len > gpu_peak ? top + len : gpu_peak;
  if (len > 0) {
    gpu_read(r0, len);
  }
  Seam out = { gpu_arena, r0, len, H, 0, 0, 0, e, s->job, 0,
    s->job_cap, s->key, s->val, 0, s->key_cap, keep };
  for (u32 j = 0; j + 1 < done; j += 1) {
    seam_job(&out, gpu_head[H_ROOT_WORD + j], H_ROOT_WORD + j);
  }
  seam_run(&out);
  s->job     = out.job;
  s->job_cap = out.job_cap;
  s->key     = out.key;
  s->val     = out.val;
  s->key_cap = out.key_cap;
  if (keep) {
    gpu_live = top;
  }
  a32_store_rel(a32_at(H, H_ROOT_DONE), done);
}
`;

// Groups
// ======

// A kernel's cost to compile: its lines once every call is inlined, and 30
// more an atomic store. NVIDIA's compiler is superlinear in a kernel and
// takes about 0.11 s a thousand lines and 3.7 s a thousand atomic stores (a
// GTX 1650 Ti on Linux): Bendcraft's run took 93 s as one kernel with five
// defs cut, and 15.6 s as six kernels of 47 to 82 thousand, 7 to 10 s each
// alone. A def is cut when a fid's case is past ROOM; a cut call weighs
// CUT_CALL (a task's frame, and a park when the callee's kernel is
// another), so a small def called at every step stays inlined.
const ROOM = 80000;
const CUT_CALL = 1000;
// A cycle of fids may take a kernel past ROOM, up to LOOP, since split it
// pays a round a turn: Slash Boss's Blend.go, 104 thousand with the base,
// read 10 fps at 40 rounds a frame in one kernel and 5 at 168 in two, on
// the notebook's Direct3D; Bendcraft's kernels at 110 thousand read 38 ms
// a frame there against 27 at 80.
const LOOP = 120000;

// The functions f calls, one a call site.
function callees(fns: Map<string, string>, f: string): string[] {
  const b = fns.get(f)!;
  return [...b.slice(b.indexOf("{")).matchAll(/\b(\w+)\(/g)].map((m) => m[1])
    .filter((g) => g !== f && fns.has(g));
}

function cost_of(fns: Map<string, string>): (f: string) => number {
  const memo = new Map<string, number>();
  const cost = (f: string): number => {
    const b = fns.get(f)!;
    const n = memo.get(f) ?? callees(fns, f).reduce((a, g) => a + cost(g),
      b.split("\n").length + 30 * (b.match(/\batomic(?!Load)\w*\(/g)?.length
        ?? 0));
    memo.set(f, n);
    return n;
  };
  return cost;
}

// Each fid's copy of wg_run with its case alone (st_switch), and the copy
// with none: a case adds to a kernel what its copy costs past that one.
type Cases = { fns: Map<string, string>; cost: (f: string) => number;
  none: string; runs: Map<number, string> };

function cases_of(ast: N, helpers: string, fids: number[], rt: number[])
  : Cases {
  const u = unit_new(ast);
  const fns = new Map(helpers.split(/^(?=fn \w+\()/m).map((b)
    : [string, string] => [/^fn (\w+)/.exec(b)?.[1] ?? "", b]));
  const run = (pre: string, grp: number[]): string => {
    const v: Unit = { ...u, pre, grp: new Set([...rt, ...grp]) };
    const f = inst_of(v, "wg_run", []);
    translated(v, fns);
    return f;
  };
  const none = run("b_", []);
  const runs = new Map(fids.map((k) => [k, run(`m${k}_`, [k])]));
  return { fns, cost: cost_of(fns), none, runs };
}

// The def to cut in a case past ROOM: of the defs its spins run, the one
// whose copies past the first save the most over their cut calls, else the
// one that splits the case most evenly.
function cut_of(cs: Cases, root: string, def: (f: string) => string | undefined)
  : string | undefined {
  const order: string[] = [];
  const seen = new Set<string>();
  const visit = (f: string): void => {
    if (!seen.has(f)) {
      seen.add(f);
      callees(cs.fns, f).forEach(visit);
      order.push(f);
    }
  };
  visit(root);
  const n = new Map([[root, 1]]);
  order.reverse().forEach((f) => callees(cs.fns, f).forEach((g) =>
    n.set(g, (n.get(g) ?? 0) + n.get(f)!)));
  const ds = new Map<string, [number, number]>();
  n.forEach((k, f) => {
    const d = def(f);
    if (d !== undefined) {
      const [c, s] = ds.get(d) ?? [0, 0];
      ds.set(d, [c + k, Math.max(s, cs.cost(f))]);
    }
  });
  const all = cs.cost(root) - cs.cost(cs.none);
  const best = (by: (x: [number, number]) => number): [string, number] =>
    [...ds].reduce((a, [d, x]) => by(x) > a[1] ? [d, by(x)] : a, ["", 0]);
  const gain = best(([c, s]) => (c - 1) * s - c * CUT_CALL);
  const even = best(([c, s]) => Math.min(c * s, all - c * s) - c * CUT_CALL);
  return (gain[1] > 0 ? gain : even)[0] || undefined;
}

// The device's fids in the order a lane meets them: a fid, then the other
// defs its case jumps to or forks, then its own def's fids (a segment's fid
// is its def's and _K, _J or _C and a number), the continuations that run
// once those return. A round dispatches the kernels in this order, so a
// lane that leaves a kernel for a later one runs on in the same round, and
// only a jump back waits for the next: a loop pays a round a turn unless
// it lies in one kernel, so the fids of a cycle of jumps and returns come
// as one unit, at its first fid. It starts at the defs no other def calls,
// the entries of the bangs. And the gates (gated): each cycle that holds a
// fid of a cut def, with the fids it reaches that are in no cycle, the
// callees its turn runs through.
type Flow = { units: number[][]; gates: number[][] };

function flow_of(c: string, fids: [string, number][], cuts: Set<string>)
  : Flow {
  const body = new Map(c.split(/^ {2}WL_CASE\(FID_/m).slice(1).map((b) =>
    [/^\w+/.exec(b)![0], b.slice(0, b.indexOf("\n  }}"))]));
  const id = new Map(fids);
  const refs = (n: string, re: RegExp): string[] => [...body.get(n)!
    .matchAll(re)].map((m) => m[1]).filter((r) => id.has(r));
  const stem = (n: string): string => n.replace(/_[KJC]\d+$/, "");
  const own = (n: string): string[] => refs(n, /\bFID_(\w+)/g)
    .filter((r) => r !== n && stem(r) === stem(n));
  const calls = (n: string): string[] => refs(n, /\bFID_(\w+)/g)
    .filter((r) => stem(r) !== stem(n));
  const next = new Map(fids.map(([n]) => [n, new Set(own(n))]));
  fids.forEach(([n]) => refs(n, /WL_JMP\(FID_(\w+)\)/g).forEach((x) => {
    next.get(n)!.add(x);
    own(n).forEach((k) => next.get(x)!.add(k));
  }));
  const reach = (n: string): Set<string> => {
    const s = new Set<string>();
    const go = (m: string): void => next.get(m)!.forEach((x) => {
      if (!s.has(x)) {
        s.add(x);
        go(x);
      }
    });
    go(n);
    return s;
  };
  const rs = new Map(fids.map(([n]) => [n, reach(n)]));
  const met = new Set(fids.flatMap(([n]) => calls(n)));
  const seen = new Set<string>();
  const out: string[] = [];
  const visit = (n: string): void => {
    if (!seen.has(n)) {
      seen.add(n);
      out.push(n);
      calls(n).forEach(visit);
      own(n).forEach(visit);
    }
  };
  [...fids].reverse().filter(([n]) => n === stem(n) && !met.has(n))
    .forEach(([n]) => visit(n));
  [...fids].reverse().forEach(([n]) => visit(n));
  const done = new Set<string>();
  const units = out.filter((n) => !done.has(n)).map((n) => out.filter((m) =>
    !done.has(m) && (m === n || rs.get(n)!.has(m) && rs.get(m)!.has(n)))
    .map((m) => {
      done.add(m);
      return m;
    }));
  const cut = new Set([...cuts].map((d) =>
    d.replace(/[^A-Za-z0-9_]/g, "_").toUpperCase()));
  const lone = new Set(units.filter((u) => u.length === 1).map((u) => u[0]));
  const gates = units.filter((u) => u.length > 1
    && u.some((n) => cut.has(stem(n)))).map((u) => out.filter((m) =>
    u.includes(m) || lone.has(m) && u.some((n) => rs.get(n)!.has(m))));
  const ids = (us: string[][]): number[][] =>
    us.map((u) => u.map((m) => id.get(m)!));
  return { units: ids(units), gates: ids(gates) };
}

// The C with its gates set: the fids of a gate take turns, a slot each in
// flow order, and a lane whose fid's slot is not the turn's waits (the work
// loop, bend2/comp.ts). The lanes of a SIMD group run their loop in step,
// and each turn costs the group every case its lanes are at: a def fused
// into its caller made them wait for one another at the end of each
// branch, and cut into segments they drift apart, one at the walk while
// another shades. Bendcraft's frame on an M5 at 1470x796 and 1920x1080 read
// 41 and 67 ms whole, 51 and 79 with its three cuts in one kernel, and 43
// and 68 with those segments taking turns. A cycle no cut made stays as it
// is: Slash Boss whole lost a frame in twenty-five with its tree's thirteen
// fids taking turns.
function gated(c: string, gates: number[][]): string {
  const row = (nm: string): RegExp =>
    new RegExp(`^(CONSTV u8 ${nm}\\[\\] = \\{ )(.*)( \\};)$`, "m");
  const gate = row("FID_GATE_T").exec(c)![2].split(", ").map(Number);
  const turn = gate.map(() => 1);
  gates.filter((u) => u.length < 256).forEach((u) =>
    u.forEach((k, i) => {
      gate[k] = i + 1;
      turn[k] = u.length;
    }));
  return c.replace(row("FID_GATE_T"), `$1${gate.join(", ")}$3`)
    .replace(row("FID_TURN_T"), `$1${turn.join(", ")}$3`);
}

// The run's groups, a kernel each: the units in flow order, a group taking
// the next while it fits ROOM (a cycle LOOP), a unit past it a fid at a
// time; the runtime's fids are in every group.
function packed(cs: Cases, units: number[][], rt: number[]): Set<number>[] {
  const none = cs.cost(cs.none);
  const w = (k: number): number => cs.cost(cs.runs.get(k)!) - none;
  const gs = [new Set(rt)];
  let used = 0;
  const put = (ks: number[], room: number): void => {
    const x = ks.reduce((a, k) => a + w(k), 0);
    if (x > 0 && used > 0 && none + used + x > room) {
      gs.push(new Set(rt));
      used = 0;
    }
    ks.forEach((k) => gs[gs.length - 1].add(k));
    used += x;
  };
  units.forEach((u) => {
    const room = u.length > 1 ? LOOP : ROOM;
    none + u.reduce((a, k) => a + w(k), 0) <= room ? put(u, room)
      : u.forEach((k) => put([k], ROOM));
  });
  return gs;
}

// Do the helpers' u64 loads read the mirror: not in a program whose arrays
// take atomics, whose changes the mirror never sees (HELPERS).
function mirror(c: string): boolean {
  return !/\ba32_\w+\(blk_ptr\(/.test(c);
}

// Export
// ======

// The page's two programs for a Bend program with `!`, each its C and the
// glue with the WGSL and TAB's words it hands the browser, written into
// dir for the template's BEND_WEBGPU. The first is the program as it came,
// its run one kernel: Metal keeps calls, and compiles it as it is. The
// second is every other system's, named after Direct3D, whose compilers
// inline every call; NVIDIA's on Linux killed Chrome's GPU process at
// Bendcraft's whole kernel (a notebook's GTX 1650 Ti and a visitor's Ampere,
// whose page then had no adapter left). It is cut
// (recompiled without fusing the defs cut_of names) until every fid's case
// fits ROOM, its run a kernel a group of fids. A cut is a task's frame at
// every call and a kernel left is a park, which Metal pays for nothing:
// Bendcraft's frame on an M5 at 1470x796 reads 41 ms whole, 44 with the
// three cuts in one kernel and 63 in the six kernels. So a split program
// also carries its run as that one kernel (GPU_ONE), for a page to move to
// once a driver has compiled it (webgpu_js_open).
export function webgpu_page(c: string, dir: string, cc: string,
  recompile: (cuts: Set<string>) => string): { c: string; glue: string }[] {
  const rt = ["ENTER", "EXIT", "CLO_APPLY", "IO_EMIT"];
  const flow = (c: string) => {
    const fids = new Map([...c.matchAll(/^#define FID_(\w+) (\d+)$/gm)].map(
      (m): [string, number] => [m[1], Number(m[2])]));
    const host = [...c.matchAll(/^#if !DEVICE\n\s*WL_CASE\(FID_(\w+)\)/gm)]
      .map((m) => m[1]);
    const dev = [...fids].filter(([k]) => !host.includes(k) && !rt.includes(k));
    const f = flow_of(c, dev, cuts);
    return { c: gated(c, f.gates), units: f.units, ks: dev.map(([, v]) => v),
      every: rt.map((k) => fids.get(k)!) };
  };
  const cuts = new Set<string>();
  let p = flow(c);
  const whole = { c: p.c, glue: glue_of(p.c, dir, "webgpu.c",
    ast_of(p.c, dir, cc, false)) };
  for (;;) {
    const spun = new Map([...p.c.matchAll(
      /^\/\/ (\S+)\n\w+ Term (spin_\d+)\(/gm)].map((m): [string, string] =>
      [m[2], m[1]]));
    const ast = ast_of(p.c, dir, cc, true);
    const cs = cases_of(ast, HELPERS(mirror(p.c)), p.ks, p.every);
    const more = p.ks.filter((k) => cs.cost(cs.runs.get(k)!) > ROOM).map((k) =>
      cut_of(cs, cs.runs.get(k)!, (f) =>
        spun.get(/^c_(spin_\d+)(_|$)/.exec(f)?.[1] ?? "")))
      .filter((d): d is string => d !== undefined && !cuts.has(d));
    if (more.length === 0) {
      const gs = packed(cs, p.units, p.every);
      const one = ast_of(p.c, dir, cc, false);
      return [whole, { c: p.c, glue: gs.length > 1
        ? glue_of(p.c, dir, "webgpu.d3d.c", ast, gs, one)
        : glue_of(p.c, dir, "webgpu.d3d.c", one, gs) }];
    }
    more.forEach((d) => cuts.add(d));
    p = flow(recompile(cuts));
  }
}

// A program's glue, written as name: GPU_SRC (what plan, pack and window
// reach), GPU_RUN (its run), GPU_ONE (the run of whole, the same program
// with no groups, as one kernel over the same GPU_SRC and the same tables
// in TAB; empty without it, or if its GPU_SRC would differ) and TAB's
// words; and its path.
function glue_of(c: string, dir: string, name: string, ast: N,
  gs?: Set<number>[], whole?: N): string {
  const helpers = HELPERS(mirror(c));
  const dev = device_of(ast, helpers, gs);
  const one = whole && device_of(whole, helpers, undefined, dev);
  const tab = dev.tab.length > 0 ? dev.tab : [0];
  const src = KERNELS(tab.length) + helpers + "\n" + dev.code;
  const glue = path.join(dir, name);
  const str = (s: string): string => s.split("\n").map((l) =>
    JSON.stringify(l + "\n")).join("\n") + ";\n\n";
  fs.writeFileSync(glue, "static const char GPU_SRC[] =\n" + str(src)
    + "static const char GPU_RUN[] =\n" + str(dev.run)
    + "static const char GPU_ONE[] =\n"
    + str(one?.code === dev.code ? one.run : "")
    + "static const u32 GPU_TAB[] = { " + tab.join(", ") + " };\n" + GLUE);
  return glue;
}
