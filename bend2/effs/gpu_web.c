// The `!` on a page's GPU, which shares no memory with the program: gpu_far is
// this side's view of the device's corpus, place for place, and web_gpu.js
// holds the device and runs the rounds.
//
// The device's heap has two ends. From its start on it is the lanes', which
// take and free blocks there; it starts anew once the program holds nothing
// of it. From its end back it is this side's, and the lanes free nothing
// there: the twins, and under them what a bang takes, laid anew every time.
//
// Nodes and small arrays travel. Two things stay. An array of 4 KB or more
// has a twin (page.c): what the program stored goes up before a bang, and
// what the lanes stored comes home when the program reads it. And an Image
// that the lanes made, if the cores open none (HOST_IMAGE): Window.frame draws
// it there, the next bang takes it from there, and the lanes free it when the
// program drops it.

#if BANGS

// The device's corpus, in bytes, where --gpu gives no size.
#define GPU_SPAN  (256ull << 20)
// The blocks and Images a bang frees before its work, half a queue at most.
#define GPU_DROPS (1u << 18)

// u32 words of the device's corpus and their place here: of P, or (in) of M,
// which the lanes change by atomics.
typedef struct { u32 at, len; void* mem; u32 in; } GpuRun;
typedef struct { GpuRun* run; u32 n, cap; } GpuRuns;

// Whose a word is that goes up. A bang only reads what is lent to it, and all
// under it; what it owns its lanes free or give back; and of what the program
// has too it gets a copy, whose words an Image that stays may come to hold.
typedef enum { GPU_LENT, GPU_COPY, GPU_OWN } GpuWhose;

// A term that goes up and the device's word for it, a shared cell's or not.
typedef struct { Term t; u32 to; bool cell; GpuWhose of; } GpuJob;

// A term that comes home and its word here, a shared cell's with RFC_BIT.
typedef struct { Term t; u64 to; } GpuGet;

// A shared cell that went up: its place and word here, and there; whether the
// bang owns it, and whether ours stands for it when it comes back; and the
// array of nodes it holds, if the program has it too.
typedef struct { u64 at, was, there; u32 to; bool mine, same; Term arr; }
  GpuCell;

// An array of both sides: its blocks, its class, how many pages the next look
// at an old word brings, and whether a bang hands back the block it owned.
typedef struct { u64 loc; u32 at, cls, ahead; bool back; } Twin;

#define GPU_LIST(T, v) \
  static T*  v; \
  static u32 v##_n, v##_cap;

#define GPU_ROOM(v, n, cap) \
  if (n == cap) { \
    cap = 2 * cap + 64; \
    v   = io_mem(realloc(v, cap * sizeof *v)); \
  }

#define GPU_ADD(v, ...) do { \
  GPU_ROOM(v, v##_n, v##_cap) \
  v[v##_n++] = (__typeof__(*v)){ __VA_ARGS__ }; \
} while (0)

GPU_LIST(GpuJob, gpu_job)
GPU_LIST(GpuGet, gpu_get)
GPU_LIST(GpuGet, gpu_late)
GPU_LIST(GpuCell, gpu_cells)
GPU_LIST(Term, gpu_drop)

// The device's term of each Image the program holds there. A free place has
// the next one's number, counted from 1, and gpu_idle the first one's.
GPU_LIST(Term, gpu_pics)
static u32 gpu_idle, gpu_held;

// What goes up, what comes home, the marks of what a bang stored, and the
// arrays it made, to copy to their twins (mem is a byte there).
static GpuRuns gpu_out, gpu_in, gpu_told, gpu_made;

static u64* gpu_far;
static u32  gpu_lock;

// Which of its heap's pages gpu_far has as the last bang left them, and how
// many more the next fetch brings.
static u8* gpu_here;
static u64 gpu_ahead;

// The device's heap: its first word, its pages, the buffer its arrays are in,
// and the u32 word of M where the lanes' marks begin.
static struct { u32 base, pages, arr, mark; } gpu_heap;

// Places in it: the end of the lanes' part, and where that was after the first
// bang; the last bang's own from low to high, where the next one's ends, where
// that was when the heap started anew, and the lowest twin.
static u64 gpu_used, gpu_first;
static u64 gpu_low, gpu_high, gpu_floor, gpu_base, gpu_last;

// Whether it starts anew with the next bang; whether what one takes was more
// than fits, which gpu_up says; and whether that has an Image that stays.
static bool gpu_anew, gpu_tight, gpu_met;

// Its shared cells lie together: where the last is, and how many fit yet.
static u64 gpu_spot_at;
static u32 gpu_spots;

// The twins by their block there over its 9 bits, and the free ones by class.
static Twin** gpu_twin;
static u32*   gpu_next;
static u32    gpu_free[NCLS_ALL];
static u32    gpu_twins;
static bool   gpu_olds;

// The blocks laid for a bang to own, those of them that came back, whether it
// has a copy of an Image's node or cell, or a cell that the program holds from
// then on; and whether its Images stay.
static u32  gpu_given, gpu_seen;
static bool gpu_copy, gpu_pin, gpu_stay;

#define gpu_page(at) (((at) - gpu_heap.base) >> PAGE_BITS)
#define gpu_word(p)  (gpu_heap.base + ((u64)(p) << PAGE_BITS))

EM_ASYNC_JS(void, gpu_js_open, (u32 kb, const u64* stat, u32 at, u32 len,
  void* heap), {
  await Module.gpu.open(kb, stat, at, len, heap);
});

EM_ASYNC_JS(int, gpu_js_state, (void), {
  return Module.gpu.state();
});

EM_JS(void, gpu_js_send, (const GpuRun* run, u32 n), {
  Module.gpu.send(run, n);
});

EM_JS(void, gpu_js_flush, (void), {
  Module.gpu.flush();
});

EM_JS(void, gpu_js_move, (const GpuRun* run, u32 n), {
  Module.gpu.move(run, n);
});

EM_ASYNC_JS(u32, gpu_js_bang, (u32 lo, u32 hi, u32 low, u32 high, bool fresh,
  const Term* drop, u32 n, const GpuRun* told, u32 m, u64* far), {
  return Module.gpu.bang({ lo, hi, low, high, fresh, drop, n, told, m, far });
});

EM_ASYNC_JS(void, gpu_js_fetch, (const GpuRun* run, u32 n), {
  await Module.gpu.fetch(run, n);
});

EM_JS(void, gpu_js_draw, (u32 lo, u32 hi, u32 w, u32 h, bool opaque), {
  Module.page.image = Module.gpu.draw(lo, hi, w, h, !!opaque);
});

EM_JS(void, gpu_js_why, (u32 code, char* text, u32 max), {
  Module.gpu.why(code, text, max);
});

EM_JS(void, gpu_js_over, (u32 code), {
  Module.gpu.over(code);
});

// Whether a ! goes to the GPU: not while its shader compiles, and never more
// if there will be none.
static bool gpu_ready(void) {
  static int state;
  state  = state != 0 ? state : gpu_js_state();
  io_gpu = state != 2;
  return state == 1;
}

static void gpu_open(u64 bytes) {
  gpu_js_open((bytes != 0 ? bytes : GPU_SPAN) >> 10, STAT_IMG, STAT_OFF,
    STAT_LEN, &gpu_heap);
  io_gpu = gpu_heap.base != 0;
  if (!io_gpu) {
    return;
  }
  if (gpu_heap.pages <= CUBE) {
    err_fail("the GPU span is under the rings, stacks and a page per lane");
  }
  u64 end  = gpu_word(gpu_heap.pages);
  gpu_far  = pool_mmap(end * 8 + gpu_heap.pages * 40 + 64);
  gpu_here = io_mem(malloc(gpu_heap.pages));
  gpu_twin = io_mem(calloc((end >> 9) + 1, sizeof *gpu_twin));
  gpu_next = io_mem(calloc((end >> 9) + 1, sizeof *gpu_next));
}

// The words at t's loc: its node's, or a shared cell's one.
static u64 gpu_len(Term t) {
  u32 n = term_aux(t);
  if (term_rfc(t)) {
    return 1;
  }
  switch (term_tag(t)) {
    case TAG_CTR:
      n = cid_arity(n);
      return n < 248 ? n : 1ull << (n - 240);
    case TAG_CLO:
      return fid_arity(n) - 1;
    case TAG_BUF:
    case TAG_ARR:
      return 1ull << blk_span(t);
  }
  err_fail("a term that cannot travel to or from the GPU");
  return 0;
}

static bool gpu_buf(Term t) {
  return term_tag(t) == TAG_BUF && !term_rfc(t);
}

// A word with no node, a static term's among them, is its own copy.
static bool gpu_bare(Term t, u64 heap) {
  return term_tag(t) <= TAG_PAK || t == TERM_HOLE || term_loc(t) < heap;
}

static Term gpu_term(Term t, u64 loc) {
  return (t & ~LOC_MASK) | loc;
}

// An Image of the device's as a term here, and that term's place in gpu_pics.
static Term gpu_hold(Term t) {
  u32 i     = gpu_idle;
  gpu_held += 1;
  if (i == 0) {
    GPU_ADD(gpu_pics, t);
    i = gpu_pics_n;
  } else {
    gpu_idle        = (u32)gpu_pics[i - 1];
    gpu_pics[i - 1] = t;
  }
  return gpu_term(t & ~RFC_BIT, GPU_AWAY | (i - 1));
}

static Term* gpu_there(Term t) {
  return gpu_pics + (term_loc(t) & ~GPU_AWAY);
}

// The program lets go of that term, whose Image the caller has.
static Term gpu_lose(Term t) {
  Term* p   = gpu_there(t);
  Term  was = *p;
  *p        = gpu_idle;
  gpu_idle  = (u32)(p - gpu_pics) + 1;
  gpu_held -= 1;
  return was;
}

static void gpu_send(GpuRuns* q, u32 at, u32 len, void* mem, u32 in) {
  GpuRun* r = q->run + q->n - 1;
  bool    s = q->n != 0 && r->in == in;
  if (s && r->at + r->len == at && (u32*)r->mem + r->len == mem) {
    r->len += len;
  } else if (s && at + len == r->at && (u32*)mem + len == r->mem) {
    *r = (GpuRun){ at, len + r->len, mem, in };
  } else {
    GPU_ROOM(q->run, q->n, q->cap)
    q->run[q->n++] = (GpuRun){ at, len, mem, in };
  }
}

static bool gpu_fits(u64 len) {
  return gpu_low >= gpu_used + len;
}

// Room for len words: none is taken once there is not enough.
static u64 gpu_room(u64 len) {
  gpu_tight = gpu_tight || !gpu_fits(len);
  return gpu_low -= gpu_tight ? 0 : len;
}

// Twin
// ----

// A twin for the block at loc: a free one, or a new one at a multiple of
// 4 KB, which the lanes' marks go by. It is old as a whole, or goes up. None
// if there is no room.
static Twin* gpu_pair(u64 loc, u32 cls, bool old) {
  u32 at        = gpu_free[cls] << 9;
  gpu_free[cls] = gpu_next[at >> 9];
  if (at == 0) {
    at = gpu_room((1ull << cls) + (gpu_low & 511));
    if (gpu_tight) {
      return NULL;
    }
    gpu_last = gpu_floor = at;
  }
  Twin* w           = io_mem(calloc(1, sizeof *w + (2ull << cls)));
  *w                = (Twin){ loc, at, cls, 4 };
  gpu_twin[at >> 9] = w;
  gpu_twins        += 1;
  gpu_olds         |= old;
  for (u64 p = 0; p < 1ull << (cls - PAGE_BITS); p += 1) {
    gpu_mark[(loc >> PAGE_BITS) + p] = (u8*)(w + 1) + p * 256;
    gpu_old[(loc >> PAGE_BITS) + p]  = old;
  }
  if (!old) {
    gpu_send(&gpu_out, at * 2, 2 << cls, CORPUS + loc, gpu_heap.arr);
  }
  return w;
}

static Twin* gpu_of(u64 loc) {
  u8* m = gpu_mark[loc >> PAGE_BITS];
  return m != NULL ? (Twin*)m - 1 : NULL;
}

OUTLINE bool gpu_part(u64 loc) {
  Twin* w = gpu_of(loc);
  u64   p = loc >> PAGE_BITS, n = 1ull << (w->cls - PAGE_BITS);
  if (w->back) {
    w->back = false;
    return true;
  }
  memset(gpu_mark + p, 0, n * sizeof *gpu_mark);
  memset(gpu_new + p, 0, n);
  memset(gpu_old + p, 0, n);
  LOCK(gpu_lock);
  gpu_twin[w->at >> 9] = NULL;
  gpu_next[w->at >> 9] = gpu_free[w->cls];
  gpu_free[w->cls]     = w->at >> 9;
  gpu_twins           -= 1;
  UNLOCK(gpu_lock);
  free(w);
  return false;
}

// Brings home what is old of a twin from the page of w on, twice as far each
// time, but for the words that the program has stored since.
OUTLINE void gpu_bring(u64 w) {
  u64 p = w >> 8, q = p;
  while (gpu_mark[q - 1] == gpu_mark[q] - 256) {
    q -= 1;
  }
  Twin* t    = (Twin*)gpu_mark[q] - 1;
  u32   at   = t->at * 2 + (u32)(p - q) * 256;
  u32   left = (1u << (t->cls - PAGE_BITS)) - (u32)(p - q);
  u32   n    = left < t->ahead ? left : t->ahead;
  u32*  far  = (u32*)gpu_far + at;
  u32*  here = (u32*)CORPUS + p * 256;
  t->ahead  *= 2;
  for (u32 i = 0; i < n; i += 1) {
    if (gpu_old[p + i]) {
      gpu_send(&gpu_in, at + i * 256, 256, far + i * 256, gpu_heap.arr);
    }
  }
  gpu_js_fetch(gpu_in.run, gpu_in.n);
  gpu_in.n = 0;
  for (u32 i = 0; i < n * 256; i += 1) {
    if (gpu_old[p + i / 256] && !gpu_mark[p + i / 256][i % 256]) {
      here[i] = far[i];
    }
  }
  memset(gpu_old + p, 0, n);
}

// All that is old comes home: the program is about to fork, and a thread of
// the pool cannot wait for the device.
static void gpu_rest(void) {
  u64 end  = gpu_olds ? gpu_word(gpu_heap.pages) >> 9 : 0;
  gpu_olds = false;
  for (u64 i = 0; i < end; i += 1) {
    Twin* w = gpu_twin[i];
    if (w != NULL) {
      w->ahead = 1u << (w->cls - PAGE_BITS);
      gpu_look(w->loc, 1ull << w->cls);
    }
  }
}

// Up
// --

// A bang's part of the heap begins, under all that stays. Over the last one's:
// if the lanes left some of that to free, they do.
static void gpu_start(void) {
  if (!gpu_anew) {
    gpu_js_flush();
  }
  gpu_low   = gpu_high = gpu_floor;
  gpu_spots = gpu_given = 0;
  gpu_copy  = gpu_pin = gpu_met = false;
}

// Room for a node that goes up, all of its class's block, since a lane may
// make another node of it.
static u64 gpu_node(Env e, u64 len, GpuWhose of) {
  u32 cls    = cls_fit(len);
  u64 l      = gpu_room(1ull << cls);
  gpu_given += of == GPU_OWN;
  return l;
}

// Room for a shared cell, beside the last one.
static u64 gpu_spot(Env e, bool mine) {
  if (gpu_spots == 0) {
    gpu_spots   = 64;
    gpu_spot_at = gpu_room(64) + 64;
  }
  gpu_spots   -= 1;
  gpu_spot_at -= 1;
  gpu_given += mine;
  return gpu_spot_at;
}

// The term at `from` goes to the device's word `to`, now if it is a word. An
// Image the device has changes hands: the program's drop finds none.
static void gpu_lay(Term* from, u32 to, GpuWhose of) {
  Term t = *from;
  if (gpu_away(t)) {
    gpu_met     = true;
    gpu_far[to] = of == GPU_OWN ? gpu_lose(t) : *gpu_there(t);
    *from       = of == GPU_OWN ? 0 : t;
  } else if (gpu_bare(t, HEAP_OFF)) {
    gpu_far[to] = t;
  } else {
    GPU_ADD(gpu_job, t, to, false, of);
  }
}

// A shared cell goes over once, and its copy counts the references that came,
// but for lent ones, and one more if the program has others: no lane is then
// its last owner. For an Image that the device has its own cell goes, counted
// too, or a new one, which the program holds from then on if it has others; but
// for a lent one its term there does. An array of nodes that the program has too
// is the bang's until it comes home.
static Term gpu_share(Env e, Term t, GpuWhose of) {
  u64  at   = term_loc(t);
  u64  was  = CORPUS[at];
  bool mine = of == GPU_OWN && (was & RFC_CNT) == 1;
  Term in   = gpu_term(t & ~RFC_BIT, was >> 24);
  Term arr  = term_tag(in) == TAG_ARR && !mine && of != GPU_LENT ? in : 0;
  Term far  = gpu_away(in) ? *gpu_there(in) : 0;
  if ((was & RFC_CNT) == 0) {
    gpu_far[was >> 24] += of != GPU_LENT;
    return gpu_term(t, was >> 24);
  }
  gpu_met |= far != 0;
  if (far != 0 && mine) {
    gpu_lose(in);
    CORPUS[at] = was = 1;
  }
  if (term_rfc(far) && !mine && of != GPU_LENT) {
    GPU_ADD(gpu_drop, term_pak(0, term_loc(far)));
  }
  if (term_rfc(far) || (far != 0 && of == GPU_LENT)) {
    return far;
  }
  u64 l      = gpu_spot(e, mine);
  gpu_far[l] = !mine + (of != GPU_LENT) + (term_loc(far) << 24);
  CORPUS[at] = l << 24;
  gpu_copy  |= !mine && of != GPU_LENT && gpu_pic(in);
  if (far == 0) {
    GPU_ADD(gpu_job, in, l, true, mine || arr != 0 ? GPU_OWN
      : of == GPU_LENT ? GPU_LENT : GPU_COPY);
  } else if (!mine) {
    *gpu_there(in) = gpu_term(t, l);
    gpu_pin        = true;
  }
  GPU_ADD(gpu_cells, at, was, 0, l, mine, !mine || term_tag(in) != TAG_ARR,
    arr);
  return gpu_term(t, l);
}

// A small array goes whole; to a twin, the words the program stored since.
// The lanes may store in one that the program has a handle of too, by an
// Array.fork: it is in a shared cell, and a small one comes home to its block.
static u64 gpu_array(Env e, Term t, GpuWhose of, bool cell) {
  u64 loc = term_loc(t);
  u32 cls = blk_span(t);
  if (cls < TWIN_CLS) {
    u64 l = gpu_room(1ull << cls);
    gpu_send(&gpu_out, l * 2, 2 << cls, CORPUS + loc, gpu_heap.arr);
    if (cell) {
      gpu_send(&gpu_in, l * 2, 2 << cls, CORPUS + loc, gpu_heap.arr);
    }
    gpu_given += of == GPU_OWN;
    return l;
  }
  Twin* w = gpu_of(loc);
  w       = w != NULL ? w : gpu_pair(loc, cls, false);
  if (w == NULL) {
    return 0;
  }
  for (u32 p = 0; p < 1u << (cls - PAGE_BITS); p += 1) {
    u8* m = gpu_mark[(loc >> PAGE_BITS) + p];
    for (u32 i = 0; gpu_new[(loc >> PAGE_BITS) + p] && i < 256; i += 1) {
      if (m[i]) {
        gpu_send(&gpu_out, w->at * 2 + p * 256 + i, 1,
          (u32*)(CORPUS + loc) + p * 256 + i, gpu_heap.arr);
        m[i] = 0;
      }
    }
    gpu_new[(loc >> PAGE_BITS) + p] = 0;
  }
  u32 at = gpu_heap.mark + (w->at >> 9);
  gpu_send(&gpu_told, at, 1 << (cls - 9), (u32*)gpu_far + at, 1);
  gpu_given += of == GPU_OWN && w->at < gpu_high;
  return w->at;
}

// Whether more is laid. With no room left it is not, but if the program holds an
// Image there the rest is looked through, until that is met or not.
static bool gpu_lays(void) {
  return !gpu_tight || (gpu_held != 0 && !gpu_met);
}

// What was laid does not go up: the arrays' words that were to are marked again.
static void gpu_unlay(void) {
  for (; gpu_out.n != 0; gpu_out.n -= 1) {
    GpuRun* r = gpu_out.run + gpu_out.n - 1;
    for (u32 i = 0; i < r->len; i += 1) {
      gpu_set((u32*)r->mem - (u32*)CORPUS + i);
    }
  }
  gpu_job_n = gpu_in.n = gpu_told.n = 0;
  gpu_tight = false;
}

// Lays what the jobs ask for and all it holds, and sends this side's part of
// the heap whole, since every other word of it may be a cell's; then arrays
// over it, and a shared cell's count to the other buffer. False if it is more
// than there is room for, or is not to go (over) and has no Image that stays:
// then all is here as it was.
static bool gpu_up(Env e, bool over) {
  gpu_cells_n = 0;
  while (gpu_job_n != 0 && gpu_lays()) {
    GpuJob j = gpu_job[--gpu_job_n];
    Term   t;
    if (term_rfc(j.t)) {
      t = gpu_share(e, j.t, j.of);
    } else if (gpu_buf(j.t)) {
      t = gpu_term(j.t, gpu_array(e, j.t, j.of, j.cell));
    } else {
      u64 len = gpu_len(j.t);
      t       = gpu_term(j.t, gpu_node(e, len, j.of));
      for (u64 i = 0; i < len && gpu_lays(); i += 1) {
        gpu_lay(CORPUS + term_loc(j.t) + i, term_loc(t) + (gpu_tight ? 0 : i),
          j.of);
      }
      gpu_copy |= j.of == GPU_COPY && gpu_pic(j.t);
    }
    gpu_far[j.to] = j.cell ? gpu_far[j.to] + (term_loc(t) << 24) : t;
  }
  for (u32 i = 0; i < gpu_cells_n; i += 1) {
    GpuCell* c      = gpu_cells + i;
    CORPUS[c->at]   = c->was;
    c->there        = gpu_far[c->to];
    gpu_far[c->to] &= ~(u64)RFC_CNT;
  }
  if (gpu_tight || (over && !gpu_met)) {
    gpu_unlay();
    return false;
  }
  GpuRun all = { gpu_low * 2, (gpu_high - gpu_low) * 2, gpu_far + gpu_low, 0 };
  gpu_js_send(&all, 1);
  gpu_js_send(gpu_out.run, gpu_out.n);
  gpu_out.n = 0;
  for (u32 i = 0; i < gpu_cells_n; i += 1) {
    GpuCell* c     = gpu_cells + i;
    gpu_far[c->to] = c->there & RFC_CNT;
    c->there      ^= gpu_far[c->to];
    gpu_send(&gpu_out, c->to * 2, 2, gpu_far + c->to, 1);
  }
  gpu_js_send(gpu_out.run, gpu_out.n);
  gpu_out.n = 0;
  gpu_floor = gpu_pin ? gpu_low : gpu_floor;
  return true;
}

// Home
// ----

static void gpu_ask(Term t, u64 to) {
  if (gpu_bare(t, gpu_heap.base)) {
    CORPUS[to] = t;
  } else if (gpu_stay && gpu_pic(t)) {
    CORPUS[to] = gpu_hold(t);
  } else {
    GPU_ADD(gpu_get, t, to);
  }
}

// t's block has come home: the next bang frees it, if it is the lanes' and no
// Image's, which goes as a whole; or the last bang owned it and gave it back.
static void gpu_done(Term t, u32 cls) {
  u64 at = term_loc(t);
  if (at >= gpu_used) {
    gpu_seen += at < gpu_high;
  } else if (!gpu_pic(t)) {
    GPU_ADD(gpu_drop, RFC_BIT | term_blk(false, cls + 1, at));
  }
}

// Whether len words of nodes are here.
static bool gpu_come(u64 at, u64 len) {
  bool ok = true;
  if (at + len > gpu_word(gpu_heap.pages)) {
    err_fail("the GPU left a term past its heap");
  }
  for (u64 p = gpu_page(at); p <= gpu_page(at + len - 1); p += 1) {
    ok = ok && gpu_here[p];
  }
  return ok;
}

// Brings their pages, and those after them that are not here, as many as
// gpu_ahead says, of the lanes' part or of what the bangs were given.
static void gpu_want(u64 at, u64 len) {
  u64 p   = gpu_page(at);
  u64 end = gpu_page(at + len - 1);
  u64 max = gpu_page((at < gpu_used ? gpu_used : gpu_last) + PAGE_LEN - 1);
  max     = max < end + gpu_ahead ? max : end + gpu_ahead;
  for (; p <= end || (p < max && !gpu_here[p]); p += 1) {
    if (!gpu_here[p]) {
      gpu_send(&gpu_in, gpu_word(p) * 2, PAGE_LEN * 2, gpu_far + gpu_word(p),
        0);
    }
    gpu_here[p] = 1;
  }
}

// Brings the small arrays and what the late jobs wait for, with more of the
// heap after each, twice as much every time, so a list laid out in order
// takes a few fetches. Whether there are jobs again.
static bool gpu_fetch(void) {
  for (; gpu_late_n != 0; gpu_late_n -= 1) {
    GpuGet j = gpu_late[gpu_late_n - 1];
    gpu_want(term_loc(j.t), gpu_len(j.t));
    GPU_ADD(gpu_get, j.t, j.to);
  }
  gpu_ahead *= 2;
  if (gpu_in.n != 0) {
    gpu_js_fetch(gpu_in.run, gpu_in.n);
    gpu_in.n = 0;
  }
  return gpu_get_n != 0;
}

// The cell of ours that went up as t, with the last bang: they lie downwards.
static GpuCell* gpu_known(Term t) {
  u64 at = term_loc(t);
  u32 a  = 0, b = term_rfc(t) && at < gpu_high ? gpu_cells_n : 0;
  while (a < b) {
    u32 m = (a + b) / 2;
    if (gpu_cells[m].to == at) {
      return gpu_cells + m;
    }
    a = gpu_cells[m].to > at ? m + 1 : a;
    b = gpu_cells[m].to > at ? b : m;
  }
  return NULL;
}

// The block here for an array of the device's. One that a bang owned and
// hands back is the one it left from; a big one the lanes made has a twin,
// if there is room for it.
static u64 gpu_block(Env e, Term t) {
  u64 at  = term_loc(t);
  u32 cls = blk_span(t);
  if (cls >= TWIN_CLS && at >= gpu_used) {
    Twin* w   = gpu_twin[at >> 9];
    w->back   = true;
    gpu_seen += at < gpu_high;
    return w->loc;
  }
  u64 l = heap_alloc(e, cls);
  if (cls >= TWIN_CLS && (gpu_free[cls] != 0 || gpu_fits(2ull << cls))) {
    gpu_send(&gpu_made, at * 2, 2 << cls,
      (void*)((uintptr_t)gpu_pair(l, cls, true)->at * 8), 0);
  } else {
    gpu_send(&gpu_in, at * 2, 2 << cls, CORPUS + l, gpu_heap.arr);
  }
  gpu_done(t, cls);
  return l;
}

// A shared cell comes home once, and ours counts the references that came. If
// it is a copy of ours, ours has one more.
static u64 gpu_back(Env e, Term t) {
  GpuCell* c = gpu_known(t);
  if (c != NULL && c->same) {
    gpu_seen += c->mine;
    c->mine   = false;
    rfc_bump(e, c->at, 1);
    return c->at;
  }
  u64* was = c != NULL ? &c->there : gpu_far + term_loc(t);
  u64  l   = *was >> 24;
  if ((*was & 1) != 0) {
    CORPUS[l] += 1;
    return l;
  }
  GPU_ADD(gpu_get, gpu_term(t & ~RFC_BIT, l), 0);
  l         = heap_alloc(e, 0);
  CORPUS[l] = 1;
  *was      = l << 24 | 1;
  gpu_get[gpu_get_n - 1].to = RFC_BIT | l;
  gpu_done(t, 0);
  return l;
}

// Copies home what the jobs ask for and all it holds.
static void gpu_down(Env e) {
  while (gpu_get_n != 0 || gpu_fetch()) {
    GpuGet j   = gpu_get[--gpu_get_n];
    u64    at  = term_loc(j.t);
    u64    len = gpu_len(j.t);
    u64    l;
    if (gpu_buf(j.t)) {
      l = gpu_block(e, j.t);
    } else if (gpu_known(j.t) == NULL && !gpu_come(at, len)) {
      GPU_ADD(gpu_late, j.t, j.to);
      continue;
    } else if (term_rfc(j.t)) {
      l = gpu_back(e, j.t);
    } else {
      l = heap_alloc(e, cls_fit(len));
      for (u64 i = 0; i < len; i += 1) {
        gpu_ask(gpu_far[at + i], l + i);
      }
      gpu_done(j.t, cls_fit(len));
    }
    if ((j.to & RFC_BIT) != 0) {
      CORPUS[j.to & ~RFC_BIT] += l << 24;
    } else {
      CORPUS[j.to] = gpu_term(j.t, l);
    }
  }
}

// Bang
// ----

// The device's heap starts anew: what the bangs left there is nobody's.
static void gpu_fresh(void) {
  if (gpu_twins == 0) {
    memset(gpu_free, 0, sizeof gpu_free);
    gpu_last = gpu_word(gpu_heap.pages) & ~511ull;
  }
  gpu_used   = gpu_heap.base;
  gpu_floor  = gpu_base = gpu_last;
  gpu_drop_n = 0;
  gpu_anew   = true;
}

// The lanes' marks say what is old here of the arrays the bang had.
static void gpu_aged(void) {
  for (; gpu_told.n != 0; gpu_told.n -= 1) {
    GpuRun* r = gpu_told.run + gpu_told.n - 1;
    Twin*   w = NULL;
    for (u32 i = 0; i < r->len; i += 1) {
      u32 at = r->at + i - gpu_heap.mark;
      w      = gpu_twin[at] != NULL ? gpu_twin[at] : w;
      if (((u32*)r->mem)[i] != 0) {
        w->ahead = 4;
        gpu_olds = true;
        memset(gpu_old + ((w->loc + (at << 9) - w->at) >> PAGE_BITS), 1, 4);
      }
    }
  }
}

// All there is in doubt once a bang fails: until the lanes hear of it they run
// on, with blocks that are not theirs. So the device is emptied, the program's
// constants sent again and no array has a twin; but not if it alone has an
// Image, or a word that is old here.
static bool gpu_void(void) {
  u64 end = gpu_word(gpu_heap.pages) >> 9;
  if (gpu_held != 0 || gpu_met) {
    return false;
  }
  for (u64 i = 0; i < end; i += 1) {
    Twin* w = gpu_twin[i];
    if (w != NULL && memchr(gpu_old + (w->loc >> PAGE_BITS), 1,
      1ull << (w->cls - PAGE_BITS)) != NULL) {
      return false;
    }
  }
  for (u64 i = 0; i < end; i += 1) {
    if (gpu_twin[i] != NULL) {
      gpu_part(gpu_twin[i]->loc);
    }
  }
  GpuRun stat = { STAT_OFF * 2, STAT_LEN * 2, (void*)STAT_IMG, 0 };
  gpu_js_send(&stat, 1);
  gpu_in.n = gpu_told.n = 0;
  return true;
}

// The root's words come home, and the arrays of nodes that both sides have. An
// Image that stays may hold a node that this side laid, unless the bang owned
// all of those and each is gone or back: then no other bang lays anything there
// while an Image is held.
static void gpu_root(Env e, u32 n, u32 gone) {
  u32 held = gpu_held;
  memset(gpu_here, 0, gpu_heap.pages);
  gpu_ahead = 256;
  gpu_seen  = 0;
  gpu_stay  = true;
  for (u32 i = 0; i < n; i += 1) {
    gpu_ask(gpu_far[H_ROOT_WORD + i], H_ROOT_WORD + i);
  }
  for (u32 i = 0; i < gpu_cells_n; i += 1) {
    GpuCell* c = gpu_cells + i;
    if (c->arr != 0) {
      CORPUS[c->at] &= RFC_CNT;
      GPU_ADD(gpu_get, gpu_term(c->arr, c->there >> 24), RFC_BIT | c->at);
    }
  }
  gpu_down(e);
  for (u32 i = 0; i < gpu_cells_n; i += 1) {
    term_sink(e, gpu_cells[i].arr);
  }
  if (gpu_held != held && (gpu_copy || gone + gpu_seen != gpu_given)) {
    gpu_floor = gpu_low;
  }
}

// The Images that the program holds come home and go up again, to a heap that
// starts anew.
static void gpu_again(Env e) {
  u32 n       = gpu_pics_n;
  u64 l       = heap_alloc(e, cls_fit(n));
  gpu_cells_n = 0;
  gpu_stay    = false;
  for (u32 i = 0; i < n; i += 1) {
    gpu_ask(gpu_pics[i], l + i);
  }
  gpu_down(e);
  gpu_fresh();
  gpu_start();
  u64 to = gpu_room(n);
  for (u32 i = 0; i < n; i += 1) {
    gpu_lay(e.mem + l + i, to + i, GPU_OWN);
  }
  if (!gpu_up(e, false)) {
    err_post(e.mem, ERR_HEAP);
  }
  for (u32 i = 0; i < n; i += 1) {
    gpu_pics[i] = gpu_far[to + i];
    term_sink(e, e.mem[l + i]);
  }
  heap_free(e, cls_fit(n), l);
  gpu_floor = gpu_base = gpu_low;
}

// Is it time for that: the drops to come, or what the bangs left in this side's
// part of the heap, are too much; or the lanes' part is near its end and grew
// that far since its first bang, by what copies hold and by what lanes freed,
// which each keeps for itself.
static bool gpu_full(void) {
  u64 part = (gpu_floor - gpu_heap.base) / 4;
  return gpu_drop_n > GPU_DROPS
    || gpu_base - gpu_floor > gpu_heap.pages * PAGE_LEN / 4
    || (gpu_used > gpu_heap.base + part * 3 && gpu_used > gpu_first + part);
}

// The cores run a bang, and find here all it takes.
static void gpu_cores(u64* H) {
  gpu_rest();
  pool_open();
  a32_store(a32_at(H, H_CURSOR), 1);
  cube_run(H, false);
}

// The errors that are a limit of the lanes', not the program's: the queue, the
// heap, a function they do not have, a stack, a loop. The cores then run the bang
// anew, whose arguments the program still has.
#define GPU_OVER (1u << ERR_RING | 1u << ERR_HEAP | 1u << ERR_FIDS \
  | 1u << ERR_DEEP | 1u << 10)

// What is known of a def's bangs: nothing yet, that one ended on the device, or
// that one passed a limit there. Before one of the first kind what is old comes
// home, or it could not be undone; and the cores run those of the last.
static enum { GPU_NEW, GPU_FINE, GPU_PAST } gpu_def[1u << 16];

static void gpu_yield(u64* H, u32 fid, u32 ec) {
  if (gpu_def[fid] != GPU_PAST) {
    gpu_js_over(ec);
  }
  gpu_def[fid]     = GPU_PAST;
  *ring_get(H, 0) -= 1;
  gpu_cores(H);
}

// The bang cube_run hands over, its task alone on ring 0. Until the shader is
// there the cores run it. Else what it takes goes up, and what it owns before
// what is lent (the last job is the first done), since a cell that is lent has
// no references counted under it. The program waits; then what the bang gives
// comes home, and the program lets go of what the bang owned.
static void gpu_pass(u64* H) {
  Env  e     = { H, ALC[0] };
  u32* get   = ring_get(H, 0);
  Term t     = *ring_slot(H, 0, *get) & ~RFC_BIT;
  u32  fid   = term_aux(t);
  bool here  = gpu_held == 0;
  H[H_FRONT] = 0;
  if (!gpu_ready() || (gpu_def[fid] == GPU_PAST && here)) {
    gpu_cores(H);
    return;
  }
  if (gpu_def[fid] == GPU_NEW && here) {
    gpu_rest();
  }
  u32  ar    = fid_arity(fid);
  u64  a     = term_loc(t);
  *get      += 1;
  if (here) {
    gpu_fresh();
  }
  gpu_low = gpu_floor;
  for (u32 i = 0; i < ar; i += 1) {
    Term x = H[a + i];
    x      = term_rfc(x) ? gpu_term(x & ~RFC_BIT, H[term_loc(x)] >> 24) : x;
    if (gpu_buf(x) && blk_span(x) >= TWIN_CLS && gpu_of(term_loc(x)) == NULL) {
      gpu_pair(term_loc(x), blk_span(x), false);
    }
  }
  gpu_start();
  u64 l = gpu_node(e, ar + 2, GPU_OWN);
  for (u32 j = 0; j < 2 * ar; j += 1) {
    u32 i = j % ar;
    if (BANG_LENT(fid, i) == (j < ar)) {
      gpu_lay(H + a + i, l + i, j < ar ? GPU_LENT : GPU_OWN);
    }
  }
  gpu_far[l + ar]     = TERM_HOLE;
  gpu_far[l + ar + 1] = 0;
  if (!gpu_up(e, gpu_def[fid] == GPU_PAST)) {
    gpu_met ? err_post(H, ERR_HEAP) : gpu_yield(H, fid, ERR_HEAP);
    return;
  }
  t        = term_tsk(fid, l);
  u32 n    = gpu_drop_n < GPU_DROPS ? gpu_drop_n : GPU_DROPS;
  u32 gone = gpu_js_bang((u32)t, t >> 32, gpu_low, gpu_high, gpu_anew,
    gpu_drop + gpu_drop_n - n, n, gpu_told.run, gpu_told.n, gpu_far);
  u32 ec   = (u32)gpu_far[H_ERROR_CODE];
  u32 done = (u32)gpu_far[H_ROOT_DONE];
  if ((GPU_OVER >> ec & 1) != 0 && gpu_void()) {
    gpu_yield(H, fid, ec);
    return;
  }
  if (ec > ERR_CNTS) {
    static char why[256];
    gpu_js_why(ec, why, sizeof why);
    err_fail(why);
  }
  if (ec != 0) {
    err_post(H, ec);
  }
  gpu_def[fid] = gpu_def[fid] == GPU_PAST ? GPU_PAST : GPU_FINE;
  gpu_drop_n  -= n;
  gpu_used    = gpu_word((u32)gpu_far[H_BUMP]);
  gpu_first   = gpu_anew ? gpu_used : gpu_first;
  gpu_anew    = false;
  gpu_aged();
  gpu_root(e, done - 1, gone);
  if (gpu_made.n != 0) {
    gpu_js_move(gpu_made.run, gpu_made.n);
    gpu_made.n = 0;
  }
  for (u32 i = 0; i < ar; i += 1) {
    if (!BANG_LENT(fid, i)) {
      term_sink(e, H[a + i]);
    }
  }
  heap_free(e, cls_fit(ar + 2), a);
  if (gpu_held != 0 && gpu_full()) {
    gpu_again(e);
  }
  a32_store_rel(a32_at(H, H_ROOT_DONE), done);
}

#else

#define gpu_open(bytes)

static void gpu_pass(u64* H) {
}

#endif

#if BANGS && !HOST_IMAGE && defined(CID_Qua)

// The program drops an Image of the device's.
OUTLINE void gpu_shed(Term t) {
  LOCK(gpu_lock);
  t = gpu_lose(t);
  GPU_ADD(gpu_drop, (t & ~RFC_BIT) | (term_rfc(t) ? 1ull << 62 : 0));
  UNLOCK(gpu_lock);
}

// Whether an Image is the device's, or a part of it.
static bool gpu_partly(Term t) {
  u64  l = term_triv(t) ? 0 : term_peek(CORPUS, t);
  bool q = (l & GPU_AWAY) != 0;
  for (u32 i = 0; l != 0 && !q && i < 4; i += 1) {
    q = gpu_partly(CORPUS[l + i]);
  }
  return q;
}

// Draws an Image that is, on the device, with what is not laid there.
static bool gpu_draw(Env e, Term t, u32 w, u32 h, bool opaque) {
  if (gpu_held == 0 || !gpu_partly(t)) {
    return false;
  }
  gpu_lay(&t, H_ROOT_WORD, GPU_LENT);
  if (gpu_job_n != 0) {
    gpu_start();
    if (!gpu_up(e, false)) {
      err_post(e.mem, ERR_HEAP);
    }
  }
  t = gpu_far[H_ROOT_WORD];
  gpu_js_draw((u32)t, t >> 32, w, h, opaque);
  return true;
}

#else

#define gpu_draw(e, t, w, h, opaque) false

#endif

// The cores keep their heap, and the device's opens beside it: the program
// starts with its ! on the cores, while the shader compiles.
static u64* gpu_setup(bool gpu, long threads, u64 bytes) {
  u64* H = corpus_setup(false, threads, 0);
  if (gpu) {
    gpu_open(bytes);
  }
  return H;
}

#define corpus_setup gpu_setup
#undef gpu_probe
#define gpu_probe() NULL
