// The `!` on a page's GPU, which shares no memory with the program. What a
// bang's task holds is copied to the device's heap and what its root holds is
// copied home, through gpu_far: this side's view of the device's corpus, place
// for place. gpu_put says whether a term travels and gpu_copy how, for both
// ways and for nothing else; today every node does, so the device's heap
// starts anew with every bang. web_gpu.js holds the device and runs the rounds.

// The device's corpus, in bytes, where --gpu gives no size.
#define GPU_SPAN (256ull << 20)
// A shared cell's copy: in the cell itself, meanwhile, and in a job's `to`.
#define GPU_CELL (1ull << 63)

// u64 words that travel as they are: the device's place, how many, ours, and
// whether they are a u32 array's, which the device may keep apart.
typedef struct { u32 at, len; u64* mem; u32 buf; } GpuRun;

// A term to copy and the word its copy goes to.
typedef struct { Term t; u64 to; } GpuJob;

// A shared cell that names its copy, what it held and where the copy is.
typedef struct { u64 at, was, to; } GpuCell;

// An array the bang owned: its place on the device, its words, its block.
typedef struct { u64 at, len, loc; } GpuOwn;

#define GPU_LIST(T, v) \
  static T*  v; \
  static u32 v##_n, v##_cap;

#define GPU_ADD(v, ...) do { \
  if (v##_n == v##_cap) { \
    v##_cap = 2 * v##_cap + 64; \
    v       = io_mem(realloc(v, v##_cap * sizeof *v)); \
  } \
  v[v##_n++] = (__typeof__(*v)){ __VA_ARGS__ }; \
} while (0)

GPU_LIST(GpuRun, gpu_run)
GPU_LIST(GpuJob, gpu_job)
GPU_LIST(GpuJob, gpu_late)
GPU_LIST(GpuCell, gpu_cell)
GPU_LIST(GpuOwn, gpu_own)

static u64* gpu_far;
static u8*  gpu_here;
static u64  gpu_top;
static u64  gpu_ahead;
// The device's heap: its first word, and its pages.
static struct { u32 base, pages; } gpu_heap;

// The trip under way: home or not, from where, to where.
static bool gpu_home;
static u64* gpu_src;
static u64* gpu_dst;

#define gpu_page(at) (((at) - gpu_heap.base) >> PAGE_BITS)
#define gpu_word(p)  (gpu_heap.base + ((u64)(p) << PAGE_BITS))

EM_ASYNC_JS(void, gpu_js_open, (u32 kb, const u64* stat, u32 at, u32 len,
  void* heap), {
  await Module.gpu.open(kb, stat, at, len, heap);
});

EM_ASYNC_JS(int, gpu_js_state, (void), {
  return Module.gpu.state();
});

EM_JS(void, gpu_js_send, (const GpuRun* run, u32 n, bool counts), {
  Module.gpu.send(run, n, counts);
});

EM_ASYNC_JS(void, gpu_js_bang, (u32 lo, u32 hi, u32 pages, u64* head), {
  await Module.gpu.bang(lo, hi, pages, head);
});

EM_ASYNC_JS(void, gpu_js_fetch, (const GpuRun* run, u32 n), {
  await Module.gpu.fetch(run, n);
});

EM_JS(void, gpu_js_why, (u32 code, char* text, u32 max), {
  Module.gpu.why(code, text, max);
});

// The cores keep their heap, and the device's opens beside it: the program
// starts with its ! on the cores, while the shader compiles.
static u64* gpu_setup(bool gpu, long threads, u64 bytes) {
  u64* H = corpus_setup(false, threads, 0);
  if (gpu) {
    gpu_js_open((bytes != 0 ? bytes : GPU_SPAN) >> 10, STAT_IMG, STAT_OFF,
      STAT_LEN, &gpu_heap);
    io_gpu = gpu_heap.base != 0;
  }
  if (io_gpu && gpu_heap.pages <= CUBE) {
    err_fail("the GPU span is under the rings, stacks and a page per lane");
  }
  if (io_gpu) {
    gpu_far  = pool_mmap(gpu_word(gpu_heap.pages) * 8);
    gpu_here = io_mem(malloc(gpu_heap.pages));
  }
  return H;
}

#define corpus_setup gpu_setup
#undef gpu_probe
#define gpu_probe() NULL

// Whether a ! goes to the GPU: not while its shader compiles, and never more
// if there will be none.
static bool gpu_ready(void) {
  static int state;
  state  = state != 0 ? state : gpu_js_state();
  io_gpu = state != 2;
  return state == 1;
}

static void gpu_way(bool home) {
  gpu_home = home;
  gpu_src  = home ? gpu_far : CORPUS;
  gpu_dst  = home ? CORPUS : gpu_far;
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

static void gpu_send(u64 at, u64 len, u64* mem, bool buf) {
  GpuRun* r = gpu_run + gpu_run_n - 1;
  if (gpu_run_n != 0 && r->at + r->len == at && r->mem + r->len == mem
    && r->buf == buf) {
    r->len += len;
  } else {
    GPU_ADD(gpu_run, at, len, mem, buf);
  }
}

// A word with no node, a static term's among them, is its own copy.
static void gpu_put(Term t, u64 to) {
  if (term_tag(t) <= TAG_PAK || t == TERM_HOLE
    || term_loc(t) < (gpu_home ? gpu_heap.base : HEAP_OFF)) {
    gpu_dst[to] = t;
  } else {
    GPU_ADD(gpu_job, t, to);
  }
}

// Room for a copy of len words. On the device a block of a page or more
// starts a page.
static u64 gpu_room(Env e, u64 len) {
  u32 cls = cls_fit(len);
  if (gpu_home) {
    return heap_alloc(e, cls);
  }
  u64 l   = len < PAGE_LEN ? gpu_top : gpu_word(gpu_page(gpu_top + PAGE_LEN - 1));
  gpu_top = l + (1ull << cls);
  if (gpu_top > gpu_word(gpu_heap.pages)) {
    err_post(e.mem, ERR_HEAP);
  }
  return l;
}

// Room for a node, which goes up from gpu_far.
static u64 gpu_node(Env e, u64 len) {
  u64 l = gpu_room(e, len);
  if (!gpu_home) {
    gpu_send(l, 1ull << cls_fit(len), gpu_far + l, false);
  }
  return l;
}

// A shared cell goes over once, and its copy counts the references that came.
static u64 gpu_share(Env e, Term t) {
  u64 at  = term_loc(t);
  u64 was = gpu_src[at];
  u64 l   = was & ~GPU_CELL;
  if (l != was) {
    gpu_dst[l] += 1;
    return l;
  }
  l           = gpu_node(e, 1);
  gpu_dst[l]  = 1;
  gpu_src[at] = GPU_CELL | l;
  GPU_ADD(gpu_cell, at, was, l);
  GPU_ADD(gpu_job, (t & ~(RFC_BIT | LOC_MASK)) | was >> 24, GPU_CELL | l);
  return l;
}

// The block an array comes home to: the one it left from, if the bang owned
// it and hands it back.
static u64 gpu_block(Env e, u64 at, u64 len) {
  for (u32 i = 0; i < gpu_own_n; i += 1) {
    if (gpu_own[i].at == at && gpu_own[i].len == len) {
      gpu_own[i].at = 0;
      return gpu_own[i].loc;
    }
  }
  return heap_alloc(e, cls_fit(len));
}

// A node goes over whole and its terms follow; a u32 array's words go between
// its block here and the device with no copy between.
static u64 gpu_copy(Env e, Term t) {
  u64 at  = term_loc(t);
  u64 len = gpu_len(t);
  if (gpu_buf(t)) {
    u64 l = gpu_home ? gpu_block(e, at, len) : gpu_room(e, len);
    gpu_send(gpu_home ? at : l, len, CORPUS + (gpu_home ? l : at), true);
    return l;
  }
  u64 l = gpu_node(e, len);
  for (u64 i = 0; i < len; i += 1) {
    gpu_put(gpu_src[at + i], l + i);
  }
  return l;
}

// Whether t can be copied home now: an array's words need not have come.
static bool gpu_came(Term t) {
  u64  at  = term_loc(t);
  u64  end = at + gpu_len(t) - 1;
  bool ok  = true;
  if (end >= gpu_top) {
    err_fail("the GPU left a term past its heap");
  }
  for (u64 p = gpu_page(at); ok && p <= gpu_page(end); p += 1) {
    ok = gpu_here[p];
  }
  return ok || gpu_buf(t);
}

// Brings the arrays, what the late jobs wait for and more of the heap after
// each, twice as much every time, so a list laid out in order takes a few
// fetches. Whether there are jobs again.
static bool gpu_fetch(void) {
  for (; gpu_late_n != 0; gpu_late_n -= 1) {
    GpuJob j   = gpu_late[gpu_late_n - 1];
    u64    p   = gpu_page(term_loc(j.t));
    u64    end = gpu_page(term_loc(j.t) + gpu_len(j.t) - 1);
    u64    max = gpu_page(gpu_top) < end + gpu_ahead ? gpu_page(gpu_top)
      : end + gpu_ahead;
    for (; p <= end || (p < max && !gpu_here[p]); p += 1) {
      if (!gpu_here[p]) {
        gpu_send(gpu_word(p), PAGE_LEN, gpu_far + gpu_word(p), false);
      }
      gpu_here[p] = 1;
    }
    GPU_ADD(gpu_job, j.t, j.to);
  }
  gpu_ahead *= 2;
  if (gpu_run_n != 0) {
    gpu_js_fetch(gpu_run, gpu_run_n);
    gpu_run_n = 0;
  }
  return gpu_job_n != 0;
}

// Copies what the jobs ask for and all it holds, to the device or home.
static void gpu_trip(Env e) {
  gpu_cell_n = 0;
  while (gpu_job_n != 0 || (gpu_home && gpu_fetch())) {
    GpuJob j = gpu_job[--gpu_job_n];
    if (gpu_home && !gpu_came(j.t)) {
      GPU_ADD(gpu_late, j.t, j.to);
      continue;
    }
    u64 l = term_rfc(j.t) ? gpu_share(e, j.t) : gpu_copy(e, j.t);
    if (j.to & GPU_CELL) {
      gpu_dst[j.to & ~GPU_CELL] += l << 24;
    } else {
      gpu_dst[j.to] = (j.t & ~LOC_MASK) | l;
    }
  }
  for (u32 i = 0; i < gpu_cell_n; i += 1) {
    gpu_src[gpu_cell[i].at] = gpu_cell[i].was;
  }
}

// Sends what a trip left: nodes and arrays, then the shared cells' counts,
// which the device keeps apart.
static void gpu_up(void) {
  gpu_js_send(gpu_run, gpu_run_n, false);
  for (u32 i = 0; i < gpu_cell_n; i += 1) {
    gpu_far[gpu_cell[i].to] &= RFC_CNT;
  }
  if (gpu_cell_n != 0) {
    gpu_js_send(gpu_run, gpu_run_n, true);
  }
  gpu_run_n = 0;
}

// The bang cube_run hands over, its task alone on ring 0. Until the shader is
// there the cores run it. Else its arguments go up and the program waits; then
// it lets go of those the bang owned, but for the block of a u32 array, and
// the root's words come home.
static void gpu_pass(u64* H) {
  H[H_FRONT] = 0;
  if (!gpu_ready()) {
    pool_open();
    a32_store(a32_at(H, H_CURSOR), 1);
    cube_run(H, false);
    return;
  }
  Env  e   = { H, ALC[0] };
  u32* get = ring_get(H, 0);
  Term t   = *ring_slot(H, 0, *get) & ~RFC_BIT;
  u32  fid = term_aux(t);
  u32  ar  = fid_arity(fid);
  u64  a   = term_loc(t);
  *get    += 1;
  gpu_way(false);
  gpu_top = gpu_word(1);
  u64 l   = gpu_node(e, ar + 2);
  for (u32 i = 0; i < ar; i += 1) {
    gpu_put(H[a + i], l + i);
  }
  gpu_far[l + ar]     = TERM_HOLE;
  gpu_far[l + ar + 1] = 0;
  gpu_trip(e);
  gpu_up();
  t = term_tsk(fid, l);
  gpu_js_bang((u32)t, t >> 32, gpu_page(gpu_top + PAGE_LEN - 1), gpu_far);
  gpu_own_n = 0;
  for (u32 i = 0; i < ar; i += 1) {
    Term x = H[a + i];
    if (BANG_LENT(fid, i) || term_triv(x)) {
      continue;
    }
    if (gpu_buf(x)) {
      GPU_ADD(gpu_own, term_loc(gpu_far[l + i]), gpu_len(x), term_loc(x));
    } else {
      term_drop(e, x);
    }
  }
  heap_free(e, cls_fit(ar + 2), a);
  u32 ec   = (u32)gpu_far[H_ERROR_CODE];
  u32 done = (u32)gpu_far[H_ROOT_DONE];
  if (ec > ERR_CNTS) {
    static char why[256];
    gpu_js_why(ec, why, sizeof why);
    err_fail(why);
  }
  if (ec != 0) {
    err_post(H, ec);
  }
  u32 used  = (u32)gpu_far[H_BUMP];
  gpu_top   = gpu_word(used < gpu_heap.pages ? used : gpu_heap.pages);
  gpu_ahead = 256;
  memset(gpu_here, 0, gpu_page(gpu_top));
  gpu_way(true);
  for (u32 i = 0; i + 1 < done; i += 1) {
    gpu_put(gpu_far[H_ROOT_WORD + i], H_ROOT_WORD + i);
  }
  gpu_trip(e);
  for (u32 i = 0; i < gpu_own_n; i += 1) {
    if (gpu_own[i].at != 0) {
      heap_free(e, cls_fit(gpu_own[i].len), gpu_own[i].loc);
    }
  }
  a32_store_rel(a32_at(H, H_ROOT_DONE), done);
}
