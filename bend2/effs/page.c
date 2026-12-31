// Page
// ====

// What a page's cores know of its GPU, before the heap (gpu_web.c holds the
// rest): which arrays the device has too, and which Images it alone has.

// The end of a thread's stack: no guard page tells it in WebAssembly.
static __thread Term* stk_end;

static void gpu_pass(u64* H);

#if BANGS

// A U32 array of 4 KB or more that a ! took has a twin on the device, which
// stays. By the page of its block here: its words' marks, a byte that says
// the program stored one since the device had it (of a bit two threads would
// lose one), whether there is a mark, and whether a word here is old, since
// the lanes stored it.
#define TWIN_CLS 9

static u8* gpu_mark[1u << 21];
static u8  gpu_new[1u << 21];
static u8  gpu_old[1u << 21];

OUTLINE void gpu_bring(u64 w);
OUTLINE bool gpu_part(u64 loc);
OUTLINE void gpu_shed(Term t);
static void  gpu_rest(void);

// The corpus's u32 word w is about to be read.
INLINE void gpu_see(u64 w) {
  if (gpu_old[w >> 8]) {
    gpu_bring(w);
  }
}

// It was stored.
INLINE void gpu_set(u64 w) {
  u8* m = gpu_mark[w >> 8];
  if (m != NULL) {
    m[w & 255]      = 1;
    gpu_new[w >> 8] = 1;
  }
}

INLINE u32a* gpu_cell(u64* H, u64 loc, u32 i) {
  gpu_see(loc * 2 + i);
  gpu_set(loc * 2 + i);
  return (u32a*)(H + loc) + i;
}

INLINE void gpu_look(u64 loc, u64 len) {
  for (u64 j = 0; j < len; j += PAGE_LEN) {
    gpu_see((loc + j) * 2);
  }
}

// Is this freed block not to be, since a ! hands it back? Its twin goes with
// it if it is.
INLINE bool gpu_let(u32 cls, u64 loc) {
  return cls >= TWIN_CLS && gpu_mark[loc >> PAGE_BITS] != NULL
    && gpu_part(loc);
}

#else

#define gpu_see(w)
#define gpu_set(w)
#define gpu_cell       blk_ptr
#define gpu_look(l, n)
#define gpu_let(c, l)  false
#define gpu_rest()

#endif

// An Image that the lanes made stays on the device if the cores open none.
// Its term here has this bit, and the loc under it is gpu_pics' (gpu_web.c).
#if BANGS && !HOST_IMAGE && defined(CID_Qua)

#define GPU_AWAY (1ull << 39)

#define gpu_pic(t)  (((t) & ~(RFC_BIT | LOC_MASK)) == term_ctr(CID_Qua, 0))
#define gpu_away(t) (((t) & (~LOC_MASK | GPU_AWAY)) \
  == (term_ctr(CID_Qua, 0) | GPU_AWAY))

#else

#define GPU_AWAY    0
#define gpu_pic(t)  false
#define gpu_away(t) false
#define gpu_shed(t)

#endif
