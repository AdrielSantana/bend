// Page
// ====

// What a page's cores know before the heap (gpu_web.c holds the rest).

// The end of a thread's stack: no guard page tells it in WebAssembly.
static __thread Term* stk_end;

static void gpu_pass(u64* H);
