// Window
// ======

// window.c's twin on a page: a frame and the events cross to web.js, which
// holds the canvas run() was given. One canvas is one window.

// An event as window.c has it: its constructor (here its place in Event),
// then its fields, a Tool inline as its tag and five words.
#define WIN_EV  13
#define WIN_MAX 256

typedef struct {
  u32  w;
  u32  h;
  u32* pix;
  u32  evs[WIN_MAX * WIN_EV];
} BendWin;

static BendWin window_one;

// The s x s square of t at (x, y), as the canvas has its bytes: a Pix is
// 0xAARRGGBB, its top byte an overlay's opacity and nothing to a frame.
static void window_sq(u64* H, u32* pix, u32 w, u32 h, Term t, u32 s, u32 x,
  u32 y, u32 opaque) {
  if (x >= w || y >= h) {
    return;
  }
  if (s > 1 && term_tag(t) == TAG_CTR) {
    u64 l = term_peek(H, t);
    s /= 2;
    for (u32 j = 0; j < 4; j += 1) {
      window_sq(H, pix, w, h, H[l + j], s, x + j % 2 * s, y + j / 2 * s,
        opaque);
    }
    return;
  }
  while (term_tag(t) == TAG_CTR) {
    t = H[term_peek(H, t)];
  }
  u32 c = (u32)term_loc(t);
  c = c >> 16 & 255 | (c & 0xFF00FF00) | (c & 255) << 16 | opaque;
  for (u32 i = y; i < h && i < y + s; i += 1) {
    for (u32 j = x; j < w && j < x + s; j += 1) {
      pix[i * w + j] = c;
    }
  }
}

// An Image the device has is drawn there instead (gpu_web.c).
static void window_fill(Env e, u32* pix, u32 w, u32 h, Term image,
  u32 opaque) {
  if (gpu_draw(e, image, w, h, opaque != 0)) {
    return;
  }
  window_sq(e.mem, pix, w, h, image, 1u << cls_fit(w > h ? w : h), 0, 0,
    opaque);
}

#ifdef CID(Window.open)

EM_JS(int, window_js_open, (const char* title, u32 w, u32 h), {
  return Module.page.open(UTF8ToString(title), w, h);
});

Term window_open_run(Env e, Term* f, IoWork* w) {
  u64   n     = 0;
  char* title = io_cstr(e, f[0], &n);
  u32   wide  = (u32)f[1];
  u32   high  = (u32)f[2];
  u32   q     = io_nul(title, n) ? EILSEQ
    : wide - 1 >= 16384 || high - 1 >= 16384 ? EINVAL
    : window_js_open(title, wide, high) ? 0 : ENOTSUP;
  free(title);
  if (q != 0) {
    return io_fail(e, q, q == ENOTSUP ? "Window.open: run() was given no"
      " canvas to draw on, or it has a window" : NULL);
  }
  window_one.w   = wide;
  window_one.h   = high;
  window_one.pix = io_mem(malloc((u64)wide * high * 4));
  return io_done(e, io_hand(1));
}

static void __attribute__((constructor)) window_open_use(void) {
  io_eff(CID(Window.open), window_open_run);
}

#endif

#ifdef CID(Window.frame)

EM_ASYNC_JS(u32, window_js_frame, (u32* pix, u32 w, u32 h, u32* evs, u32 max), {
  return Module.page.frame(pix, w, h, evs, max);
});

static Term window_event(Env e, const u32* ev) {
  static const u32 cids[] = { CID(Key), CID(Text), CID(Press), CID(Move),
    CID(Leave), CID(Lost), CID(Look), CID(Scroll), CID(Focus), CID(Close) };
  u32 c = cids[ev[0]];
  if (c == CID(Text)) {
    const char* s = (const char*)(ev + 1);
    return io_box(e, c, io_str(e, s, strnlen(s, 16)));
  }
  u32 n = cid_arity(c);
  if (n <= 1) {
    return term_pak(c, n == 0 ? 0 : ev[1]);
  }
  u64 l = heap_alloc(e, cls_fit(n));
  for (u32 j = 0; j < n; j += 1) {
    e.mem[l + j] = ev[1 + j];
  }
  return term_ctr(c, l);
}

// The program is suspended until the page has shown the frame, so the events
// that came meanwhile are here.
Term window_frame_run(Env e, Term* f, IoWork* w) {
  BendWin* win = &window_one;
  io_sync();
  window_fill(e, win->pix, win->w, win->h, f[1], 0xFF000000);
  u32  n    = window_js_frame(win->pix, win->w, win->h, win->evs, WIN_MAX);
  Term list = term_pak(CID(Nil), 0);
  while (n > 0) {
    n -= 1;
    list = io_node(e, CID(Con), window_event(e, win->evs + WIN_EV * n), list);
  }
  return io_tup(e, f[0], io_tup(e, f[1], list));
}

static void __attribute__((constructor)) window_frame_use(void) {
  io_eff(CID(Window.frame), window_frame_run);
}

#endif

#ifdef CID(Window.overlay)

EM_ASYNC_JS(void, window_js_overlay, (u32* pix, u32 w, u32 h), {
  await Module.page.show("overlay", pix, w, h);
});

Term window_overlay_run(Env e, Term* f, IoWork* w) {
  u32  wide = (u32)f[1];
  u32  high = (u32)f[2];
  u32* pix  = io_mem(malloc((u64)wide * high * 4));
  window_fill(e, pix, wide, high, f[3], 0);
  window_js_overlay(pix, wide, high);
  free(pix);
  return io_tup(e, f[0], f[3]);
}

static void __attribute__((constructor)) window_overlay_use(void) {
  io_eff(CID(Window.overlay), window_overlay_run);
}

#endif

#ifdef CID(Window.set_title)

EM_JS(void, window_js_title, (const char* text), {
  Module.page.post("title", UTF8ToString(text));
});

Term window_set_title_run(Env e, Term* f, IoWork* w) {
  u64   n    = 0;
  char* text = io_cstr(e, f[1], &n);
  window_js_title(text);
  free(text);
  return f[0];
}

static void __attribute__((constructor)) window_set_title_use(void) {
  io_eff(CID(Window.set_title), window_set_title_run);
}

#endif

#ifdef CID(Window.fullscreen)

EM_JS(void, window_js_fullscreen, (bool on), {
  Module.page.post("fullscreen", !!on);
});

// A browser grants it only just after a key or a click, and answers late.
Term window_fullscreen_run(Env e, Term* f, IoWork* w) {
  window_js_fullscreen(term_aux(f[1]) == CID(True));
  return io_tup(e, f[0], io_done(e, term_pak(CID(Unit), 0)));
}

static void __attribute__((constructor)) window_fullscreen_use(void) {
  io_eff(CID(Window.fullscreen), window_fullscreen_run);
}

#endif

#ifdef CID(Window.grab)

EM_JS(void, window_js_grab, (bool on), {
  Module.page.grab(!!on);
});

Term window_grab_run(Env e, Term* f, IoWork* w) {
  window_js_grab(term_aux(f[1]) == CID(True));
  return f[0];
}

static void __attribute__((constructor)) window_grab_use(void) {
  io_eff(CID(Window.grab), window_grab_run);
}

#endif

#ifdef CID(Window.close)

EM_JS(void, window_js_close, (void), {
  Module.page.close();
});

Term window_close_run(Env e, Term* f, IoWork* w) {
  window_js_close();
  free(window_one.pix);
  return term_pak(CID(Unit), 0);
}

static void __attribute__((constructor)) window_close_use(void) {
  io_eff(CID(Window.close), window_close_run);
}

#endif
