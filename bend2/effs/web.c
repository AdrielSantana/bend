// Web
// ===

// What a page changes of the runtime, before the effects: the C that
// --library builds as WebAssembly holds this file, and x_web.c for an x.c
// that has such a twin. The program runs on a worker of its own (web.js), so
// it may block, but no descriptor there is ever ready and no call is slow.

#include <emscripten.h>
#include <emscripten/threading.h>
#include <malloc.h>
#include <spawn.h>
#include <sys/random.h>

// IoWork's hand and made hold a Term or a file's offset: more than a pointer.
#define intptr_t int64_t

// Fresh memory is zero already: the library's mmap writes the zeroes, which
// would make every page of the corpus resident. A hint is never kept, so the
// corpus never grows.
void* mmap(void* at, size_t n, int prot, int flags, int fd, off_t off) {
  void* p = memalign(16384, n);
  return p != NULL ? p : MAP_FAILED;
}

int munmap(void* p, size_t n) {
  free(p);
  return 0;
}

// The loop's one wait: a sleep to the next deadline.
int select(int n, fd_set* r, fd_set* w, fd_set* x, struct timeval* t) {
  size_t len = (n - 1) / 64 * 8 + 8;
  memset(r, 0, len);
  memset(w, 0, len);
  emscripten_thread_sleep(t->tv_sec * 1e3 + t->tv_usec / 1e3);
  return 0;
}

int socket(int domain, int type, int protocol) {
  errno = ENOTSUP;
  return -1;
}

// Declared, but not in the library.
ssize_t getrandom(void* p, size_t n, unsigned flags) {
  return getentropy(p, n) != 0 ? -1 : (ssize_t)n;
}

// A page's files are memory: no helper thread waits on them.
#define io_work(w, call, pack) (call(w), pack((Env){ CORPUS, ALC[0] }, w))

// No process either: the header declares these, and the library has neither.
#define posix_spawn_file_actions_addclosefrom_np(actions, fd) 0
#define posix_spawnp(...) ENOSYS

// An error's number is Linux's, whatever the library counts it as.
static Term web_err(Env e, u32 code, const char* text) {
  static const u8 linux_no[] = { [EPERM] = 1, [ENOENT] = 2, [EIO] = 5,
    [ENXIO] = 6, [EBADF] = 9, [ENOMEM] = 12, [EACCES] = 13, [EBUSY] = 16,
    [EEXIST] = 17, [ENODEV] = 19, [ENOTDIR] = 20, [EISDIR] = 21,
    [EINVAL] = 22, [EMFILE] = 24, [EFBIG] = 27, [ENOSPC] = 28,
    [ESPIPE] = 29, [EROFS] = 30, [EPIPE] = 32, [ENAMETOOLONG] = 36,
    [ENOSYS] = 38, [ENOTEMPTY] = 39, [ELOOP] = 40, [EOVERFLOW] = 75,
    [EILSEQ] = 84, [ENOTSUP] = 95 };
  u32 no = code < sizeof linux_no ? linux_no[code] : 0;
  return io_err(e, no ? no : code, text ? text : strerror((int)code));
}

#define io_err web_err
