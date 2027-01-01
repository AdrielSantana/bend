# Effects in Bend

An AI wrote this text from the runtime's source (`bend2/comp.ts` and
`bend2/effs/`). A human will revise it later. Report anything wrong on
GitHub.

## An effect def

An effect is a def of type `IO(R)` whose body is two imports:

```python
def Clock.now() -> IO(U32):
  import "./clock.c"
  import "./clock.js"
```

Each file registers the effect under its def with `io_eff(CID(Clock.now),
..)`. The `.c` file serves `bend x.bend -o x`; the `.js` file
serves `bend x.bend -o x.js` and `bend x.bend`. Every effect in Base is
built this way: `bend2/effs/*.c` and `*.js` are the reference.

## The C side

The compiler splices your `.c` into the program's C source after the
runtime, so every runtime symbol is in scope. Define the effect and
register it in a constructor:

```c
Term clock_now_run(Env e, Term* f, IoWork* w);

static void __attribute__((constructor)) clock_now_use(void) {
  io_eff(CID(Clock.now), clock_now_run);
}
```

`CID(Name)` is the C id of a constructor or of an effect def: the compiler
replaces it with the name's own id, reading `Name` in the effect's
namespace first (the file that declares the def), then in Base's, as the
def's body would. A constructor the program does not use has no id, so
`#ifdef CID(Name)` tests for it. `FID(name)` is a def's function id the
same way. `f` holds the def's arguments in order: a `U32` is the word
(`(u32)f[0]`), a `String` is taken with `io_cstr(e, f[0], &len)` (a
`malloc`ed copy you free), a packed handle with `io_hand_v(f[0])`. The loop
calls the effect at once; an effect that waits (for a handle, or for time)
parks itself, as below.

The effect returns a Term: a `U32` is `(Term)n`, `Unit` is
`term_pak(CID(Unit), 0)`, a `String` is `io_str(e, p, n)`, a two-field
constructor is `io_node(e, CID(K), a, b)`. A `Result` is `io_done(e, v)`
or `io_fail(e, code, text)` (`text` NULL prints `strerror(code)`).
`io_sys_end(w, n)` stores `errno` in `w->code` when a call fails.

Descriptor and window handles pack one word with `io_hand(v)`. Their
type must be one of Base's handle laws (`File`, `Socket`, ...): a user
handle type is a WONTFIX entry for now, see `WONTFIX.txt`. An effect on a
handle hands it back beside its result: `io_tup(e, io_hand(h), r)`, also
on failure.

A handle owns its descriptor, on both sides. An effect that answers a new
handle gives its fd away open: it does not close it later or keep its
number. An effect that takes a handle borrows the fd and hands back the
same one, still open; only a close effect (`Socket.close`, ...), which
consumes the handle, closes it. A descriptor that never becomes a handle
is the effect's own, closed on every path, as `tcp_connect.c` does when
its setup fails. Since handles are affine, this keeps every parked fd
open: an fd closed under the loop is a bug in the effect that closed it,
and the number it freed may already belong to another open.

`Chan` instead owns a native heap block containing its row and buffered
Terms, wrapped in a reference count at birth so a shared Data cell may
hold it. Handle copies use the ordinary native reference count. Close wakes
waiters but preserves buffered values for copied handles; dropping the
last handle releases the block and unread values. A parked channel
operation retains its input handle until it wakes or times out. The C
effect consumes that handle, rather than returning it beside the result.
Channels share the native heap's reference-counting lifetime model, not
a tracing garbage collector.

Blocking work leaves the loop in two ways. `io_work(w, call, pack)` runs
`call(w)` on a helper thread, then `pack(e, w)` on the loop; `pack`'s value
is the answer. `call` has no `Env`: it may only touch `w`.
`io_wait_on(w, fd, POLLIN, 0, more)` parks until `fd` is ready (`POLLIN` or
`POLLOUT`), then runs `more(e, w)` on the loop; `more` may call
`io_wait_on` again. Both return `IO_PARK`, which the effect returns.
Replace `0` with an absolute `io_tick()` deadline to also wake on time;
with no events (`io_wait_on(w, 0, 0, deadline, more)`) it waits on time
alone, as `sleep.c` does. An effect that can meet a steady backlog (an
accept, a datagram recv) parks before its first try, as `tcp_accept.c`
does: one that answers at once never lets the loop poll, so the backlog
would starve its timers.

`w` is the effect's scratch space: `hand`, `made`, `size`, `data`, `text`,
`code`, and `word` until it parks (`io_wait_on` keeps its fd there). The
runtime owns `w` and `f`. The effect owns `w->data`:
allocate it in the run function and free it in `pack`. In `bend2/effs/`,
`file_read.c` is the pattern for `io_work` and `tcp_recv.c` for `io_wait_on`.

## The JS side

The `.js` file is a plain script, run once in a closure of its own, that
registers the effect: `io_eff(CID(Clock.now), clock_now)`. The effect
takes the def's arguments as JS values: a `U32` is a number, a `Nat` a
number, a `String` a string, a constructor
`{$: CID(Name), field: value}`, a handle its host value (a descriptor).
`CID(Name)` is the constructor's tag, read as on the C side. It returns
the answer the same way: `io_done(v)`, `io_fail(code)`,
`io_tup(handle, result)`, `{$: CID(Unit)}`. A `Nat` answer that is not a
whole number from 0 to 2^53 stops the run; a `Nat` inside an answer goes
unchecked, so the host keeps it in that range.

A blocking effect takes one more argument, `k`, and parks with
`io_park_on(fd, out, k, more)`: it returns `undefined`, and the loop calls
`more()` when `fd` is ready; `more` answers the value, or `undefined` to
park again. Add an absolute `performance.now()` deadline as a fifth
argument to also wake on time; with no fd
(`io_park_on(undefined, false, k, more, deadline)`) it waits on time
alone, as `sleep.js` does. An effect that can meet a steady backlog
parks before its first try, as on the C side. `io_sys()` is `libc` through `bun:ffi`
(`read`, `recv`, `select`, `errno`); `tcp_accept.js` shows the full shape.

## A page

`bend x.bend --library -o x.wasm.js` builds the program for a web page, with
Emscripten's `emcc` (from `PATH`, or `$EMCC`): an ES module, and `x.wasm`,
which the module finds beside itself.

```js
import { run } from "./x.wasm.js";
const code = await run({ canvas, args: ["800", "600"] });
```

`run` starts the program on a worker and answers its exit code; it throws if
the program traps, or its `signal` aborts it. It takes:

- `canvas`: where the program's one window opens. The page styles its box and
  may change it at any time; a canvas with no size of its own gets the
  window's. With no canvas, one that has another context than `2d`, or while
  a window is open, `Window.open` fails.
- `args`, `print(line)` and `error(line)`: the command line and the output.
- `files` and `save(name, bytes)`: files live in memory. `files` holds, by
  name, those there at the start; `save` is told of each one the program
  wrote and closed, and the page keeps it where it likes.
- `threads`: a worker a core when left out. Threads need a page that is
  cross-origin isolated (`COOP: same-origin`, `COEP: require-corp`); on any
  other the program runs on one.
- `signal`: an `AbortSignal` that ends the program.
- `device(text)`: told where the program's `!`s run each time that changes, and
  why.

A `!` runs on the GPU through WebGPU. The browser compiles its shader for some
seconds while the program runs, and until that is done the `!`s run on the
cores. The module's `warm()` has it begin before `run`, while a menu is read,
say, and on idle cores it takes half as long. The `!`s stay on the cores where
the browser lends no GPU, a software one or not enough of it. The GPU has a
heap of its own, 256 MiB, and `args` that hold
`"+RTS", "--gpu", "512MB", "-RTS"` give it another size: a page has room for
1 GiB beside ten threads, for 384 MiB beside 32. `"off"` keeps every `!` on the
cores. What a `!` takes and gives is copied there and back, but for two things. Of
an `Array<U32>` or `Array<F32>` of 4 KiB or more, both sides keep a copy: only the
words stored since travel, and those a `!` stored when the program reads them, so
an effect's C reads and stores a word by `blk_read` and `blk_write`. An `Image`
that a `!` made stays there, where `Window.frame` draws it and the next `!` finds
it, if only `!`s match on one in the program. If the GPU is lost while the
program uses it, `run` throws.

A `!` has limits there: 2^18 turns of a loop, and some 2^24 of all the loops of a
leaf; the GPU's heap; and a recursion whose calls keep more words than that heap
has MiB, so 126 deep as it comes, if each keeps two. A few of Base's functions,
like `F32.show`, are not there. One past them the cores run again, and that
def's from then on, but for one that takes an `Image` that stays there. It is an
error if the GPU alone has what the program goes on with: such an `Image`, or,
once a `!` of that def has ended there, words of an array that a `!` stored and
the program has not read.

An `F32` has 32 bits as anywhere, but a browser lets its GPU fuse a product and
a sum and reorder them, where Bend computes floats as written: the last bits may
not be the cores'.

`gpu: "any"`, for a test, takes a software device too, and the first `!` waits
for the shader.

A page can call `run` again, or for two programs at once, each on a canvas of
its own: on one, both would draw and both hear the keys. It needs Chrome 137,
Firefox 153 or Safari 27, whose WebAssembly can await a promise; a program
waits so for each frame, a second for one that a hidden page, or a display
that is off, does not show. The heap is 2 GiB. There are no sockets, processes or
audio. A browser gives the mouse (`Window.grab`) and the full screen only just
after a click or a key, so the canvas asks again at each click, and that click
is not the program's.

An effect whose `.c` a page cannot run has a twin beside it, `x_web.c`, which
`--library` builds instead: `window_web.c` is the pattern. It calls the page's
side through `EM_JS` and `Module.page` (`effs/web.js`), and may await
(`EM_ASYNC_JS`). `effs/web.c` is what a page changes of the runtime itself.

## A complete example

`main.bend`:

```python
import Base

def Clock.now() -> IO(U32):
  import "./clock.c"
  import "./clock.js"

def main() -> IO(Unit):
  do IO<Unit>:
    t : U32 <- Clock.now()
    IO.print("ms: " ++ U32.show(t))
```

`clock.c`:

```c
Term clock_now_run(Env e, Term* f, IoWork* w) {
  return (Term)(uint32_t)(io_tick() / 1000000ull);
}

static void __attribute__((constructor)) clock_now_use(void) {
  io_eff(CID(Clock.now), clock_now_run);
}
```

`clock.js`:

```js
function clock_now() {
  return Math.floor(performance.now()) >>> 0;
}

io_eff(CID(Clock.now), clock_now);
```

`bend main.bend -o main && ./main` prints a line; so do `bend main.bend -o
main.js && bun main.js` and `bend main.bend`. The output name must not be
one of the effect's files. The two sides count from different zeros:
`io_tick()` reads `CLOCK_MONOTONIC`, whose zero the OS picks (on Linux,
boot), and `performance.now()` starts with the process. Only the
difference between two reads means the same on every lane.

## Compatibility

The C side tracks the exact compiler version: the names above are the
runtime's internals, and a release may rename any of them. There is no ABI
promise. Rebuild your effects with every update.
