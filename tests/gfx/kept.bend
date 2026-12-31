# gfx (gfx_kept): a 64 x 48 window whose picture is made of Images that `!`s
# made and the cores open none of: one is held from the start, one is made
# of the last at each turn, and a frame shows both, twice, under a node of
# the cores'. The overlay is a `!`'s too, clear, solid and between. After
# forty turns nothing moves, and q ends it: gates/page.ts holds the page's
# pixels, drawn by the device, against the cores'.
import Base

def paint(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{(x * 1664525 + 1013904223 : U32)}
    case 1n+p:
      +y = (x * 4 : U32)
      a b c e = paint(p, y) paint(p, (y + 1 : U32)) paint(p, (y + 2 : U32)) paint(p, (y + 3 : U32))
      Qua{a, b, c, e}

def next(+d: Nat, +x: U32, i: Image) -> Image:
  match d:
    case 0n:
      i
    case 1n+p:
      match i:
        case Pix{c}:
          Pix{(c + x : U32)}
        case Qua{a, b, c, e}:
          a b c e = next(p, x, a) next(p, x, b) next(p, x, c) next(p, x, e)
          Qua{b, a, e, c}

def both(+i: Image, +j: Image) -> Image:
  Qua{i, j, Qua{j, Pix{255}, i, j}, Pix{65280}}

def quits(events: List<Event>) -> Bool:
  match events:
    case Nil{}:
      False{}
    case Con{Key{113, down}, rest}:
      True{}
    case Con{e, rest}:
      quits(rest)

def turned(more: Nat, +x: U32, j: Image) -> Image:
  match more:
    case 0n:
      j
    case 1n+m:
      next!(5n, x, j)

def after(quit: Bool, window: Window, more: Window -> IO(Unit)) -> IO(Unit):
  match quit:
    case True{}:
      Window.close(window)
    case False{}:
      more(window)

def shown(r: Window & Image & List<Event>, more: Window -> IO(Unit)) -> IO(Unit):
  (window, image, events) = r
  after(quits(events), window, more)

def over(r: Window & Image) -> Window:
  (window, image) = r
  window

def loop(fuel: Nat, +more: Nat, +i: Image, +j: Image, window: Window) -> IO(Unit):
  match fuel:
    case 0n:
      Window.close(window)
    case 1n+f:
      do IO<Unit>:
        r : Window & Image & List<Event> <- Window.frame(window, both(i, j))
        shown(r, w => loop(f, Nat.sub(more, 1n), i, turned(more, U32.from_nat(more), j), w))

def opened(r: Result<&1, &1, U32 & String, Window>) -> IO(Unit):
  match r:
    case Fail{(code, text)}:
      IO.print(text)
    case Done{window}:
      do IO<Unit>:
        o : Window & Image <- Window.overlay(window, 64, 48, paint!(4n, 77))
        loop(U32.to_nat(4294967295), 40n, paint!(5n, 1), paint!(5n, 2), over(o))

def main() -> IO(Unit):
  do IO<Unit>:
    r : Result<&1, &1, U32 & String, Window> <- Window.open("Kept", 64, 48)
    opened(r)

#|Window.open: no display (build a native binary with bend <file> -o <out> and run it from a desktop session)
