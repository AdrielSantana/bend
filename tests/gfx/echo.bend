# gfx (gfx_echo): a 64 x 48 window that prints a line per event and does
# what a key says: t a new title, o an overlay, g and h grab and release the
# mouse, f full screen, w a second window, q close it and end, x end with the
# window open, e fail in a fork with the window open. gates/page.ts drives
# it on a page and reads the lines and the pixels: (x, y) is x * 4, y * 5,
# 128, drawn by a `!`. Without a display Window.open Fails with one line.
import Base

def pixels(+k: Nat, +s: U32, +x: U32, +y: U32) -> Image:
  match k:
    case 0n:
      Pix{(x * 262144 + y * 1280 + 128 : U32)}
    case 1n+m:
      +h = (s / 2 : U32)
      Qua{pixels(m, h, x, y), pixels(m, h, (x + h : U32), y),
        pixels(m, h, x, (y + h : U32)), pixels(m, h, (x + h : U32), (y + h : U32))}

def words(xs: List<String>) -> String:
  match xs:
    case Nil{}:
      ""
    case Con{x, rest}:
      x ++ " " ++ words(rest)

def tool(t: Tool) -> String:
  match t:
    case Tool.Mouse{}:
      "mouse"
    case Tool.Finger{force, width, height}:
      "finger " ++ F32.show(force)
    case Tool.Pen{force, tangential, tilt_x, tilt_y, twist}:
      "pen " ++ F32.show(force)

def line(e: Event) -> String:
  match e:
    case Key{code, down}:
      words(["key", U32.show(code), Bool.show(down)])
    case Text{text}:
      words(["text", text])
    case Press{id, t, x, y, time, button, down}:
      words(["press", U32.show(id), tool(t), F32.show(x), F32.show(y), U32.show(button), Bool.show(down)])
    case Move{id, t, x, y, time}:
      words(["move", U32.show(id), tool(t), F32.show(x), F32.show(y)])
    case Leave{id}:
      words(["leave", U32.show(id)])
    case Lost{id}:
      words(["lost", U32.show(id)])
    case Look{x, y}:
      words(["look", F32.show(x), F32.show(y)])
    case Scroll{x, y, dx, dy}:
      words(["scroll", F32.show(x), F32.show(y), F32.show(dx), F32.show(dy)])
    case Focus{on}:
      words(["focus", Bool.show(on)])
    case Close{}:
      "close"

# a key as it goes down, or 0
def struck(e: Event) -> U32:
  match e:
    case Key{code, True{}}:
      code
    case other:
      0

# 2^d squares of n at once: past the largest Nat when n is 2^24
def squares(+d: Nat, +n: Nat) -> Nat:
  match d:
    case 0n:
      Nat.mul(n, n)
    case 1n+p:
      a b = squares(p, n) squares(p, n)
      Nat.add(a, b)

def overlaid(r: Window & Image) -> Window:
  (window, image) = r
  window

def filled(r: Window & Result<&1, &1, U32 & String, Unit>) -> Window:
  (window, done) = r
  window

def second(r: Result<&1, &1, U32 & String, Window>) -> IO(Unit):
  match r:
    case Fail{(code, text)}:
      IO.print("second: " ++ text)
    case Done{window}:
      Window.close(window)

def obey(key: U32, window: Window) -> IO(Window):
  match key:
    case 101:
      do IO<Window>:
        IO.print(Nat.show(squares!(8n, U32.to_nat(16777216))))
        IO.pure(Window, window)
    case 102:
      do IO<Window>:
        r : Window & Result<&1, &1, U32 & String, Unit> <- Window.fullscreen(window, True{})
        IO.pure(Window, filled(r))
    case 103:
      Window.grab(window, True{})
    case 104:
      Window.grab(window, False{})
    case 111:
      do IO<Window>:
        r : Window & Image <- Window.overlay(window, 128, 96,
          Qua{Pix{4278255360}, Pix{0}, Pix{0}, Pix{2164195328}})
        IO.pure(Window, overlaid(r))
    case 116:
      Window.set_title(window, "Título 2")
    case 119:
      do IO<Window>:
        r : Result<&1, &1, U32 & String, Window> <- Window.open("Two", 2, 2)
        second(r)
        IO.pure(Window, window)
    case 120:
      do IO<Window>:
        IO.exit(3)
        IO.pure(Window, window)
    case other:
      IO.pure(Window, window)

def heard(events: List<Event>, quit: Bool, window: Window) -> IO(Window & Bool):
  match events:
    case Nil{}:
      IO.pure(Window & Bool, (window, quit))
    case Con{e, rest}:
      +event = e
      +key = struck(event)
      do IO<Window & Bool>:
        IO.print(line(event))
        after : Window <- obey(key, window)
        heard(rest, quit || U32.is_eq(key, 113), after)

def next(r: Window & Bool, more: Window -> IO(Unit)) -> IO(Unit):
  (window, quit) = r
  match quit:
    case True{}:
      do IO<Unit>:
        Window.close(window)
        IO.print("closed")
    case False{}:
      more(window)

def shown(r: Window & Image & List<Event>, more: Window -> IO(Unit)) -> IO(Unit):
  (window, image, events) = r
  do IO<Unit>:
    after : Window & Bool <- heard(events, False{}, window)
    next(after, more)

def loop(fuel: Nat, window: Window) -> IO(Unit):
  match fuel:
    case 0n:
      Window.close(window)
    case 1n+f:
      do IO<Unit>:
        r : Window & Image & List<Event> <- Window.frame(window, pixels!(6n, 64, 0, 0))
        shown(r, w => loop(f, w))

def opened(r: Result<&1, &1, U32 & String, Window>) -> IO(Unit):
  match r:
    case Fail{(code, text)}:
      IO.print(text)
    case Done{window}:
      loop(U32.to_nat(4294967295), window)

def main() -> IO(Unit):
  do IO<Unit>:
    r : Result<&1, &1, U32 & String, Window> <- Window.open("Echo", 64, 48)
    opened(r)

#|Window.open: no display (build a native binary with bend <file> -o <out> and run it from a desktop session)
