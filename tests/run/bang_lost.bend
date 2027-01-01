# Two `!`s that a page's GPU gives up on and the cores cannot run again, so the
# program ends there with an error: the device alone has an Image that the first
# takes, or that the program only holds (`an image`), or (`array`) words that the
# program has not read, and a `!` of the second's def ended there before.
import Base

def spun(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      spun(m, U32.xor((x * 1664525 + 1013904223 : U32), U32.shrn(x, 7n)))

def drawn(d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+(+p):
      a b c e = drawn(p, (x * 4 : U32)) drawn(p, (x * 4 + 1 : U32)) drawn(p, (x * 4 + 2 : U32)) drawn(p, (x * 4 + 3 : U32))
      Qua{a, b, c, e}

def seen(+n: Nat, i: Image) -> U32:
  match i:
    case Pix{x}:
      spun(n, x)
    case Qua{a, b, c, d}:
      w x y z = seen(n, a) seen(n, b) seen(n, c) seen(n, d)
      (w + x * 3 + y * 5 + z * 7 : U32)

@unsafe
def stored(+i: U32, n: Nat, r: Array<U32> & U32) -> Array<U32>:
  (a, x) = r
  Array.set(U32, a, (i * 4 + 1 : U32), spun(n, x))

@unsafe
def added(+d: Nat, +i: U32, +n: Nat, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      stored(i, n, Array.atomic.add(a, (i * 4 + 2 : U32), 3))
    case 1n+p:
      l r = added(p, (i * 2 : U32), n, a) added(p, (i * 2 + 1 : U32), n, a)
      Array.join(U32, l, r)

def word(r: Array<U32> & U32) -> String:
  (a, x) = r
  U32.show(x)

@unsafe
def blind(+a: Array<U32>) -> String:
  word(Array.get(U32, added!(6n, 0, 300000n, added!(6n, 0, 7n, a)), 5))

def held(i: Image) -> String:
  U32.show(seen!(300000n, Pix{1})) ++ " " ++ U32.show(seen!(2n, i))

@unsafe
def told(xs: List<String>) -> String:
  match xs:
    case Con{program, Con{x, Con{y, rest}}}:
      held(drawn!(3n, 1))
    case Con{program, Con{x, rest}}:
      blind(Array.new(U32, 12n, 9))
    case other:
      U32.show(seen!(300000n, drawn!(3n, 1)))

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(told(xs))

#|3138169217
