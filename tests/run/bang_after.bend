# After a `!` that a page's GPU gave up on. A small array it had, which a second
# handle holds, is not to come home with the next one. And that def is the cores'
# also while the program holds an Image there, if it does not take that.
import Base

def spun(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      spun(m, (x * 5 + 1 : U32))

def word(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

def back(r: Array<U32> & U32, +n: Nat) -> Array<U32>:
  (a, x) = r
  Array.set(U32, a, 9, spun(n, x))

def add(a: Array<U32>, +n: Nat) -> Array<U32>:
  back(Array.atomic.add(a, 3, 1), n)

def twice(x: U32) -> U32:
  (x * 2 : U32)

def said(+x: U32, a: Array<U32>) -> String:
  U32.show(x) ++ " " ++ U32.show(word(Array.get(U32, a, 9)))

# the !, on 32 words that a second handle holds; then another !; then word 9
@unsafe
def told(+a: Array<U32>, b: Array<U32>) -> String:
  said(twice!(21), Array.join(U32, a, b))

@unsafe
def both(+a: Array<U32>) -> String:
  told(a, add!(a, 300000n))

def drawn(d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+(+p):
      a b c e = drawn(p, (x * 4 : U32)) drawn(p, (x * 4 + 1 : U32)) drawn(p, (x * 4 + 2 : U32)) drawn(p, (x * 4 + 3 : U32))
      Qua{a, b, c, e}

def seen(i: Image) -> U32:
  match i:
    case Pix{x}:
      x
    case Qua{a, b, c, d}:
      w x y z = seen(a) seen(b) seen(c) seen(d)
      (w + x * 3 + y * 5 + z * 7 : U32)

def work(d: Nat, +n: Nat, +x: U32) -> U32:
  match d:
    case 0n:
      spun(n, x)
    case 1n+(+p):
      a b = work(p, n, (x * 2 : U32)) work(p, n, (x * 2 + 1 : U32))
      (a + b * 3 : U32)

def held(i: Image, +x: U32) -> String:
  U32.show(work!(3n, 300000n, x)) ++ " " ++ U32.show(seen!(i))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(both(Array.new(U32, 5n, 9)))
    IO.print(U32.show(work!(3n, 300000n, 1)))
    IO.print(held(drawn!(3n, 1), 5))

#|42 1843774633
#|1696707408
#|3173366608 444928
