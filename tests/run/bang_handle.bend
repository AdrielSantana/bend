# An array that a `!` stores in while the program has a second handle of it:
# both must read what the lanes stored, whether it goes to a page's device
# whole each time or has a copy there. The sums are of word 3 by the one and
# word 5 by the other.
import Base

@unsafe
def stored(+d: Nat, +i: U32, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set(U32, a, i, (i * x + 1 : U32))
    case 1n+p:
      l r = stored(p, (i * 2 : U32), x, a) stored(p, (i * 2 + 1 : U32), x, a)
      Array.join(U32, l, r)

def got(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def read(a: Array<U32>, b: Array<U32>) -> U32:
  (got(Array.get(U32, a, 3)) * 1000 + got(Array.get(U32, b, 5)) : U32)

@unsafe
def alias(+d: Nat, +x: U32, +a: Array<U32>) -> U32:
  read(a, stored!(d, 0, x, a))

@unsafe
def both(+d: Nat, +x: U32) -> U32:
  alias(d, x, Array.new(U32, d, 9))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(both(5n, 7)))
    IO.print(U32.show(both(12n, 11)))
    IO.print(U32.show(both(3n, 13)))

#|22036
#|34056
#|40066
