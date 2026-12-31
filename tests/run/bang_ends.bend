# Five Arrays of 4 KB, side by side on a page's device: each `!` drops the first
# and the last and makes two, which lie side by side where its lanes made them
# and at the two ends of the row where they stay. A copy that takes two that
# touch here for two that touch there too is wrong.
import Base

type Five is Type:
  Five{a: Array<U32>, b: Array<U32>, c: Array<U32>, d: Array<U32>, e: Array<U32>, h: U32}

def made(+x: U32) -> Array<U32>:
  Array.set(U32, Array.new(U32, 10n, x), x, 9)

def got(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

def one(+x: U32, a: Array<U32>) -> Array<U32>:
  Array.set(U32, made(x), 1, got(Array.get(U32, a, 0)))

def ends(e: Array<U32>, a: Array<U32>, b: Array<U32>, c: Array<U32>, d: Array<U32>, h: U32) -> Five:
  Five{a, b, c, d, e, h}

# the first and the last go, and two more take their places
def renewed(+x: U32, s: Five) -> Five:
  match s:
    case Five{a, b, c, d, e, h}:
      ends(one(x, e), one((x + 1 : U32), a), b, c, d, h)

@unsafe
def read(+i: U32, +a: Array<U32>) -> U32:
  got(Array.get(U32, a, i))

@unsafe
def told(+x: U32, h: U32, +a: Array<U32>, +b: Array<U32>, +c: Array<U32>, +d: Array<U32>, +e: Array<U32>) -> Five:
  Five{a, b, c, d, e, (h * 31 + read(x, a) + read(x, b) * 3 + read(x, c) * 5 + read(x, d) * 7 + read(x, e) * 11 : U32)}

@unsafe
def looked(+x: U32, s: Five) -> Five:
  match s:
    case Five{a, b, c, d, e, h}:
      told(x, h, a, b, c, d, e)

@unsafe
def turns(+n: Nat, s: Five) -> U32:
  match n s:
    case 0n Five{a, b, c, d, e, h}:
      h
    case 1n+m s:
      turns(m, looked(U32.from_nat(m), renewed!((U32.from_nat(m) * 7 : U32), s)))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(turns(12n, Five{made(1), made(2), made(3), made(4), made(5), 0})))

#|3362442161
