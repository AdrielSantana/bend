# An array a `!` makes, one it is given and hands back twice in a row, one it
# hands back smaller, one it is given and drops: on a page, copied there and
# home.
import Base

@unsafe
def fill(+d: Nat, +i: U32, +k: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set(U32, a, i, (i * k + 1 : U32))
    case 1n+p:
      l r = fill(p, (i * 2 : U32), k, a) fill(p, (i * 2 + 1 : U32), k, a)
      Array.join(U32, l, r)

@unsafe
def fresh(+d: Nat, +k: U32) -> Array<U32>:
  fill(d, 0, k, Array.new(U32, d, 0))

@unsafe
def sum(n: Nat, +s: U32, r: Array<U32> & U32) -> Array<U32> & U32:
  match n:
    case 0n:
      (a, x) = r
      (a, (s * 31 + x : U32))
    case 1n+q:
      (a, x) = r
      +p = q
      sum(p, (s * 31 + x : U32), Array.get(U32, a, U32.from_nat(p)))

def word(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

def one(a: Array<U32>, +i: U32) -> U32:
  word(Array.get(U32, a, i))

def said(r: Array<U32> & U32) -> IO(Array<U32>):
  (a, x) = r
  do IO<Array<U32>>:
    IO.print(U32.show(x))
    return a

def summed(+n: Nat, a: Array<U32>) -> IO(Array<U32>):
  said(sum(n, 0, Array.get(U32, a, U32.from_nat(n))))

def main() -> IO(Unit):
  do IO<Unit>:
    a : Array<U32> <- summed(4096n, fresh!(12n, 7))
    a : Array<U32> <- summed(4096n, fill!(12n, 0, 9, a))
    a : Array<U32> <- summed(4096n, fill!(11n, 5, 3, a))
    IO.print(U32.show(one!(a, 77)))
    b : Array<U32> <- summed(2n, fresh!(0n, 5))
    IO.print("done")

#|2877802497
#|526759937
#|3382235137
#|694
#|993
#|done
