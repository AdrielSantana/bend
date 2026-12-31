# What a page's GPU gives up on the cores run again. A leaf that is told to spins
# past 2^18 turns after it stored in an array of 16 KB, which both sides have: the
# cores must find it as it was, and the device then what they made of it.
import Base

def spun(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      spun(m, U32.xor((x * 1664525 + 1013904223 : U32), U32.shrn(x, 7n)))

def word(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def leaf(+i: U32, n: Nat, +x: U32, r: Array<U32> & U32) -> Array<U32>:
  (a, old) = r
  Array.set(U32, a, (i * 40 + 5 : U32), spun(n, (old * 3 + x : U32)))

# each of 64 leaves adds to a word, spins n turns and stores what it read
@unsafe
def first(+d: Nat, +i: U32, +n: Nat, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      leaf(i, n, x, Array.atomic.add(a, (i * 4 + 2 : U32), (i + x : U32)))
    case 1n+p:
      l r = first(p, (i * 2 : U32), n, x, a) first(p, (i * 2 + 1 : U32), n, x, a)
      Array.join(U32, l, r)

# the same as another `!`, since the cores keep one that the GPU gave up on
@unsafe
def second(+d: Nat, +i: U32, +n: Nat, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      leaf(i, n, x, Array.atomic.add(a, (i * 4 + 2 : U32), (i + x : U32)))
    case 1n+p:
      l r = second(p, (i * 2 : U32), n, x, a) second(p, (i * 2 + 1 : U32), n, x, a)
      Array.join(U32, l, r)

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>) -> U32:
  match d:
    case 0n:
      (word(Array.get(U32, a, i)) * (i * 2 + 1) : U32)
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a) sum(p, (i * 2 + 1 : U32), a)
      (x + y : U32)

# the array's sum by the lanes and by the cores
@unsafe
def both(+a: Array<U32>) -> String:
  U32.show(sum!(12n, 0, a)) ++ " " ++ U32.show(sum(12n, 0, a))

@unsafe
def turns(k: Nat, +a: Array<U32>) -> IO(Unit):
  match k:
    case 0n:
      IO.pure(Unit, Unit{})
    case 1n+m:
      do IO<Unit>:
        IO.print(both(a))
        +b : Array<U32> <- IO.pure(Array<U32>, first!(6n, 0, 7n, 3, a))
        IO.print(both(b))
        +c : Array<U32> <- IO.pure(Array<U32>, second!(6n, 0, 300000n, 5, b))
        IO.print(both(c))
        turns(m, c)

def main() -> IO(Unit):
  turns(2n, Array.new(U32, 12n, 9))

#|150994944 150994944
#|3369417312 3369417312
#|3065692656 3065692656
#|3065692656 3065692656
#|567334302 567334302
#|640680082 640680082
