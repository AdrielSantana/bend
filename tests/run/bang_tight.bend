# A `!` that takes more than a page's GPU has room for, with `--gpu 24MB`: a tree
# of 32 MB beside an array of 16 KB that the device has too. The cores run it,
# and the words that the program stored in the array since, which were on their
# way, must still get there for the next one; and a small array that a second
# handle holds is not to come home from there. The cores never fork here, since
# the `!`s after that are theirs.
import Base

type Tree is Data:
  Leaf{x: U32}
  Node{l: Tree, r: Tree}

def grown(+d: Nat, +x: U32) -> Tree:
  match d:
    case 0n:
      Leaf{x}
    case 1n+p:
      Node{grown(p, (x * 2 : U32)), grown(p, (x * 2 + 1 : U32))}

def folded(t: Tree) -> U32:
  match t:
    case Leaf{+x}:
      U32.xor((x * 1664525 : U32), U32.shrn(x, 5n))
    case Node{l, r}:
      a b = folded(l) folded(r)
      U32.xor((a * 31 + b : U32), 7)

def word(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>) -> U32:
  match d:
    case 0n:
      (word(Array.get(U32, a, i)) * (i * 2 + 1) : U32)
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a) sum(p, (i * 2 + 1 : U32), a)
      (x + y : U32)

def beside(t: Tree, r: Array<U32> & U32) -> Array<U32> & U32:
  (a, x) = r
  (a, (x * 3 + folded(t) : U32))

def one(r: Array<U32> & U32) -> U32:
  (b, x) = r
  x

def read(t: Tree, a: Array<U32>, b: Array<U32>) -> Array<U32> & U32:
  beside(t, Array.get(U32, a, (one(Array.atomic.add(b, 3, 4)) + 4 : U32)))

# what the big `!` read, and then the array by the lanes
@unsafe
def after(r: Array<U32> & U32, +b: Array<U32>) -> IO(Unit):
  (+a, x) = r
  do IO<Unit>:
    IO.print(U32.show(x))
    IO.print(U32.show(sum!(12n, 0, a)))
    IO.print(U32.show(one(Array.get(U32, b, 3))))

@unsafe
def before(r: Array<U32> & U32, +b: Array<U32>) -> IO(Unit):
  (a, x) = r
  do IO<Unit>:
    IO.print(U32.show(x))
    after(read!(grown(21n, 1), Array.set(U32, Array.set(U32, a, 9, 1234), 3000, 77), b), b)

def first(a: Array<U32>) -> Array<U32> & U32:
  Array.get(U32, a, 9)

@unsafe
def main() -> IO(Unit):
  before(first!(Array.new(U32, 12n, 5)), Array.new(U32, 5n, 5))

#|5
#|3463687005
#|84341503
#|9
