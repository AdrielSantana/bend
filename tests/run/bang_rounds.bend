# Rounds of small `!`s of varied shape: a sum whose leaves loop, a tree the
# host walks down one path of and drops, and an Array that stays from round
# to round while sixteen leaves add to it. Every round starts from the last
# one's word, so a wrong turn anywhere changes the line. Its argument is the
# rounds, 60 when none is said: gates/page.ts asks for thousands, where a
# lost wake-up stops it and a leak fills the heap.
import Base

type Tree is Data:
  Leaf{x: U32}
  Node{l: Tree, r: Tree}

def mix(+n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      mix(m, (x * 1664525 + 1013904223 : U32))

def sum(+d: Nat, +n: Nat, +x: U32) -> U32:
  match d:
    case 0n:
      mix(n, x)
    case 1n+p:
      a b = sum(p, n, (x * 2 : U32)) sum(p, n, (x * 2 + 1 : U32))
      (a + b : U32)

def grow(+d: Nat, +x: U32) -> Tree:
  match d:
    case 0n:
      Leaf{mix(3n, x)}
    case 1n+p:
      l r = grow(p, (x * 2 : U32)) grow(p, (x * 2 + 1 : U32))
      Node{l, r}

def side(right: Bool, l: Tree, r: Tree) -> Tree:
  match right:
    case True{}:
      r
    case False{}:
      l

def path(+d: Nat, +way: U32, t: Tree) -> U32:
  match d:
    case 0n:
      way
    case 1n+p:
      match t:
        case Leaf{x}:
          (x + way : U32)
        case Node{l, r}:
          path(p, (way / 2 : U32), side(U32.is_eq(U32.mod(way, 2), 1), l, r))

@unsafe
def add(+d: Nat, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set.fin(U32, Array.atomic.add(a, (x % 16 : U32), mix(20n, x)))
    case 1n+p:
      l r = add(p, (x * 2 : U32), a) add(p, (x * 2 + 1 : U32), a)
      Array.join(U32, l, r)

def held(r: Array<U32> & U32, +x: U32) -> Array<U32> & U32:
  (a, y) = r
  (a, (x + y : U32))

def turn(r: Array<U32> & U32) -> Array<U32> & U32:
  (a, +x) = r
  +y = sum!(Nat.add(4n, U32.to_nat((x % 7 : U32))), U32.to_nat((x % 200 : U32)), x)
  +d = U32.to_nat((y % 9 : U32))
  +z = path(Nat.add(d, 1n), y, grow!(d, y))
  held(Array.get(U32, add!(4n, z, a), (z % 16 : U32)), z)

def rounds(n: Nat, r: Array<U32> & U32) -> U32:
  match n:
    case 0n:
      (a, x) = r
      x
    case 1n+m:
      rounds(m, turn(r))

def asked(xs: List<String>) -> U32:
  match xs:
    case Con{program, Con{n, rest}}:
      Maybe.default(&2, U32, U32.read(n), 0)
    case other:
      60

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(U32.show(rounds(U32.to_nat(asked(xs)), (Array.new(U32, 4n, 0), 7))))

#|3988446240
