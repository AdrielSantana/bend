# What a `!` can be handed and hand back, each kind in turn: words, a text, a
# closure, a list, a tree of its own, one that is lent, one whose halves are
# the same, and arrays made, returned to the same block, returned smaller and
# dropped. On a page the GPU shares no memory with the program and each of
# them is copied there and home.
import Base

type Tree is Data:
  Leaf{x: U32}
  Node{l: Tree, r: Tree}

def grow(+d: Nat, +x: U32) -> Tree:
  match d:
    case 0n:
      Leaf{x}
    case 1n+p:
      a b = grow(p, (x * 2 : U32)) grow(p, (x * 2 + 1 : U32))
      Node{a, b}

def twins(+d: Nat, +t: Tree) -> Tree:
  match d:
    case 0n:
      t
    case 1n+p:
      a b = twins(p, t) twins(p, t)
      Node{a, b}

def flip(t: Tree) -> Tree:
  match t:
    case Leaf{x}:
      Leaf{(x + 1 : U32)}
    case Node{l, r}:
      a b = flip(l) flip(r)
      Node{b, a}

def total(+t: Tree) -> U32:
  match t:
    case Leaf{x}:
      x
    case Node{l, r}:
      a b = total(l) total(r)
      (a * 3 + b : U32)

def count(n: Nat, +i: U32, xs: List<U32>) -> List<U32>:
  match n:
    case 0n:
      xs
    case 1n+p:
      count(p, (i + 1 : U32), i <> xs)

def add(xs: List<U32>, +s: U32) -> U32:
  match xs:
    case Nil{}:
      s
    case Con{h, t}:
      add(t, (s * 7 + h : U32))

def apply(f: U32 -> U32, xs: List<U32>) -> U32:
  f(add(xs, 1))

def hello(name: String, +k: U32) -> String & (Nat & F32):
  ("hello, " ++ name ++ " " ++ U32.show(k), (Nat.mul(U32.to_nat(k), 1000003n), U32.to_f32(k)))

def told(r: String & (Nat & F32)) -> String:
  (text, (n, x)) = r
  text ++ " " ++ Nat.show(n) ++ " " ++ F32.show(x)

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

def trees(+t: Tree) -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(total!(t)))
    IO.print(U32.show(total!(Node{t, t})))
    IO.print(U32.show(total(twins!(3n, t))))
    IO.print(U32.show(total(flip!(flip!(t)))))
    IO.print(U32.show(total(t)))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(told(hello!("a name of more than one word", 4200000)))
    IO.print(U32.show(apply!(x => (x * 5 : U32), [1, 2, 3])))
    IO.print(U32.show(apply!(U32.add(9), [4, 5, 6])))
    IO.print(U32.show(add(count!(30000n, 0, [7, 8]), 0)))
    trees(grow(9n, 5))
    trees(twins!(8n, grow(3n, 2)))
    a : Array<U32> <- summed(4096n, fresh!(12n, 7))
    a : Array<U32> <- summed(4096n, fill!(12n, 0, 9, a))
    a : Array<U32> <- summed(4096n, fill!(11n, 5, 3, a))
    IO.print(U32.show(one!(a, 77)))
    b : Array<U32> <- summed(2n, fresh!(0n, 5))
    IO.print("done")

#|hello, a name of more than one word 4200000 4200012600000 4200000
#|2045
#|589
#|516698465
#|704577536
#|2818310144
#|2143289344
#|705101824
#|704577536
#|74448896
#|297795584
#|469762048
#|82837504
#|74448896
#|2877802497
#|526759937
#|3382235137
#|694
#|993
#|done
