# Arrays built, split, cloned, handed in and handed back by a `!` in a program
# that also adds to one atomically: where the lanes keep an array's words and a
# node's apart, a block copied whole must bring the words it has.
import Base

def build(+d: Nat, +i: U32) -> Array<U32>:
  match d:
    case 0n:
      ALeaf{(i * 7 + 1 : U32)}
    case 1n+p:
      l r = build(p, (i * 2 : U32)) build(p, (i * 2 + 1 : U32))
      ANode{l, r}

def sum(a: Array<U32>) -> U32:
  match a:
    case ALeaf{x}:
      x
    case ANode{l, r}:
      x y = sum(l) sum(r)
      (x * 3 + y : U32)

def both(r: Array<U32> & Array<U32>) -> U32:
  (a, b) = r
  x y = sum(a) sum(b)
  (x * 5 + y : U32)

def after(r: Array<U32> & U32) -> U32:
  (a, +old) = r
  (both(Array.clone(U32, Array.set(U32, a, 3, old))) + old : U32)

def work(+d: Nat) -> U32:
  after(Array.atomic.add(build(d, 1), 2, 1000))

def fst(r: Array<U32> & U32) -> Array<U32>:
  (a, x) = r
  a

def bump(a: Array<U32>, +i: U32) -> Array<U32>:
  fst(Array.atomic.add(a, i, 1000))

def texts(+d: Nat, +i: U32) -> Array<String>:
  match d:
    case 0n:
      ALeaf{"text " ++ U32.show(i)}
    case 1n+p:
      l r = texts(p, (i * 2 : U32)) texts(p, (i * 2 + 1 : U32))
      ANode{l, r}

def joined(a: Array<String>) -> String:
  match a:
    case ALeaf{x}:
      x
    case ANode{l, r}:
      x y = joined(l) joined(r)
      x ++ y

def twice(r: Array<String> & Array<String>) -> String:
  (a, b) = r
  joined(a) ++ joined(b)

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(work!(0n)))
    IO.print(U32.show(work!(1n)))
    IO.print(U32.show(work!(3n)))
    IO.print(U32.show(work!(9n)))
    IO.print(U32.show(sum(bump!(bump!(build!(6n, 1), 5), 5))))
    IO.print(U32.show(sum!(bump(build(0n, 1), 0))))
    IO.print(twice!(Array.clone(String, texts!(2n, 1))))

#|56
#|18375
#|80537
#|2789561521
#|2452688
#|1008
#|text 4text 5text 6text 7text 4text 5text 6text 7
