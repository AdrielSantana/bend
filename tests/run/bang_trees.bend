# A tree handed to a `!` and handed back: made there, lent and used again here,
# given away, and one whose halves are the same node. On a page the GPU shares
# no memory with the program, and each is copied there and home.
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

def trees(+t: Tree) -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(total!(t)))
    IO.print(U32.show(total!(Node{t, t})))
    IO.print(U32.show(total(twins!(3n, t))))
    IO.print(U32.show(total(flip!(flip!(t)))))
    IO.print(U32.show(total(t)))

def main() -> IO(Unit):
  do IO<Unit>:
    trees(grow(9n, 5))
    trees(twins!(8n, grow(3n, 2)))
    IO.print("done")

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
#|done
