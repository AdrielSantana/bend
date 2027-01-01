# A tree of 32 MB for a `!`, with `--gpu 24MB`, while the program holds an Image
# on a page's GPU: the cores run it. But not (`row`) if it takes that Image too,
# in a shared cell and a list not looked at before there is no room: an error.
import Base

def drawn(d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+(+p):
      a b c e = drawn(p, (x * 4 : U32)) drawn(p, (x * 4 + 1 : U32)) drawn(p, (x * 4 + 2 : U32)) drawn(p, (x * 4 + 3 : U32))
      Qua{a, b, c, e}

def pix(i: Image) -> U32:
  match i:
    case Pix{x}:
      x
    case Qua{a, b, c, d}:
      3

# the first quarter's colour
def seen(i: Image) -> U32:
  match i:
    case Pix{x}:
      x
    case Qua{a, b, c, d}:
      pix(a)

type Oak is Data:
  Tip{x: U32}
  Bough{l: Oak, r: Oak}

def grown(+d: Nat, +x: U32) -> Oak:
  match d:
    case 0n:
      Tip{x}
    case 1n+p:
      Bough{grown(p, (x * 2 : U32)), grown(p, (x * 2 + 1 : U32))}

def oak(t: Oak) -> U32:
  match t:
    case Tip{x}:
      x
    case Bough{l, r}:
      x y = oak(l) oak(r)
      (x * 3 + y * 5 + 1 : U32)

type Row is Data:
  End{}
  Row{i: Image, r: Row}

def all(xs: Row) -> U32:
  match xs:
    case End{}:
      0
    case Row{i, rest}:
      x y = seen(i) all(rest)
      (x * 7 + y : U32)

# a list with an Image, and a tree that does not fit
def both(xs: Row, t: Oak) -> U32:
  x y = all(xs) oak(t)
  (x * 7 + y : U32)

def beside(+xs: Row) -> String:
  U32.show(oak!(grown(21n, 1))) ++ " " ++ U32.show(all!(xs))

def within(+i: Image) -> String:
  U32.show(both!(Row{i, End{}}, grown(21n, 1))) ++ " " ++ U32.show(seen!(i))

def told(args: List<String>, i: Image) -> String:
  match args:
    case Con{program, Con{x, rest}}:
      within(i)
    case other:
      beside(Row{i, End{}})

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    IO.print(told(args, drawn!(1n, 11)))

#|1227133513 308
