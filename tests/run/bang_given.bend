# A list with an Image that stays on a page's GPU, held in a shared cell whose
# other holder is gone: a `!` owns it, and gives it back unopened in a longer one.
import Base

type Row is Data:
  End{}
  Row{i: Image, r: Row}

def sum(+d: Nat, +i: Image) -> U32:
  match d:
    case 0n:
      match i:
        case Pix{c}:
          c
        case Qua{a, b, c, e}:
          7
    case 1n+p:
      match i:
        case Pix{c}:
          c
        case Qua{a, b, c, e}:
          a b c e = sum(p, a) sum(p, b) sum(p, c) sum(p, e)
          (a * 3 + b * 5 + c * 7 + e * 2 : U32)

def rowed(+r: Row) -> U32:
  match r:
    case End{}:
      1
    case Row{i, rest}:
      x y = sum(6n, i) rowed(rest)
      (x * 7 + y * 3 : U32)

def made(+x: U32) -> Image:
  Qua{Pix{x}, Pix{1}, Pix{2}, Pix{3}}

def added(r: Row, +x: U32) -> Row:
  Row{Pix{x}, r}

type Two is Data:
  Two{x: Row, y: Row}

def twice(+r: Row) -> Two:
  Two{r, r}

def first(t: Two) -> Row:
  match t:
    case Two{x, y}:
      x

def main() -> IO(Unit):
  IO.print(U32.show(rowed!(added!(first(twice(Row{made!(7), End{}})), 5))))

#|1010
