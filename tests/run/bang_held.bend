# An Image that a page's program holds and never touches while the device's heap
# fills by its two ends, so with `40 +RTS --gpu 24MB` it starts anew on the way
# and what is held must go over. In the first line each turn gives a `!` a tree
# of the cores' that goes into the next Image whole: what the cores laid on the
# device is not theirs to use again while the held one is there. In the second
# each turn makes an Image and drops it: what a lane frees is its own to use
# again, so the lanes' end grows though nothing more is held.
import Base

def seq(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{(x * 1664525 + 1013904223 : U32)}
    case 1n+p:
      +y = (x * 4 : U32)
      Qua{seq(p, y), seq(p, (y + 1 : U32)), seq(p, (y + 2 : U32)), seq(p, (y + 3 : U32))}

def cut(+d: Nat, i: Image) -> Image:
  match d:
    case 0n:
      match i:
        case Pix{c}:
          Pix{c}
        case Qua{a, b, c, e}:
          Pix{7}
    case 1n+p:
      match i:
        case Pix{c}:
          Pix{(c + 1 : U32)}
        case Qua{a, b, c, e}:
          a b c e = cut(p, a) cut(p, b) cut(p, c) cut(p, e)
          Qua{a, b, c, e}

def wrap(+x: U32, i: Image, j: Image) -> Image:
  Qua{i, j, Pix{x}, Pix{(x + 1 : U32)}}

def sum(+d: Nat, i: Image) -> U32:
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

def turns(n: Nat, +x: U32, held: Image, k: Image) -> U32:
  match n:
    case 0n:
      (sum!(9n, k) * 3 + sum!(9n, held) : U32)
    case 1n+m:
      turns(m, (x + 1 : U32), held, wrap!(x, seq(7n, x), cut!(3n, k)))

def paint(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+p:
      a b c e = paint(p, (x * 5 : U32)) paint(p, (x + 1 : U32)) paint(p, (x + 2 : U32)) paint(p, (x + 3 : U32))
      Qua{a, b, c, e}

def twice(+x: U32, +i: Image) -> U32:
  (sum!(8n, cut!(2n, i)) + sum!(9n, i) * x : U32)

def dropped(n: Nat, +x: U32, held: Image, h: U32) -> U32:
  match n:
    case 0n:
      (sum!(9n, held) + h : U32)
    case 1n+m:
      dropped(m, (x + 1 : U32), held, (h * 31 + twice(x, Qua{paint!(7n, x), Pix{x}, Pix{1}, Pix{2}}) : U32))

def asked(xs: List<String>) -> Nat:
  match xs:
    case Con{program, Con{n, rest}}:
      U32.to_nat(Maybe.default(&2, U32, U32.read(n), 0))
    case other:
      4n

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    +n : Nat = asked(xs)
    IO.print(U32.show(turns(n, 1, wrap!(9, seq(3n, 5), Pix{1}), Pix{0})))
    IO.print(U32.show(dropped(n, 1, wrap!(9, seq(3n, 5), Pix{1}), 0)))

#|2380422191
#|118572714
