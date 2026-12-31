# Images that the cores never open: `!`s make them, take them and hand them
# on, so on a page they stay on the device. back takes the last one apart and
# makes the next of it, lost makes one a turn that nothing takes, and kept
# holds one shared while others come, go and take it in whole. Each prints a
# sum the last `!` finds. Its argument is the turns, 8 when none is said.
import Base

def paint(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{(x * 1664525 + 1013904223 : U32)}
    case 1n+p:
      +y = (x * 4 : U32)
      a b c e = paint(p, y) paint(p, (y + 1 : U32)) paint(p, (y + 2 : U32)) paint(p, (y + 3 : U32))
      Qua{a, b, c, e}

def next(+d: Nat, +x: U32, i: Image) -> Image:
  match d:
    case 0n:
      match i:
        case Pix{c}:
          Pix{(c * 1664525 + x : U32)}
        case Qua{a, b, c, e}:
          Qua{b, c, e, a}
    case 1n+p:
      match i:
        case Pix{c}:
          Pix{(c + x : U32)}
        case Qua{a, b, c, e}:
          a b c e = next(p, x, a) next(p, x, b) next(p, x, c) next(p, x, e)
          Qua{b, a, e, c}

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

# both of them, whole, over a half that is new
def join(+x: U32, i: Image, j: Image) -> Image:
  Qua{i, j, paint(2n, x), Pix{x}}

def back(n: Nat, +x: U32, i: Image) -> Image:
  match n:
    case 0n:
      i
    case 1n+m:
      back(m, (x + 1 : U32), next!(6n, x, i))

def lost(n: Nat, +x: U32, i: Image) -> Image:
  match n:
    case 0n:
      i
    case 1n+m:
      lost(m, (x + 1 : U32), paint!(6n, x))

def kept(n: Nat, +x: U32, +i: Image, j: Image) -> Image:
  match n:
    case 0n:
      j
    case 1n+m:
      kept(m, (x + 1 : U32), i, next!(3n, x, join!(x, i, paint!(4n, x))))

def asked(xs: List<String>) -> Nat:
  match xs:
    case Con{program, Con{n, rest}}:
      U32.to_nat(Maybe.default(&2, U32, U32.read(n), 0))
    case other:
      8n

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    +n : Nat = asked(xs)
    IO.print(U32.show(sum!(6n, back(n, 1, paint!(6n, 1)))))
    IO.print(U32.show(sum!(6n, lost(n, 1, Pix{0}))))
    IO.print(U32.show(sum!(6n, kept(n, 1, paint!(5n, 5), Pix{0}))))

#|3852813740
#|1516445112
#|2264607002
