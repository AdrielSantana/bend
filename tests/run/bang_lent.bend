# What a `!` is given of an Image that the program keeps: the first turns of
# each round hand one over lent, given and kept at once, the next take two for
# a number alone, the next have many lanes let go of a tree of the cores', and
# the last wraps a node of the cores' that holds an Image of several handles
# and outlives it. On a page the Images stay on the device, and one freed too
# early or laid over changes the line. Its argument is the rounds.
import Base

def paint(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{(x * 1664525 + 1013904223 : U32)}
    case 1n+p:
      +y = (x * 4 : U32)
      a b c e = paint(p, y) paint(p, (y + 1 : U32)) paint(p, (y + 2 : U32)) paint(p, (y + 3 : U32))
      Qua{a, b, c, e}

# turned: what is deeper than d goes over whole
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

def seq(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+p:
      Qua{seq(p, (x + 1 : U32)), Pix{x}, seq(p, (x + 3 : U32)), Pix{2}}

def top(i: Image) -> U32:
  match i:
    case Pix{c}:
      c
    case Qua{a, b, c, e}:
      1

def spent(+x: U32, i: Image) -> U32:
  top(next(2n, x, i))

# leaves that all let go of one Image
def many(+d: Nat, +x: U32, +i: Image) -> U32:
  match d:
    case 0n:
      spent(x, i)
    case 1n+p:
      a b = many(p, (x * 2 : U32), i) many(p, (x * 2 + 1 : U32), i)
      (a + b : U32)

def shed(+x: U32, +i: Image) -> U32:
  (sum!(3n, i) + many!(9n, x, i) : U32)

def numbers(+x: U32, +a: Image, +b: Image) -> U32:
  (spent!(x, a) * 3 + spent!(x, b) * 5 + shed(x, seq(4n, x)) + shed(3, seq(4n, 3)) + sum!(6n, a) + sum!(6n, b) * 7 : U32)

def onto(+x: U32, +a: Image, b: Image) -> Image:
  Qua{next(2n, x, b), Pix{sum(6n, a)}, Pix{x}, Pix{7}}

# one handle is lent, one given and one kept
def thrice(+x: U32, +a: Image) -> U32:
  numbers(x, a, onto!(x, a, a))

def wrap(+x: U32, i: Image) -> Image:
  Qua{i, Pix{x}, Pix{1}, Pix{2}}

def outlived(+x: U32, i: Image, y: U32) -> U32:
  (sum!(5n, paint!(5n, x)) + sum!(7n, i) * 3 + y : U32)

def under(+x: U32, +i: Image) -> U32:
  outlived(x, wrap!(x, i), sum!(6n, i))

def two(+i: Image) -> Image & Image:
  (i, Qua{i, Pix{1}, i, Pix{2}})

# an Image of several handles, under a node that a `!` wraps and the program
# drops
def alone(+x: U32, r: Image & Image) -> U32:
  (a, b) = r
  under(x, Qua{a, Pix{x}, Pix{3}, Pix{4}})

def rounds(n: Nat, +x: U32, h: U32, held: Image) -> U32:
  match n:
    case 0n:
      (h + sum!(6n, held) : U32)
    case 1n+m:
      rounds(m, (x + 1 : U32), (h * 31 + thrice(x, Qua{paint!(5n, x), Pix{x}, Pix{1}, Pix{2}}) + alone(x, two!(paint!(4n, x))) : U32), held)

def asked(xs: List<String>) -> Nat:
  match xs:
    case Con{program, Con{n, rest}}:
      U32.to_nat(Maybe.default(&2, U32, U32.read(n), 0))
    case other:
      5n

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(U32.show(rounds(asked(xs), 1, 0, paint!(4n, 7))))

#|2377454853
