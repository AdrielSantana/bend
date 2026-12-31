# Three Images that the cores never open: `!`s make them, take them, only look
# at them and hand them on, and the program holds them, copies them, wraps them
# in nodes of its own and drops them, so on a page they stay on the device. What
# a turn does is picked by a number that takes in their sums, so a wrong one
# anywhere changes the line. Its arguments are the turns and where the picks
# begin.
import Base

type Bag is Type:
  Bag{a: Image, b: Image, c: Image, x: U32}

def rnd(+x: U32) -> U32:
  +y = (x * 1664525 + 1013904223 : U32)
  U32.xor(y, U32.shrn(y, 15n))

def paint(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{(x * 1664525 + 1013904223 : U32)}
    case 1n+p:
      +y = (x * 4 : U32)
      a b c e = paint(p, y) paint(p, (y + 1 : U32)) paint(p, (y + 2 : U32)) paint(p, (y + 3 : U32))
      Qua{a, b, c, e}

# turned, and no deeper than d
def next(+d: Nat, +x: U32, i: Image) -> Image:
  match d:
    case 0n:
      match i:
        case Pix{c}:
          Pix{(c * 1664525 + x : U32)}
        case Qua{a, b, c, e}:
          Pix{9}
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

def mixed(+x: U32, a: Image, +b: Image, c: Image) -> Bag:
  Bag{Qua{c, b, Pix{x}, b}, a, Pix{4}, x}

def seq(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+p:
      Qua{seq(p, (x + 1 : U32)), Pix{x}, seq(p, (x + 3 : U32)), Pix{2}}

def summed(+a: Image, +b: Image, +c: Image, +x: U32) -> Bag:
  Bag{a, b, c, (sum!(6n, a) * 3 + sum!(6n, b) * 5 + sum!(7n, c) + x : U32)}

def looked(+a: Image, b: Image, c: Image, +x: U32) -> Bag:
  Bag{a, b, c, (sum!(6n, a) + x * 31 : U32)}

def copied(+a: Image, x: U32) -> Bag:
  Bag{a, Qua{a, Pix{1}, a, Pix{2}}, a, x}

def pair(+a: Image, b: Image, +x: U32) -> Bag:
  Bag{a, next!(4n, x, a), b, x}

def turned(a: Image, b: Image, c: Image, +x: U32) -> Bag:
  Bag{next(5n, x, a), c, b, x}

def act(k: U32, a: Image, b: Image, c: Image, +x: U32) -> Bag:
  match k:
    case 0:
      Bag{paint!(5n, x), a, b, x}
    case 1:
      Bag{next!(3n, x, a), b, c, x}
    case 2:
      Bag{Qua{a, b, Pix{x}, Pix{1}}, c, Pix{4}, x}
    case 3:
      mixed!(x, a, b, c)
    case 4:
      copied!(a, x)
    case 5:
      Bag{next!(5n, x, Qua{seq(6n, x), a, b, seq(3n, x)}), c, Pix{5}, x}
    case 6:
      pair(a, b, x)
    case 7:
      Bag{b, Pix{x}, a, x}
    case 8:
      turned!(a, b, c, x)
    case 9:
      summed(a, b, c, x)
    case other:
      looked(c, a, b, x)

def turns(+n: Nat, s: Bag) -> U32:
  match n s:
    case 0n Bag{a, b, c, x}:
      (sum!(7n, a) * 3 + sum!(7n, b) * 5 + sum!(7n, c) + x : U32)
    case 1n+m Bag{a, b, c, x}:
      +y = rnd(x)
      turns(m, act((y % 11 : U32), a, b, c, y))

def number(s: String) -> U32:
  Maybe.default(&2, U32, U32.read(s), 0)

def asked(xs: List<String>) -> U32:
  match xs:
    case Con{program, Con{n, Con{x, rest}}}:
      turns(U32.to_nat(number(n)), Bag{Pix{1}, Pix{2}, Pix{3}, number(x)})
    case other:
      turns(100n, Bag{Pix{1}, Pix{2}, Pix{3}, 11})

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(U32.show(asked(xs)))

#|4261493896
