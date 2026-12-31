# A `!` that passes the device's heap, with `--gpu 32MB`: until its lanes hear of
# it each block they ask for is the same one, so a U32 is read as an array's
# handle and they store anywhere. There lie an array that an earlier `!` made,
# or (`text`) the program's constants; both must be right for the next one.
import Base

def got(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

# stores in an array that a list holds, k turns after the lists are made
def hit(k: Nat, p: List<Array<U32>>, q: List<U32>) -> U32:
  match k p q:
    case 0n Con{a, r} Con{y, s}:
      (got(Array.get(U32, Array.set(U32, a, 0, 77), 0)) + y : U32)
    case 0n p q:
      5
    case 1n+m p q:
      hit(m, p, q)

def len(xs: List<U32>, +n: U32) -> U32:
  match xs:
    case Nil{}:
      n
    case Con{x, rest}:
      len(rest, (n + x : U32))

# n turns, each of which keeps a node and makes two lists of one
def fill(n: Nat, +to: U32, +by: U32, +i: U32, +x: U32, keep: List<U32>) -> U32:
  match n:
    case 0n:
      len(keep, x)
    case 1n+m:
      fill(m, to, by, (i + 1 : U32), (x + hit(2n, Con{Array.new(U32, 0n, 1), Nil{}}, Con{((i % 64 + to) * by : U32), Nil{}}) : U32), Con{i, keep})

def leaves(d: Nat, +to: U32, +by: U32, +i: U32) -> U32:
  match d:
    case 0n:
      fill(4096n, to, by, (i * 8 : U32), 0, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Con{1, Nil{}}}}}}}}}}}}}}}})
    case 1n+(+p):
      a b = leaves(p, to, by, (i * 2 : U32)) leaves(p, to, by, (i * 2 + 1 : U32))
      (a + b : U32)

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>) -> U32:
  match d:
    case 0n:
      got(Array.get(U32, a, i))
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a) sum(p, (i * 2 + 1 : U32), a)
      (x + y : U32)

@unsafe
def told(+a: Array<U32>) -> String:
  U32.show(sum!(12n, 0, a)) ++ " " ++ U32.show(sum(12n, 0, a))

def made(+x: U32) -> Array<U32>:
  Array.new(U32, 12n, x)

@unsafe
def turns(+a: Array<U32>) -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(leaves!(10n, 7820, 512, 0)))
    IO.print(told(a))

def hash(s: String, +h: U32) -> U32:
  match s:
    case SNil{}:
      h
    case SCon{c, rest}:
      hash(rest, (h * 31 + Char.to_u32(c) : U32))

def said(b: Bool) -> String:
  match b:
    case True{}:
      "a line of text"
    case False{}:
      "another"

def text(+x: U32) -> U32:
  hash(said(U32.is_gt(x, 5)), x)

def texts(+x: U32) -> String:
  U32.show(text!(x)) ++ " " ++ U32.show(text(x))

@unsafe
def asked(xs: List<String>) -> IO(Unit):
  match xs:
    case Con{program, Con{x, rest}}:
      do IO<Unit>:
        IO.print(texts(7))
        IO.print(U32.show(leaves!(10n, 128, 2, 0)))
        IO.print(texts(7))
    case other:
      turns(made!(9))

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    asked(xs)

#|3525327872
#|36864 36864
