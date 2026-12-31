# A loop in a loop, one lane's alone. Its arguments are the turns of each: a
# page's `!` ends with an error past 2^18 of a loop, and past 2^24 of all those
# of a task, as with `100000 4000`, which would hold the GPU for seconds.
import Base

def inner(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      inner(m, U32.xor((x * 1664525 + 1013904223 : U32), U32.shrn(x, 7n)))

def outer(n: Nat, +k: Nat, x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      outer(m, k, inner(k, x))

def number(s: String) -> Nat:
  U32.to_nat(Maybe.default(&2, U32, U32.read(s), 0))

def asked(xs: List<String>) -> U32:
  match xs:
    case Con{program, Con{n, Con{k, rest}}}:
      outer!(number(n), number(k), 7)
    case other:
      outer!(1000n, 1000n, 7)

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(U32.show(asked(xs)))

#|1365474772
