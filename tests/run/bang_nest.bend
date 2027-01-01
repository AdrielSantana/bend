# Loops in loops, each of fewer turns than a page's lanes ask in, and 39 million
# of the innermost: each begins its count where the turn of the one around it
# says, so the bound ends them, or they would hold the GPU and the screen with it
# for seconds. With an Image that only the device has, so that the cores cannot
# run it and the error shows.
import Base

def third(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      third(m, U32.xor((x * 1664525 + 1013904223 : U32), U32.shrn(x, 7n)))

def second(n: Nat, +k: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      second(m, k, (third(k, x) + 1 : U32))

def turns(n: Nat, +k: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      turns(m, k, second(k, k, x))

def made(+x: U32) -> Image:
  Qua{Pix{x}, Pix{1}, Pix{2}, Pix{3}}

def seen(i: Image) -> U32:
  match i:
    case Pix{x}:
      x
    case Qua{a, b, c, d}:
      7

def held(i: Image, +n: Nat) -> U32:
  turns(n, 14n, seen(i))

def told(xs: List<String>) -> Nat:
  match xs:
    case Con{program, Con{x, rest}}:
      200000n
    case other:
      200n

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    IO.print(U32.show(held!(made!(5), told(xs))))

#|3603804143
