# Trees of forks of any shape, each `!` one that its seed draws: long and thin
# ones, wide ones, tasks that cannot fork beside ones that do, and a second
# fork that waits for the first. `style` has eight digits, one a kind of node.
import Base

def mix(+x: U32) -> U32:
  U32.xor((x * 1664525 + 1013904223 : U32), U32.shrn((x * 1664525 : U32), 13n))

def work(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      work(m, mix(x))

def tiny(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+(+m):
      a b = tiny(m, x) tiny(m, (x + 1 : U32))
      (a * 31 + b : U32)

def kind_in(more: Bool, +style: U32, +x: U32) -> Nat:
  match more:
    case True{}:
      U32.to_nat((U32.shrn(style, U32.to_nat(((x .&. 7) * 4 : U32))) .&. 7 : U32))
    case False{}:
      0n

def kind(+room: U32, +style: U32, +x: U32) -> Nat:
  kind_in((room > 0 : U32), style, U32.shrn(x, 16n))

# At most `room` nodes of the kinds over 0, and `n` of them one under another.
def shape(n: Nat, k: Nat, +room: U32, +style: U32, +x: U32) -> U32:
  match n k:
    case 0n _:
      x
    case 1n+m 0n:
      work(5n, x)
    case 1n+m 1n:
      a b = shape(m, kind((room - 1 : U32), style, mix(x)), (room - 1 : U32), style, mix(x)) work(9n, x)
      (a * 31 + b : U32)
    case 1n+m 2n:
      a b = shape(m, kind((room - 1 : U32), style, mix(x)), (room - 1 : U32), style, mix(x)) tiny(0n, x)
      (a * 31 + b : U32)
    case 1n+m 3n:
      a b = shape(m, kind((room - 1 : U32), style, mix(x)), (room - 1 : U32), style, mix(x)) tiny(3n, x)
      (a * 31 + b : U32)
    case 1n+(+m) 4n:
      +r = ((room - 1) / 2 : U32)
      a b = shape(m, kind(r, style, mix(x)), r, style, mix(x)) shape(m, kind(r, style, mix((x + 7 : U32))), r, style, mix((x + 7 : U32)))
      (a * 31 + b : U32)
    case 1n+(+m) _:
      +r = ((room - 1) / 2 : U32)
      a b = shape(m, kind(r, style, mix(x)), r, style, mix(x)) work(3n, x)
      +y  = (a * 31 + b : U32)
      c d = shape(m, kind(r, style, mix(y)), r, style, mix(y)) work(4n, y)
      (c * 31 + d : U32)

def shapes(n: Nat, +room: U32, +style: U32, +x: U32) -> IO(Unit):
  match n:
    case 0n:
      IO.pure(Unit, Unit{})
    case 1n+m:
      do IO<Unit>:
        IO.print(U32.show(shape!(1000n, kind(room, style, x), room, style, x)))
        shapes(m, room, mix(style), mix(x))

def main() -> IO(Unit):
  do IO<Unit>:
    shapes(1n, 300, 572596769, 1)
    shapes(3n, 200, 287454021, 5)

#|3199514353
#|945804096
#|3725300950
#|838707863
