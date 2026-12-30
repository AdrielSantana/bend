# a bang divides U32s on the GPU, where Metal folds a constant dividend within
# 128 of 2^32 through an f32: the quotient stays exact by a divisor known only
# at run time (zero too), and by a literal one, a power of two or not
import Base

def mix(h: U32, x: U32) -> U32:
  (h * 31 + x : U32)

def by_run(+y: U32) -> U32:
  a = mix((4294967295 / y : U32), (4294967168 / y : U32))
  b = mix((4294967232 % y : U32), (4294967295 % (y - 1 : U32) : U32))
  mix(a, b)

def by_lit(+x: U32) -> U32:
  a = mix((x / 16 : U32), (x % 4096 : U32))
  b = mix((x / 7 : U32), (x % 10 : U32))
  c = mix((x / 4294967295 : U32), (x % 2147483648 : U32))
  mix(mix(a, b), c)

def quos(+d: Nat, +i: U32) -> U32:
  match d:
    case 0n:
      mix(by_run((i + 1 : U32)), by_lit((4294967295 - i : U32)))
    case 1n+p:
      a b = quos(p, (i * 2 : U32)) quos(p, (i * 2 + 1 : U32))
      mix(a, b)

def main() -> IO(Unit):
  IO.print(U32.show(quos!(4n, 0)))

#|1926160632
