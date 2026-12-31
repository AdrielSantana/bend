# A text, a closure and a list handed to a `!`, and a list, a text and words of
# two sizes handed back: on a page, copied there and home.
import Base

def count(n: Nat, +i: U32, xs: List<U32>) -> List<U32>:
  match n:
    case 0n:
      xs
    case 1n+p:
      count(p, (i + 1 : U32), i <> xs)

def add(xs: List<U32>, +s: U32) -> U32:
  match xs:
    case Nil{}:
      s
    case Con{h, t}:
      add(t, (s * 7 + h : U32))

def apply(f: U32 -> U32, xs: List<U32>) -> U32:
  f(add(xs, 1))

def hello(name: String, +k: U32) -> String & (Nat & F32):
  ("hello, " ++ name ++ " " ++ U32.show(k), (Nat.mul(U32.to_nat(k), 1000003n), U32.to_f32(k)))

def told(r: String & (Nat & F32)) -> String:
  (text, (n, x)) = r
  text ++ " " ++ Nat.show(n) ++ " " ++ F32.show(x)

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(told(hello!("a name of more than one word", 4200000)))
    IO.print(U32.show(apply!(x => (x * 5 : U32), [1, 2, 3])))
    IO.print(U32.show(apply!(U32.add(9), [4, 5, 6])))
    IO.print(U32.show(add(count!(30000n, 0, [7, 8]), 0)))
    IO.print("done")

#|hello, a name of more than one word 4200000 4200012600000 4200000
#|2045
#|589
#|516698465
#|done
