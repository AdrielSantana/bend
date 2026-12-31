# An array that a `!` stores in while the program has a second handle of it:
# both must read what the lanes stored, whether it goes to a page's device
# whole each time, has a copy there, or holds nodes. Each line has word 3 by the
# one and word 5 by the other.
import Base

@unsafe
def stored(+d: Nat, +i: U32, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set(U32, a, i, (i * x + 1 : U32))
    case 1n+p:
      l r = stored(p, (i * 2 : U32), x, a) stored(p, (i * 2 + 1 : U32), x, a)
      Array.join(U32, l, r)

@unsafe
def named(+d: Nat, +i: U32, +x: U32, +a: Array<String>) -> Array<String>:
  match d:
    case 0n:
      Array.set(String, a, i, U32.show((i * x + 1 : U32)))
    case 1n+p:
      l r = named(p, (i * 2 : U32), x, a) named(p, (i * 2 + 1 : U32), x, a)
      Array.join(String, l, r)

def word(r: Array<U32> & U32) -> String:
  (a, x) = r
  U32.show(x)

def text(r: Array<String> & String) -> String:
  (a, x) = r
  x

@unsafe
def words(a: Array<U32>, b: Array<U32>) -> String:
  word(Array.get(U32, a, 3)) ++ " " ++ word(Array.get(U32, b, 5))

@unsafe
def texts(a: Array<String>, b: Array<String>) -> String:
  text(Array.get(String, a, 3)) ++ " " ++ text(Array.get(String, b, 5))

@unsafe
def both(+d: Nat, +x: U32, +a: Array<U32>) -> String:
  words(a, stored!(d, 0, x, a))

@unsafe
def both_texts(+d: Nat, +x: U32, +a: Array<String>) -> String:
  texts(a, named!(d, 0, x, a))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(both(5n, 7, Array.new(U32, 5n, 9)))
    IO.print(both(12n, 11, Array.new(U32, 12n, 9)))
    IO.print(both_texts(5n, 13, Array.new(String, 5n, "nine")))

#|22 36
#|34 56
#|40 66
