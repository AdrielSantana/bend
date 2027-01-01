# Defs that a page's GPU gave up on and the cores keep: one that then ran there
# after all, since it took an Image, and goes past the limit again while the
# lanes' words of an array are not read; and one that needs a function which the
# GPU does not hold.
import Base

def drawn(d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+(+p):
      a b c e = drawn(p, (x * 4 : U32)) drawn(p, (x * 4 + 1 : U32)) drawn(p, (x * 4 + 2 : U32)) drawn(p, (x * 4 + 3 : U32))
      Qua{a, b, c, e}

def seen(i: Image) -> U32:
  match i:
    case Pix{x}:
      x
    case Qua{a, b, c, d}:
      w x y z = seen(a) seen(b) seen(c) seen(d)
      (w + x * 3 + y * 5 + z * 7 : U32)

type Row is Data:
  End{}
  Row{i: Image, r: Row}

def all(xs: Row) -> U32:
  match xs:
    case End{}:
      0
    case Row{i, rest}:
      x y = seen(i) all(rest)
      (x * 7 + y : U32)

def spun(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      spun(m, (x * 5 + 1 : U32))

def work(r: Row, n: Nat) -> U32:
  x y = all(r) spun(n, 1)
  (x + y : U32)

def store(+x: U32, a: Array<U32>) -> Array<U32>:
  Array.set(U32, a, 5, x)

def word(r: Array<U32> & U32) -> String:
  (a, x) = r
  U32.show(x)

def read(+n: Nat, a: Array<U32>, x: U32) -> String:
  U32.show(x) ++ " " ++ word(Array.get(U32, a, 5))

# a def that the cores have, once on the device with an Image; then with none,
# while an array is the lanes'
def last(+n: Nat, a: Array<U32>) -> String:
  read(n, a, work!(End{}, n))

def told(d: Nat, +x: F32) -> String:
  match d:
    case 0n:
      F32.show(x)
    case 1n+(+p):
      a b = told(p, (x * 2.0 : F32)) told(p, (x + 0.5 : F32))
      a ++ " " ++ b

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(work!(End{}, 300000n)))
    IO.print(U32.show(work!(Row{drawn!(2n, 1), End{}}, 3n)))
    IO.print(last(300000n, store!(7, Array.new(U32, 12n, 9))))
    IO.print(told!(2n, 1.25))

#|2106441889
#|47868
#|2106441889 7
#|5 3 3.5 2.25
