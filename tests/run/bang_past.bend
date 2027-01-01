# Defs that a page's GPU gave up on and the cores keep: one that then ran there
# after all, since it took an Image, and goes past the limit again with an array
# whose words the lanes stored, for all the cores to read; one that needs a
# function which the GPU does not hold; and one too deep for it.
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

def fifth(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>) -> U32:
  match d:
    case 0n:
      fifth(Array.get(U32, a, i))
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a) sum(p, (i * 2 + 1 : U32), a)
      (x + y : U32)

@unsafe
def work(r: Row, n: Nat, +a: Array<U32>) -> U32:
  x y z = all(r) spun(n, 1) sum(12n, 0, a)
  (x + y + z : U32)

def down(n: Nat, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      (down(m, (x * 3 + 1 : U32)) * 5 + x : U32)

def store(+x: U32, a: Array<U32>) -> Array<U32>:
  Array.set(U32, a, 5, x)

def word(r: Array<U32> & U32) -> String:
  (a, x) = r
  U32.show(x)

def read(+n: Nat, a: Array<U32>, x: U32) -> String:
  U32.show(x) ++ " " ++ word(Array.get(U32, a, 5))

# a def that the cores have, once on the device with an Image; then with none,
# while an array is the lanes'
@unsafe
def last(+n: Nat, +a: Array<U32>) -> String:
  read(n, a, work!(End{}, n, a))

def told(d: Nat, +x: F32) -> String:
  match d:
    case 0n:
      F32.show(x)
    case 1n+(+p):
      a b = told(p, (x * 2.0 : F32)) told(p, (x + 0.5 : F32))
      a ++ " " ++ b

@unsafe
def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(work!(End{}, 300000n, Array.new(U32, 12n, 0))))
    IO.print(U32.show(work!(Row{drawn!(2n, 1), End{}}, 3n, Array.new(U32, 12n, 0))))
    IO.print(last(300000n, store!(7, Array.new(U32, 12n, 9))))
    IO.print(told!(2n, 1.25))
    IO.print(U32.show(down!(500n, 1)))

#|2106441889
#|47868
#|2106478751 7
#|5 3 3.5 2.25
#|4096124003
