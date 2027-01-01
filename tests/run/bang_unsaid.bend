# A `!` past the device's heap, with `--gpu 24MB`, whose lanes then store a 0
# where a program with atomics had the error's word, among its arrays: the host
# must hear of it all the same.
import Base

def snd(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

# puts 0 in the array of a list, k turns after the lists are made: what it had
def hit(k: Nat, p: List<Array<U32>>, q: List<U32>) -> U32:
  match k p q:
    case 0n Con{a, r} Con{y, s}:
      (snd(Array.swap(U32, a, 0, 0)) + y : U32)
    case 0n p q:
      5
    case 1n+m p q:
      hit(m, p, q)

def fill(n: Nat, +y: U32, +i: U32, +x: U32) -> U32:
  match n:
    case 0n:
      x
    case 1n+m:
      fill(m, y, (i + 1 : U32), (x + hit(2n, Con{Array.new(U32, 0n, i), Nil{}}, Con{y, Nil{}}) : U32))

def leaves(d: Nat, +y: U32, +i: U32) -> U32:
  match d:
    case 0n:
      fill(20n, y, i, 0)
    case 1n+(+p):
      a b = leaves(p, y, (i * 2 : U32)) leaves(p, y, (i * 2 + 1 : U32))
      (a + b : U32)

def word(a: Array<U32>) -> U32:
  snd(Array.get(U32, a, 0))

# six arrays that leave the lanes some 160 pages
def beside(+y: U32, a: Array<U32>, b: Array<U32>, c: Array<U32>, d: Array<U32>, e: Array<U32>, f: Array<U32>) -> U32:
  (leaves(7n, y, 0) + word(a) + word(b) + word(c) + word(d) + word(e) + word(f) : U32)

def new(+d: Nat) -> Array<U32>:
  Array.new(U32, d, 1)

def one(a: Array<U32>) -> U32:
  snd(Array.atomic.add(a, 0, 1))

def main() -> IO(Unit):
  do IO<Unit>:
    IO.print(U32.show(one!(Array.new(U32, 0n, 7))))
    IO.print(U32.show(beside!(48, new(22n), new(20n), new(19n), new(17n), new(16n), new(15n))))

#|7
#|309766
