# An Array of 16 KB that `!`s and the cores share by turns: on a page the
# device has a copy of it, and each side must see what the other stored. The
# lanes store in every word, or in one of each nine; the cores read one, or
# all of them side by side, store in some, a thread each in neighbours, and
# split it; and an array the lanes made takes its place. After each turn the
# lanes, or the cores, sum it whole. gates/page.ts has it once more with an
# atomic of the cores for a store of theirs.
import Base

@unsafe
def stored(+d: Nat, +i: U32, +x: U32, +gap: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set(U32, a, (i * gap : U32), (i * x + 1 : U32))
    case 1n+p:
      l r = stored(p, (i * 2 : U32), x, gap, a) stored(p, (i * 2 + 1 : U32), x, gap, a)
      Array.join(U32, l, r)

@unsafe
def word(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>) -> U32:
  match d:
    case 0n:
      (word(Array.get(U32, a, i)) * (i + 3) : U32)
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a) sum(p, (i * 2 + 1 : U32), a)
      (x + y : U32)

@unsafe
def summed(+a: Array<U32>, x: U32) -> Array<U32> & U32:
  (a, x)

@unsafe
def told(lanes: Bool, +a: Array<U32>) -> Array<U32> & U32:
  match lanes:
    case True{}:
      summed(a, sum!(12n, 0, a))
    case False{}:
      summed(a, sum(12n, 0, a))

def made(+x: U32) -> Array<U32>:
  Array.new(U32, 12n, x)

def swapped(a: Array<U32>) -> Array<U32>:
  match a:
    case ALeaf{x}:
      ALeaf{x}
    case ANode{l, r}:
      ANode{r, l}

def moved(r: Array<U32> & U32) -> Array<U32>:
  (a, x) = r
  Array.set(U32, a, 7, x)

@unsafe
def turn(k: U32, +x: U32, a: Array<U32>) -> Array<U32>:
  match k:
    case 0:
      stored!(12n, 0, x, 1, a)
    case 1:
      Array.set(U32, a, x, 5)
    case 2:
      stored(10n, 0, x, 1, a)
    case 3:
      stored!(6n, 0, x, 9, a)
    case 4:
      moved(Array.get(U32, stored!(6n, 1, x, 9, a), (x % 64 * 9 : U32)))
    case 5:
      swapped(a)
    case 6:
      made!(x)
    case other:
      stored(8n, 0, x, 16, stored!(8n, 1, x, 7, a))

# IO.now ends a step of the program: past a fork of the cores a `!` in the
# same step is theirs
@unsafe
def turns(n: Nat, +x: U32, h: U32, r: Array<U32> & U32) -> IO(Unit):
  match n:
    case 0n:
      IO.print(U32.show((h * 31 + word(r) : U32)))
    case 1n+m:
      (a, sum) = r
      +y = (x * 1664525 + 1013904223 : U32)
      do IO<Unit>:
        now : Nat <- IO.now()
        turns(m, y, (h * 31 + sum : U32), told(U32.is_lt((y / 65536 % 5 : U32), 4),
          turn((y / 1048576 % 8 : U32), (y / 256 % 4096 : U32), a)))

def main() -> IO(Unit):
  turns(60n, 1, 0, (made(0), 0))

#|4264138252
