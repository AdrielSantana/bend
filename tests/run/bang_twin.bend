# Three Arrays of 4 to 64 KB that `!`s and the cores store in, swap, clone,
# split, join, drop and make by turns: on a page the device has a copy of
# each, and each side must see what the other stored. What a turn does is
# picked by the words they hold, so a wrong one anywhere changes the line. Its
# arguments are the turns and where the picks begin. gates/page.ts has it once
# more with no atomic: the device then keeps its arrays in another buffer.
import Base

type Bag is Type:
  Bag{a: Array<U32>, b: Array<U32>, c: Array<U32>, x: U32}

def rnd(+x: U32) -> U32:
  +y = (x * 1664525 + 1013904223 : U32)
  U32.xor(y, U32.shrn(y, 15n))

def fst(r: Array<U32> & U32) -> Array<U32>:
  (a, x) = r
  a

def snd(r: Array<U32> & U32) -> U32:
  (a, x) = r
  x

@unsafe
def stored(+d: Nat, +i: U32, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      Array.set(U32, a, (i * 5 + x : U32), (i * x + 1 : U32))
    case 1n+p:
      l r = stored(p, (i * 2 : U32), x, a) stored(p, (i * 2 + 1 : U32), x, a)
      Array.join(U32, l, r)

@unsafe
def added(+d: Nat, +i: U32, +x: U32, +a: Array<U32>) -> Array<U32>:
  match d:
    case 0n:
      fst(Array.atomic.add(a, (i * 5 + x : U32), (i + 1 : U32)))
    case 1n+p:
      l r = added(p, (i * 2 : U32), x, a) added(p, (i * 2 + 1 : U32), x, a)
      Array.join(U32, l, r)

@unsafe
def word(+a: Array<U32>, +i: U32) -> U32:
  snd(Array.get(U32, a, i))

@unsafe
def sum(+d: Nat, +i: U32, +a: Array<U32>, +b: Array<U32>, +c: Array<U32>) -> U32:
  match d:
    case 0n:
      ((word(a, i) * 3 + word(b, i) * 5 + word(c, i) * 7) * (i * 2 + 1) : U32)
    case 1n+p:
      x y = sum(p, (i * 2 : U32), a, b, c) sum(p, (i * 2 + 1 : U32), a, b, c)
      (x + y : U32)

@unsafe
def summed(k: U32, +a: Array<U32>, +b: Array<U32>, +c: Array<U32>, +x: U32) -> Bag:
  match k:
    case 0:
      Bag{a, b, c, (x * 31 + sum(10n, 5, a, b, c) : U32)}
    case 1:
      Bag{a, b, c, x}
    case other:
      Bag{a, b, c, (x * 31 + sum!(13n, 0, a, b, c) : U32)}

def halves(a: Array<U32>, b: Array<U32>, x: U32) -> Bag:
  match a:
    case ALeaf{w}:
      Bag{ALeaf{w}, b, ALeaf{9}, x}
    case ANode{l, r}:
      Bag{b, r, l, x}

def cloned(r: Array<U32> & Array<U32>, c: Array<U32>, x: U32) -> Bag:
  (a, b) = r
  Bag{a, c, b, x}

def joined(r: Array<U32> & Array<U32>) -> Array<U32>:
  (a, b) = r
  ANode{Array.set(U32, a, 4, 4), b}

def swapped(r: Array<U32> & U32, b: Array<U32>, c: Array<U32>, x: U32) -> Bag:
  (a, +w) = r
  Bag{b, Array.set(U32, a, (w * 3 : U32), w), c, (x + w : U32)}

def turned(a: Array<U32>, b: Array<U32>, c: Array<U32>, +x: U32) -> Bag:
  Bag{Array.set(U32, c, x, x), a, Array.set(U32, b, (x * 7 : U32), 3), x}

def one(b: Array<U32>, c: Array<U32>, +x: U32) -> Array<U32>:
  Array.set(U32, b, x, snd(Array.get(U32, c, 9)))

def many(+n: Nat, +i: U32, +x: U32, a: Array<U32>) -> Array<U32>:
  match n:
    case 0n:
      a
    case 1n+m:
      many(m, (i * 5 + 3 : U32), x, Array.set(U32, a, i, (i + x : U32)))

def made(+d: Nat, +x: U32) -> Array<U32>:
  Array.set(U32, Array.new(U32, d, x), 9, 9)

# two made at once, for the two on either side of one that stays
def sides(b: Array<U32>, +x: U32) -> Bag:
  Bag{made(10n, x), b, made(10n, (x + 1 : U32)), x}

@unsafe
def act(k: U32, a: Array<U32>, b: Array<U32>, c: Array<U32>, +x: U32) -> Bag:
  match k:
    case 0:
      Bag{stored!(9n, 0, x, a), b, c, x}
    case 1:
      Bag{stored(8n, 0, x, a), b, c, x}
    case 2:
      Bag{a, added!(8n, 0, x, b), c, x}
    case 3:
      Bag{a, added(8n, 0, x, b), c, x}
    case 4:
      Bag{c, many!(300n, x, 5, a), b, x}
    case 5:
      Bag{a, many(500n, x, 1, b), c, x}
    case 6:
      cloned!(Array.clone(U32, c), b, x)
    case 7:
      cloned(Array.clone(U32, a), c, x)
    case 8:
      halves!(a, b, x)
    case 9:
      halves(a, b, x)
    case 10:
      sides!(b, x)
    case 11:
      Bag{b, one!(Array.new(U32, 12n, 4), c, x), made(11n, x), x}
    case 12:
      Bag{joined(Array.clone(U32, a)), b, c, x}
    case 13:
      swapped(Array.swap(U32, a, x, 11), b, c, x)
    case 14:
      turned!(a, b, c, x)
    case other:
      Bag{fst(Array.atomic.add(a, x, 5)), b, one(c, Array.new(U32, 0n, 8), x), x}

# no smaller than 2^10 words and no bigger than 2^14
def fit(big: Bool, small: Bool, a: Array<U32>) -> Array<U32>:
  match big small a:
    case True{} _ ALeaf{w}:
      ALeaf{w}
    case True{} _ ANode{l, r}:
      r
    case False{} True{} a:
      Array.set(U32, Array.new(U32, 11n, 77), 5, snd(Array.get(U32, a, 3)))
    case False{} False{} a:
      a

def sized(r: Array<U32> & U32) -> Array<U32>:
  (a, +n) = r
  fit(U32.is_gt(n, 16384), U32.is_lt(n, 1024), a)

@unsafe
def told(s: Bag) -> Bag:
  match s:
    case Bag{a, b, c, +x}:
      summed((x / 256 % 4 : U32), sized(Array.size(U32, a)), sized(Array.size(U32, b)), sized(Array.size(U32, c)), x)

# IO.now ends a step of the program: past a fork of the cores a `!` in the
# same step is theirs
@unsafe
def turns(+n: Nat, s: Bag) -> IO(Unit):
  match n s:
    case 0n Bag{a, b, c, x}:
      IO.print(U32.show(x))
    case 1n+m Bag{a, b, c, x}:
      +y = rnd(x)
      do IO<Unit>:
        now : Nat <- IO.now()
        turns(m, told(act((y % 16 : U32), a, b, c, y)))

def number(s: String) -> U32:
  Maybe.default(&2, U32, U32.read(s), 0)

@unsafe
def begun(+n: Nat, x: U32) -> IO(Unit):
  turns(n, Bag{made(10n, 1), made(11n, 2), made(12n, 3), x})

@unsafe
def asked(xs: List<String>) -> IO(Unit):
  match xs:
    case Con{program, Con{n, Con{x, rest}}}:
      begun(U32.to_nat(number(n)), number(x))
    case other:
      begun(100n, 5)

def main() -> IO(Unit):
  do IO<Unit>:
    xs : List<String> <- IO.args()
    asked(xs)

#|3456691535
