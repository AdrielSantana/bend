# An array of Images, one made here of an Image that a page's GPU has and that
# nothing else holds. The program drops its old array as the new one comes: what
# the new one holds there is not to be laid over.
import Base

def sum(+d: Nat, +i: Image) -> U32:
  match d:
    case 0n:
      match i:
        case Pix{c}:
          c
        case Qua{a, b, c, e}:
          7
    case 1n+p:
      match i:
        case Pix{c}:
          c
        case Qua{a, b, c, e}:
          a b c e = sum(p, a) sum(p, b) sum(p, c) sum(p, e)
          (a * 3 + b * 5 + c * 7 + e * 2 : U32)

def made(+x: U32) -> Image:
  Qua{Pix{x}, Pix{1}, Pix{2}, Pix{3}}

def img(r: Array<Image> & Image) -> Image:
  (a, x) = r
  x

@unsafe
def sumo(+d: Nat, +i: U32, +o: Array<Image>) -> U32:
  match d:
    case 0n:
      sum(4n, img(Array.get(Image, o, i)))
    case 1n+p:
      x y = sumo(p, (i * 2 : U32), o) sumo(p, (i * 2 + 1 : U32), o)
      (x * 3 + y : U32)

def deep(+d: Nat, +x: U32) -> Image:
  match d:
    case 0n:
      Pix{x}
    case 1n+p:
      Qua{deep(p, (x * 4 : U32)), deep(p, (x * 4 + 1 : U32)), deep(p, (x * 4 + 2 : U32)), deep(p, (x * 4 + 3 : U32))}

def both(+a: Image, +x: U32) -> Image:
  Qua{a, Pix{x}, a, Pix{1}}

def dup(+i: Image) -> Image & Image:
  (i, i)

def duo(+x: U32) -> Image & Image:
  dup(made(x))

def one(p: Image & Image) -> Image:
  (a, b) = p
  a

@unsafe
def read(+o: Array<Image>) -> U32:
  (sumo!(2n, 0, o) * 31 + sum!(4n, deep(3n, 9)) + sumo!(2n, 0, o) : U32)

def main() -> IO(Unit):
  IO.print(U32.show(read(Array.set(Image, Array.new(Image, 2n, Pix{5}), 1, both(one(duo!(7)), 4)))))

#|3029965
