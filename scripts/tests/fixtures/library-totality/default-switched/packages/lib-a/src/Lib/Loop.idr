module Lib.Loop

%default total

export
answer : Nat
answer = 42

%default covering

export
loop : Nat -> Nat
loop x = loop x
