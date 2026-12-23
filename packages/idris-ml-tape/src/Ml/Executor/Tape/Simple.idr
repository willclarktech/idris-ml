||| `Ml.Executor.Tape.Simple` — `Ml` and the tape backend, with tape's
||| (executor, dtype) cell named `Ex` / `F`. Tutorial and example code writes
||| `Tensor dims Ex F g` and annotates results to `Ex` / `F`, so Idris infers
||| `{ex = Ex} {dt = F}` and no `{ex = }` is ever spelled. Importing another
||| backend's `Simple` instead picks that backend; importing two makes `Ex`
||| ambiguous.
module Ml.Executor.Tape.Simple

import public Ml
import public Ml.Executor

import public Ml.Executor.Tape

%default total

||| Tape's executor.
public export
Ex : Type
Ex = TapeExecutor

||| Tape's default dtype.
public export
F : Type
F = F64
