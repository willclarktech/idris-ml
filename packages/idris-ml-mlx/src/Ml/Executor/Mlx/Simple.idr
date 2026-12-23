||| `Ml.Executor.Mlx.Simple` — `Ml` and the mlx backend, with mlx's
||| (executor, dtype) cell named `Ex` / `F` for the stream the program
||| supplies: `Tensor dims (Ex MGpu) (F MGpu) g`. `F` reduces per stream, so
||| the `Compatible` gate still rejects F64 on Metal. Importing another
||| backend's `Simple` instead picks that backend; importing two makes `Ex`
||| ambiguous.
module Ml.Executor.Mlx.Simple

import public Ml
import public Ml.Executor

import public Ml.Executor.Mlx

%default total

parameters (s : MlxStream)
  ||| Mlx's executor on stream `s`.
  public export
  Ex : Type
  Ex = MlxExecutor s

  ||| Mlx's default dtype on stream `s`: F32 on Metal, the only dtype it
  ||| runs, and F64 on the CPU.
  public export
  F : Type
  F = case s of
    MGpu => F32
    MCpu => F64
