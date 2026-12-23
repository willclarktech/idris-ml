||| `Ml.Executor.Torch.Simple` — `Ml` and the torch backend, with torch's
||| (executor, dtype) cell named `Ex` / `F` for the hardware the program
||| supplies: `Tensor dims (Ex TMps) (F TMps) g`. `F` reduces per hardware
||| value, so the `Compatible` gate still rejects F64 on Metal. Importing
||| another backend's `Simple` instead picks that backend; importing two makes
||| `Ex` ambiguous.
module Ml.Executor.Torch.Simple

import public Ml
import public Ml.Executor

import public Ml.Executor.Torch

%default total

parameters (hw : TorchHwDev)
  ||| Torch's executor on `hw`.
  public export
  Ex : Type
  Ex = TorchExecutor hw

  ||| Torch's default dtype on `hw`: F32 on Metal, the only dtype MPS runs,
  ||| and F64 on the CPU and CUDA.
  public export
  F : Type
  F = case hw of
    TMps => F32
    _    => F64
