||| Tests for torch's device-discovery candidates, `Ml.Executor.Torch.executors`:
||| it lists one `TCuda n` candidate per CUDA device libtorch counts, so a
||| multi-GPU host surfaces every GPU and a host without CUDA lists none.
module Test.Discovery

import Data.List
import Data.String

import Ml.Executor
import Ml.Executor.Torch
import Ml.Tensor
import Test.Harness

----------------------------------------------------------------------
-- Torch CUDA candidates
----------------------------------------------------------------------

isCuda : SomeExecutor -> Bool
isCuda e = isPrefixOf "cuda:" e.deviceLabel

||| The CUDA candidates are exactly `cuda:0` .. `cuda:<k-1>`, in order,
||| for the k devices `cuda_device_count` reports.
cudaCandidatesMatchDeviceCount : TorchLib -> IO Bool
cudaCandidatesMatchDeviceCount torch = do
  k <- primIO prim__cudaDeviceCountTorch
  let labels = map deviceLabel (filter isCuda (Torch.executors torch))
      expected = if k <= 0 then [] else map (\i => "cuda:" ++ show i) [0 .. k - 1]
  check ("torch CUDA candidates " ++ show labels ++ " match " ++ show k ++ " counted devices")
    (labels == expected)

export
tests : TorchLib -> List (IO Bool)
tests torch = [cudaCandidatesMatchDeviceCount torch]
