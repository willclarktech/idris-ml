---
default: minor
---

# idris-ml converts a safetensors checkpoint to F32 in flat memory

`libidrisml` exports `safetensors_convert_f32`, and `make safetensors-to-f32 SAFETENSORS_IN=<file> SAFETENSORS_OUT=<file>` runs it: every F64, F32, BF16 and F16 tensor is written as F32 (BF16 and F16 exactly), other dtypes are copied, names, shapes and order are kept, and every tensor starts at a multiple of 4 bytes. Tensors stream through a fixed 12 MiB buffer, so a 512 MB tensor converts with a 15 MB peak. The existing load and save paths are unchanged.
