-- Fixture: two foreign-procedure names an `alpha` backend's bindings call,
-- in the same escaped form the generated Idris wrappers use.
%foreign "scheme:(lambda (a0) ((foreign-procedure \"op_alpha\" (int) int) a0))"
prim__opAlpha : Int -> Int

%foreign "scheme:(lambda (a0 a1) ((foreign-procedure \"op_alpha_streamed\" (int int) int) a0 a1))"
prim__opAlphaStreamed : Int -> Int -> Int

%foreign "scheme:(lambda (a0) ((foreign-procedure \"op_beta\" (int) int) a0))"
prim__opBeta : Int -> Int
