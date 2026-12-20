||| Simple tokenized text-classification dataset loader for HF
||| datasets pre-processed by `scripts/hf-download-dataset.sh`.
|||
||| File format (TAB-separated, one example per line):
|||
|||   <label>\t<comma-separated token ids>
|||
||| Choosing TSV over JSONL / parquet keeps the Idris parser to a
||| single `Data.String.split` chain — no JSON dependency. The
||| downloader script bakes the tokenization step in (so the Idris
||| side reads integer IDs directly), matching what
||| `transformers.AutoTokenizer.encode(...)` would produce at runtime
||| without paying the ~1s/call subprocess startup of `Transformers/Tokenizer.idr`.
||| For datasets that ship multiple text fields (e.g. NLI premise +
||| hypothesis), extend the downloader to concatenate before tokenizing
||| — this module stays single-text on the Idris side.
module Transformers.Dataset

import Data.List
import Data.List1
import Data.String
import Data.Vect
import System.File

%default total

----------------------------------------------------------------------
-- Record + parsing
----------------------------------------------------------------------

||| One tokenized text-classification example: a variable-length list
||| of token IDs and an integer label. The downloader has already
||| inserted any special tokens ([CLS] / [SEP] for BERT-family) so
||| consumers don't need a tokenizer at training time.
public export
record TokenizedExample where
  constructor MkTokenizedExample
  tokenIds : List Nat
  label    : Nat

||| Why a dataset could not be loaded. Line numbers are 1-based and
||| count every line of the file, empty ones included.
public export
data DatasetError
  = ReadFailed String FileError
  | MissingTab Nat String
  | BadLabel Nat String
  | BadTokenList Nat String

export
Show DatasetError where
  show (ReadFailed path err) =
    "cannot read " ++ path ++ ": " ++ show err
  show (MissingTab n line) =
    "line " ++ show n ++ ": no tab between label and token ids: " ++ show line
  show (BadLabel n label) =
    "line " ++ show n ++ ": label is not a non-negative integer: " ++ show label
  show (BadTokenList n ids) =
    "line " ++ show n ++ ": token ids are not a comma-separated list of naturals: " ++ show ids

parseNat : String -> Maybe Nat
parseNat str =
  case parseInteger {a=Integer} (trim str) of
    Nothing => Nothing
    Just n  => if n < 0 then Nothing else Just (cast n)

-- Parse a comma-separated token-id string. Empty input → []. Any
-- non-Nat chunk fails the whole parse (returns Nothing).
parseIdList : String -> Maybe (List Nat)
parseIdList s =
  case trim s of
    ""   => Just []
    body => traverse parseNat (forget (split (== ',') body))

-- Parse a single TSV line, tagging each failure with its line number.
parseLine : (lineNumber : Nat) -> String -> Either DatasetError TokenizedExample
parseLine lineNumber line =
  case break (== '\t') (unpack line) of
    (_, [])                    => Left (MissingTab lineNumber line)
    (labelChars, _ :: idChars) =>
      let labelStr = pack labelChars
          idsStr   = pack idChars
      in case parseNat labelStr of
           Nothing  => Left (BadLabel lineNumber labelStr)
           Just lbl => case parseIdList idsStr of
             Nothing  => Left (BadTokenList lineNumber idsStr)
             Just ids => Right (MkTokenizedExample ids lbl)

parseLines : Nat -> List String -> Either DatasetError (List TokenizedExample)
parseLines _ []        = Right []
parseLines n (l :: ls) =
  if null (trim l)
    then parseLines (S n) ls
    else do
      ex <- parseLine n l
      rest <- parseLines (S n) ls
      pure (ex :: rest)

||| Load a tokenized TSV file emitted by `hf-download-dataset.sh`.
||| Fails with the first malformed line, or with the read error;
||| empty lines are skipped.
export
-- Not total: base's `readFile` reads until end of file under `forever` fuel.
covering
loadHfDataset : (tsvPath : String) -> IO (Either DatasetError (List TokenizedExample))
loadHfDataset path = do
  res <- readFile path
  pure $ case res of
    Left err       => Left (ReadFailed path err)
    Right contents => parseLines 1 (lines contents)

----------------------------------------------------------------------
-- Padding / truncation
----------------------------------------------------------------------

-- Pad/truncate a List Nat to exactly `seqLen` entries. Pads at the
-- end with `padId`; truncates from the start? No — preserve [CLS]
-- at position 0 by truncating from the end. The mask follows the
-- same alignment (1.0 for real positions, 0.0 for padding).
takePadEnd : (seqLen : Nat) -> (padId : Nat) -> List Nat
          -> (Vect seqLen Nat, Vect seqLen Double)
takePadEnd Z      _    _  = ([], [])
takePadEnd (S k)  pid  [] =
  let (rest, restMask) = takePadEnd k pid []
  in (pid :: rest, 0.0 :: restMask)
takePadEnd (S k)  pid  (x :: xs) =
  let (rest, restMask) = takePadEnd k pid xs
  in (x :: rest, 1.0 :: restMask)

||| Pad/truncate a single example to exactly `seqLen` tokens. Returns
||| `(ids, mask, label)`:
|||   - `ids`: Vect seqLen Nat (padded with `padId`)
|||   - `mask`: Vect seqLen Double — `1.0` at real positions, `0.0`
|||     at padding (HF's standard convention)
|||   - `label`: Nat (unchanged)
|||
||| For sequences longer than `seqLen`, truncation drops the tail —
||| BERT's [CLS] at position 0 is preserved. Special-token alignment
||| is the downloader's responsibility.
export
padToSeqLen : (seqLen : Nat) -> (padId : Nat)
           -> TokenizedExample
           -> (Vect seqLen Nat, Vect seqLen Double, Nat)
padToSeqLen seqLen padId ex =
  let (ids, mask) = takePadEnd seqLen padId ex.tokenIds
  in (ids, mask, ex.label)

----------------------------------------------------------------------
-- Batching utilities
----------------------------------------------------------------------

||| Build a 2D attention-mask `[seqLen, seqLen]` from a 1D position
||| mask `[seqLen]` (HF convention: 1.0 = real, 0.0 = padding).
|||
||| Output entries `>= 0.5` are interpreted by `hfBertForward` as
||| "mask out" — so the 2D matrix should be 1.0 wherever the column
||| `j` is padding, and 0.0 elsewhere. The row index `i` doesn't
||| matter (every query sees the same padding-mask).
|||
||| Returns the row-major flat `Vect (seqLen * seqLen) Double` —
||| compatible with `tparam2d` / `bulkToTensor2d`-style consumers.
export
toAttentionMask2d : {seqLen : Nat} -> Vect seqLen Double
                 -> Vect (seqLen * seqLen) Double
toAttentionMask2d {seqLen} posMask =
  -- For row i, column j: 1.0 if posMask[j] < 0.5 (= padding), else 0.0.
  flatten (replicate seqLen invertedPosMask)
  where
    -- The inverted 1D mask, used as every row of the 2D mask matrix.
    invertedPosMask : Vect seqLen Double
    invertedPosMask = map (\v => if v < 0.5 then 1.0 else 0.0) posMask

    flatten : Vect m (Vect n a) -> Vect (m * n) a
    flatten []        = []
    flatten (r :: rs) = r ++ flatten rs
