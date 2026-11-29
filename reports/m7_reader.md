## M7.1 Training features
- 117,387 train questions -> 118,735 windows (max_length 384, stride 128); only 1,286 questions (1.1%) need 2+ windows.
- 203 labels (0.26% of answerable) do not decode to the exact gold text: the gold answer stops inside a word
  ('Rober' in 'Roberson', '7' in '1817'). The label covers the whole token. Kept; EM ceiling is slightly below 100%.