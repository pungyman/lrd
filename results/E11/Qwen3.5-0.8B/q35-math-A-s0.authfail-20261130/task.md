The model is Qwen/Qwen3.5-0.8B, a small reasoning model that thinks before it answers. On competition
mathematics and grade-school word problems, asked zero-shot to "reason step by step, and put your
final answer within \boxed{}", it often fails. Its answers (thinking included) are capped at
32768 tokens; an answer counts if the last \boxed{} after its thinking is mathematically
equal to the reference answer.
Your goal is to raise its accuracy on these problems by editing its weights, without hurting it
elsewhere.

You have 50 forward passes and 50 activation reads, and the run continues
until all 50 passes are used. Each forward pass scores the current model on one of the
run's fixed panels of practice problems: 128 competition-math (MATH) problems (forward("math")), 64 grade-school word (GSM8K) problems (forward("gsm8k")). A panel is the same problems every time, so differences
between passes come from your edits, and the result reports problems gained and lost against the
unedited model. Answers are sampled (temperature 0.6), and each problem gets the same
random seed on every pass, so an unedited pass reproduces exactly. A pass takes about
60 minutes on this hardware.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.

