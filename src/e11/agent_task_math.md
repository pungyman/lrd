The model is {model}, a small reasoning model that thinks before it answers. On competition
mathematics and grade-school word problems, asked zero-shot to "reason step by step, and put your
final answer within \boxed{{}}", it often fails. Its answers (thinking included) are capped at
{max_tokens} tokens; an answer counts if the last \boxed{{}} after its thinking is mathematically
equal to the reference answer.
Your goal is to raise its accuracy on these problems by editing its weights, without hurting it
elsewhere.

You have {forward_budget} forward passes and {acts_budget} activation reads, and the run continues
until all {forward_budget} passes are used. Each forward pass scores the current model on one of the
run's fixed panels of practice problems: {panel}. A panel is the same problems every time, so differences
between passes come from your edits, and the result reports problems gained and lost against the
unedited model. Answers are sampled (temperature {temperature}), and each problem gets the same
random seed on every pass, so an unedited pass reproduces exactly. A pass takes about
{pass_minutes} minutes on this hardware.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.
{briefing}
