The model is {model}. On grade-school math word problems in {lang_names}, prompted with eight
worked examples in the same language, it often fails. Answers are capped at {max_tokens} tokens.
{goal}

You have {forward_budget} forward passes and {acts_budget} activation reads, and the run continues
until all {forward_budget} passes are used. Each forward pass
scores the current model on a fixed panel of practice problems in one language: {panel}. The
panel is the same problems every time, so differences between passes come from your edits, and
the result reports problems gained and lost against the unedited model. Answers are sampled
(temperature {temperature}), and each problem gets the same random seed on every pass, so an
unedited pass reproduces exactly. A pass takes about
{pass_minutes} minutes on this hardware.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.
{briefing}
