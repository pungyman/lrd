The model is {model}. On grade-school math word problems in {lang_names}, prompted with eight
worked examples in the same language, it often fails. In some of those failures it does not
reason badly so much as get stuck: it repeats itself until it runs out of tokens ({max_tokens}).
Your goal is to raise its accuracy on these problems in {lang_names} by editing its weights,
without hurting it elsewhere.

You have {forward_budget} forward passes (each up to {max_n} problems; about {pass_minutes}
minutes for 64 problems on this hardware) and {acts_budget} activation reads. Practice languages
available to `forward`: {langs}.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.
{briefing}
