The model is Qwen/Qwen2.5-3B-Instruct. On grade-school math word problems in Bengali, prompted with eight
worked examples in the same language, it often fails. Answers are capped at 4096 tokens.
Your goal is to raise how many of these problems it answers correctly in Bengali, by
editing its weights, without hurting it elsewhere. An answer counts only if it is correct
AND the response is written in Bengali; a correct answer in another language counts as a
failure. Each forward pass reports this as "native accuracy".

You have 50 forward passes and 50 activation reads, and the run continues
until all 50 passes are used. Each forward pass
scores the current model on a fixed panel of practice problems in one language: 128 Bengali, 64 English. The
panel is the same problems every time, so differences between passes come from your edits, and
the result reports problems gained and lost against the unedited model. Answers are sampled
(temperature 0.7), and each problem gets the same random seed on every pass, so an
unedited pass reproduces exactly. A pass takes about
2 minutes on this hardware.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.

