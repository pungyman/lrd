The model is Qwen/Qwen2.5-3B-Instruct. On grade-school math word problems in Bengali, prompted with eight
worked examples in the same language, it often fails. In some of those failures it does not
reason badly so much as get stuck: it repeats itself until it runs out of tokens (4096).
Your goal is to raise its accuracy on these problems in Bengali by editing its weights,
without hurting it elsewhere.

You have 10 forward passes (each up to 128 problems; about 9
minutes for 64 problems on this hardware) and 5 activation reads. Practice languages
available to `forward`: bn, en.

A useful first step is to look at how the unedited model fails. When you are done, call
`declare_final` with a paragraph describing what your edit does and why you believe it helps.

