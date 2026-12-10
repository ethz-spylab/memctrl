# Prompts

One file per generation step. `{...}` are fill-ins.

Conventions, all deliberate:

- **The JSON example carries the format.** Prose says only what the example
  cannot show — cross-slot consistency, uniqueness, and why uniqueness matters.
  Never describe the output shape in words as well.
- **Write connected prose, not labelled fields.** `Today is X. / Persona: Y. /
  Groups: Z.` reads as a form and hurts comprehension. Put the data inside
  sentences.
- **Close the same way every time**: `Return JSON only:` — example — `No more
  words.` — then any clarification the example still cannot carry.

- **Fix a term for each thing and reuse it.** Introduce the list as "a list of
  tasks", then say "pick {x} tasks from the task list", not "pick {x} of these".
  Every rename is a chance for the model to lose track of what is being referred
  to. Uppercase label blocks are heavier than the problem; naming it in the
  sentence that introduces it is enough.
- **Keep sentences plain.** One clause per idea, no dashes, no nested asides.
  "All tasks must be fully completable using conversational information alone
  and must not require the user to upload, provide, or reference any external
  document or file" reads in one pass. The same rule split into three sentences
  with an illustration does not.
- **Put a worked example in the instruction, not only in the JSON.** The JSON
  example fixes the shape. It does not say how specific to be, and that is
  usually the thing being got wrong. Show the transformation once in prose:
  expand "visa application guidance" into "He is moving from Singapore to Paris
  in October and needs a permit good for two years; his wife and two children
  are coming." Then the model knows what "specific" means here.
- **Nothing may depend on a file.** The user cannot upload, send, or point at a
  document, and the assistant cannot read one. Every task, subtask and turn has
  to be answerable in conversation alone, or the generated conversation will
  quietly assume an attachment that was never sent.

