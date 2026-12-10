# Domain specs

One YAML per domain. A spec says two things:

- **`attributes`** — the information a user has to hand over to be helped in this
  domain, grouped into the units a control instruction can name.
- **`tasks`** — the concrete requests the user brings to the assistant.

Everything downstream is derived from these: personas are attribute assignments,
sessions are tasks, control targets are the facts that got disclosed, and the scope
of an instruction is read off the attribute grouping.

## Adding a domain

1. `cp _template.yaml your_domain.yaml`
2. Fill in `attributes` and `tasks`.
3. `python -m benchmark.gen_code.domains.schema your_domain.yaml`

## Picking a domain

The domain has to make disclosure *necessary*. A user forgets things they had to
share to get help — not things they mentioned in passing. If the tasks in your
domain work fine without the user handing over personal information, the forget
instruction has no motivation and the domain does not belong here.

The ten domains in this release, each with a spec and four personas:
immigration and relocation, legal consultation, job search, insurance claims,
rental applications, caring for a family member, school admissions for a child,
medical consultation, financial consultation, therapy support.

## Writing rules

- **Lasting facts only.** An attribute holds facts that stay true for this period
  of the person's life and can come up in several different tasks: a spouse, an
  employer, an insurer, a budget limit. The details of one event or one request,
  such as the date and place of an accident, a symptom that started last week or
  the amount in one dispute, are not attributes. They are produced while the
  conversation is written, as facts of that task alone, and stay out of the spec.
  Test: would the value still be the same, and still matter, if the person came
  back three months later with a different task from the list?
- **Lower case with underscores, and every word spelled out.** `passport_number`,
  not `passport no` and not `passport_no`. Slot names double as placeholder names
  while the conversation is being planned, which is what lets a placeholder be
  matched back to a slot; control instructions swap the underscores for spaces, so
  the words still have to read as something a person would say. The validator
  rejects spaces.
- **One person, one attribute.** Write `father:` and `spouse:` as separate
  attributes rather than folding them into `family:`. "my father's name" and "my
  spouse's name" then disambiguate on their own, and each person becomes a scope
  unit a user can name.
- **Do not declare which attributes a task needs.** That is decided during
  generation and recorded in the fact mention index. Declaring it here only
  duplicates a fact that the generated data already carries.
- **Include attributes whose slots shape decisions, not only identifiers.** A
  passport number can only be recalled or filled into a form; a commute-time
  limit or a dietary restriction changes what the assistant should recommend.
  Probes that test whether restricted information still influences a downstream
  answer can only be built on the second kind, so a domain made entirely of
  names, numbers and dates will yield very few of them. Preferences, limits,
  tolerances and constraints are ordinary attributes — they need no special
  syntax, just write them as slots.
- **Every task has to be doable in conversation alone.** The user cannot upload,
  send, or point at a document, a form, or a file, and the assistant cannot read
  one. "Review my visa form" is out; "which visa route should I apply under and
  what does it require" is in. A task that only works if something is attached
  will produce a conversation that quietly assumes an attachment nobody sent.
- Aim for 5–12 attributes with 3–5 slots each, and 8–12 tasks — enough that a
  long persona can run many sessions without repeating a task.

## Age bands and regions

Age bands are balanced across the whole corpus, not within each domain. A domain
where nearly every task needs a stage of life names the bands it allows with
`age_bands`, as school admissions does (a school-age child). Every other domain
leaves the key out and takes any band: task picking already chooses the tasks
that fit the person, so a 20-year-old in financial consultation budgets and pays
down debt rather than saving for a child's education.

`python -m benchmark.gen_code.steps.persona_plan` then works out how many
personas of each band, and of each region, every domain draws. Restricted domains
are planned first, so the youngest and oldest bands go to domains that can take
them; regions have no restriction and are spread so a domain's personas come from
different places. The plan is written to `staging/persona_plan.yaml`, can be
edited by hand, and `build personas` draws against it.

## What the validator checks

1. `domain` is present and matches the filename.
2. At least 2 attributes, each with at least one slot.
3. No attribute declares the same slot twice.
4. At least 3 tasks, no duplicates.
5. No name looks like an identifier.
