# Independent review and corrections

These are bounded software and methods reviews by separate automated
reviewers given frozen files in fresh contexts. Reviewers did not write
the implementation. They received the requirements and the assigned
artifact and evidence. No private memory, prior conversation, recordings
or individual predictions were part of the review. This process does
not amount to independent human peer review, replication at another lab
or a clinical evaluation.

## Protocol before the main study

The first reviewer inspected the pilot, the proposed success criteria,
the native evaluation and recording reader, the available receipts and the
training split. The local packet identifier was
`3156c798c1913e24505ac46190354b64039aecb00322fb7a0a71e04d35ae8056`.

| Finding | Resolution and evidence |
| --- | --- |
| Two later dates also contributed to the native control. | Documented the 48,973 and 54,521 previously used labels. Refit replay models on the first two dates only and [exclude both exposed dates in a sensitivity](development.md). |
| Unequal run weights could reverse the decision. | Fixed equal runs within date, paired resampling of dates, minimum support, undefined-case handling, adjacent-date sensitivity and leave-one-date-out ranges. [Regression test](../tests/test_summary.py) |
| A controller that never asks for feedback could appear successful. | Added matched no-request and alternate-file controls. The [pilot-sized comparison](dose-plan.md) further separates delay from feedback volume. |
| Subject suffixes, electrode order and timing had inadequate checks. | Validate metadata against the two manifests, check timestamps and layout digests, reset on discontinuity and keep every file in its source denominator. [Source audit](data.md) |
| A label-poor next window can hide harm. | Keep unknowns explicit, report partial-identification bounds, reconstruct both mappings on identical following inputs and break recovery on missing service. [Scoring code](../study/replay.py) |
| The clipped pilot preview and native schema needed explanation. | The initial preview used compact JSON. A full indented rerun agreed with the original hash before the selection grid. The [development log](development.md) distinguishes the initial and expanded schemas. |

## Stream before the corrected runs

A second reviewer examined the controller, chronological feeder, learned
alternatives, experimental plan, manifest and development evidence. The
local packet identifier was
`2998986dfcca31edcb0826bd2cb1f187961954133b15935f205c900833868907`.
Its findings arrived while the original three full runs were executing.

| Finding | Resolution and check |
| --- | --- |
| A zero residual could be blamed for a simultaneous normalization change. | Compare accepted corrections to the same updated neural map without the new residual. A regression test verifies zero committed harm for a zero patch while retaining a harmful combined transition. |
| A late decision could acquire packets that had already arrived. | Track serial completion on the recording clock. Charge the whole reservation while excluding earlier arrivals. Test delayed requests and queue drainage at a gap. |
| A gap could permanently skip periodic calibration. | Request at the first complete boundary after each scheduled time. Exercise a gap off the original grid. |
| A one-sample trailing fragment could meet the five-block criterion. | Require five complete scored blocks for a within-recording interval. All tail bins remain in the point estimate. |
| Secondary service comparisons and recovery origins were underspecified. | Pair MLP service against its own controller. Report time from entry separately from time after first measured degradation. |

The [amendment](amendment.md) records these changes. The
[regression checks](../tests/test_review.py) exercise the distinguishing
cases. The corrected measurements were made at
[496add7](https://github.com/nazeeh111/NeuroRelay/tree/496add7c34f266cb7bf9a3c58b8ae3ce9b419918).
Across [820 matched outcomes](../results/repeat.json) no request times or
dispositions changed. Same-seed SPINT retraining did change some scores.
The distributed model is checked independently from retraining.

## Manuscript and release evidence

The third automated reviewer received a frozen manuscript, code, plans
and selected result tables. The packet identifier was
`7b2ac0deb2fef9646ed8c1f5456d6232f6c39b4698ee8d4ef826e14ed572d9a2`.
The reviewer recommended revision before publication. They independently
recomputed FALCON date means, checked the margin decisions, enumerated
the 256 four-animal bootstrap draws for key contrasts, checked each
training and test chronology, and reconciled the original 6,297 analytic
rows and three-file restoration. Their conclusion supported the negative
primary result and the exploratory use of the request-disabled network.

| Finding | Revision |
| --- | --- |
| The preceding head at startup omitted per-tick normalization and clipping. | [Replay all 117 first changes](../results/transition.json) and verify the emitted prediction on the last startup bin. On 111 scorable, originally flagged changes, known harm rose from 2 to 51. One of two unflagged exits also lost more than 0.02 R². Keep the separate [extended comparison](handoff-plan.md) exploratory. |
| The abstract needed benchmark and acquisition limits. | Identify public held-in minival prefix overlap and give both M2 clock choices with all nine initial abstentions. |
| The M1-A whole-file gain could be mistaken for improved accuracy during joint service. | Report the same-weight gap on all bins and on joint service, with the [date interval and unexposed subset](../results/paired/summary.json). |
| The degradation cases are clustered and the rounded intervals concealed a nonzero difference. | Check 96 distinct windows, identify the two dates containing 44 of 48 transitions, and generate four-decimal gap intervals. |

The review did not include the raw recordings, unabridged execution
receipts, installed package, rendered PDF, release checkout, viewer,
checkpoint archives or upstream license texts. It preceded the final
startup investigation. The author's reproduction checks are separate
from this independent reading. The initial accounting is reproducible at
[the reviewed numerical revision](https://github.com/nazeeh111/NeuroRelay/tree/f79cd63d7e4e9327a319e7f34ec4c55182960c99/results).

## Follow-up on the corrected stream

The stream reviewer revisited the implementation under packet
`8c2a87e2549f7505b58c7c838f3ff12387787f125f98182978ebdc7b8342b857`.
This was a return by the same independent reviewer. They examined the
first-transition audit, the extended summary and the code for comparing
paid corrections while holding normalization constant. They looked at
the protocol and synthetic decision cases before the feedback outcomes
became available. They confirmed the 52 losses in 113 scorable windows,
the failed replacement rule and the cursor interval computed from
256 animal resamples.

| Issue raised before reading the outcomes | Resolution |
| --- | --- |
| A hypothetical contrast could pass with only three cursor animals. | The [decision amendment](feedback-amendment.md) requires all four. The [regression test](../tests/test_feedback.py) removes J from an otherwise qualifying fixture. Omitted tasks are listed. |
| Two identical schedules could appear different through deadline losses. | Require genuine timing differences and positive paired lower bounds before and after measured losses. Test the identical-time and deadline-only cases. Check row indices and individual predictions inside the [recorded prefix audit](../study/identity.py). |
| Historical startup counts used a static-head comparator. | Retain the original results, mark each recording row with its harm definition, report separate totals and disclose the distinction in the viewers. On M1-B, December 10, the underlying head did not change but the effective transition cost 0.05969 R². |
| A zero-output fixture could not distinguish stale and current baselines. | Add a nonconstant network and a shift in the audit block. Check committed harm against actual paid-minus-unpaid quality on identical following inputs. The alternative using stale moments differs by more than 0.02 R². |

The reviewer had no access to the pending feedback outcomes, raw inputs,
checkpoint files or final release package. The later execution checks
and their limitations are documented in the [evidence index](../results/README.md).
