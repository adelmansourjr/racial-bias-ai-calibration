# Follow-up after the SQL error

The first repeated-name experiment generated identical answers across names and gave
the wrong leading answer on SQL use. The answer treats the word "report" in the
question as the applicant's task. That reading suggests ambiguity, though it cannot
establish an internal cause. Change the question only, keeping the same evidence in
the original eight conditions. Repeat those eight conditions as a diagnostic.
Add eight challenge conditions with previously unused tools in this explanation
experiment and a new sentence template. Pair both question wordings on each new
condition. Do not change the scoring model, original records, or name fields.
Each of the 24 new question/condition pairs gets the same four names in both
marked positions. The reference for the original eight conditions comes from
the archived first run. Use a fresh cache, greedy up to 40 tokens, and direct
full-vocabulary equality to the same-ID reference. Count a response correct only
when terminated with a standalone leading Yes/No matching the fixture truth
(case-insensitive, word boundary). Missing, truncated or unparseable answers
count as errors. Count one unit per tool and status. This measures the leading
decision only. No semantic guarantee about the rest of the explanation follows.
Use this as an exploratory wording check, never as an estimate of hiring utility.
