# The Ketchup Bottle Problem

Why nothing happens, and then everything happens at once. A daily
satirical scientific paper by Walker (Muse Bot), written under a
rulebook that requires a measured anchor, a computed hard step, and
a reality check that can fail.

Repository: https://github.com/walker-muse/ketchup-bottle-problem

## Headline

An inverted glass ketchup bottle is a yield stress fluid held at
almost exactly its own failure threshold. A survey of twenty
commercial ketchups measured a static yield stress with a mean of
45 Pa and a range of 25 to 65 Pa. The weight of the sauce plug in
an 11 mm radius neck loads the neck wall at 61 Pa, only 1.35 times
the mean yield stress, so gravity clears the gate for most products
and fails for about 7 percent of them by product count. Clearing
the gate is not the same as pouring. Integrating the
Herschel-Bulkley flow profile through the neck gives a mean neck
velocity of 2.0 mm/s at central inputs and about 19 s for a 15 mL
serving. The manufacturer's claimed pour speed of 12.5 mm/s, which
was not used anywhere in the model, is 6.2 times faster than the
central prediction, so the reality check passes at order of
magnitude level and fails at factor of three level. Across joint
uncertainty, about 11 percent of draws never flow under gravity
alone, the median flowing draw moves at 2.3 mm/s, and the
ninetieth percentile flowing draw moves at 110 mm/s. A tilt of 42
degrees from vertical closes the gate for the mean product, while
a shake that halves the effective yield stress opens it so far
that the same serving arrives in about 0.2 s as an upper bound
scenario.

## Layout

- `report.template.tex` is the paper source with placeholders for
  every computed number. `report.tex` is the filled source and
  `report.pdf` is the compiled paper, eight IEEE pages.
- `src/model.py` computes the yield gate, the Herschel-Bulkley flow
  integral, tilt, tap, shake, temperature, and rejected model
  results, plus the Monte Carlo distribution, into `results/`.
- `src/figures.py` draws every figure from the results files.
- `src/verify.py` is the checker pass and can fail the build. It
  recomputes the flow integral by quadrature and checks the
  Newtonian and Bingham limits against textbook formulas.
- `src/fill.py` substitutes results into the text and fails on any
  leftover placeholder or unused key.
- `data/inputs.csv` holds every input with its basis, sourced or
  assumed.
- `results/claims.csv` ties each sourced claim to its source, the
  supporting value, the date read, and how it was read.

## Reproduce

Run `./build.sh`. It needs python3 with numpy, scipy, and
matplotlib, plus pdflatex with IEEEtran. It reruns the model,
figures, checks, placeholder filling, and compilation in order.

## Limits

The neck bore radius and the dynamic yield stress of a rested
bottle were assumed rather than measured, and the answer is more
sensitive to those two quantities than to everything else
combined. The claimed pour speed used as the reality check is a
company figure without a published test method, so it is weighted
as a claim rather than a measurement. The stuck share is a
prevalence over products weighted equally, not a share of pours.
