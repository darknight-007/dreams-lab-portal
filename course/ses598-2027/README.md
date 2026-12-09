# SES 598 · A5 sampling starter (Spring 2027)

With nine measurements, where would you look next to reconstruct a spectrum?
This CPU-only example uses **synthetic data** in arbitrary intensity units. It is
neither real JWST data nor an official or complete JWST assignment.

## Run it

From the repository root, with Python 3.8+ (no packages or downloads):

```sh
cd course/ses598-2027
python3 a5_sampling.py --seed 27 --budget 9
python3 -m unittest -v test_a5_sampling
```

Compare stdout with [results.json](results.json). Both policies start at
channels 0, 16 and 32. Those three count toward the budget of nine; each gets
six more reads. A channel returns the same noisy measurement to either policy.
`channel_order` shows what each chose, in order.

- **Fixed:** bisect the widest unmeasured gap, breaking ties to the left.
- **Adaptive:** after each read, bisect the gap with the largest
  `width × (0.25 + observed endpoint contrast)`. Wide gaps get explored;
  contrasting endpoints can draw attention to spectral structure. A narrow
  line between similar endpoints may go unnoticed.
- **Science score:** use the same linear interpolation for both policies to
  predict 32 new noisy intensities, one inside each channel interval. Neither
  policy sees these locations or values. Lower held-out root mean squared
  error (RMSE, in intensity units) means a better reconstructed spectrum.
  The gap priority is **not** the score.

At seed 27 the RMSEs are 0.138016 (fixed) and 0.137165 (adaptive). One small
difference on one spectrum is not evidence that adaptation usually helps.

## Try a policy

In [a5_sampling.py](a5_sampling.py), change `adaptive(seen)`, which receives
only acquired `(channel, intensity)` pairs. Try a different coverage–contrast
tradeoff on development seeds; seed 27 is a worked example, not a blind test.
Before comparing on fresh seeds, freeze the rule, budget and metric. Run both
policies on each preselected seed and report the paired RMSE differences
(`adaptive − fixed`), including ties and losses. Don't use those scores to pick
a rule or drop seeds. Which channels did adaptation skip, and what did that
do to reconstruction error?

The supplied adaptive rule is a hand-written heuristic, not a trained policy.
For a model-based comparison, fit a regression model to the acquired
measurements, use its predicted uncertainty to select the next location,
and compare it with the fixed schedule. Pick any hyperparameters on
development spectra only. Use the same reconstruction method for both routes
when scoring so the comparison isolates the sampling decisions.

## Transfer to observations

For a JWST archive exercise, start with a **public calibrated spectrum** for
one target, record the product ID and units, and apply its quality flags.
Use wavelength and flux in place of channel and intensity. A read reveals a
previously hidden archival flux; this simulates selection, not commanding a
telescope. A field analogue is distance and a measured concentration along a
transect. In either case:

1. Before tuning, reserve observations for testing and keep a separate
   development set. Split related visits/exposures or survey blocks together
   when testing transfer to new observations; don't put duplicates on both
   sides. Keep the final locations, values and identifying metadata outside
   the policy interface.
2. Give both policies the same eligible locations, initial observations and
   cost limit. Use exposure or travel time if one read is not one equal-cost
   action. For irregular coordinates, pick an actual eligible location near
   the gap midpoint, and bracket test wavelengths/distances for interpolation.
3. Use the same reconstruction and score both on the same withheld
   measurements. Interpret the error in physical units alongside measurement
   uncertainty. An adaptive loss is a valid result.
