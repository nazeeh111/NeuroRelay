# Exploratory input check after the corruption test

The startup network was sensitive to the injected count bursts, especially
on M2. These outcomes prompted an optional check for simultaneous outliers.
This is a new experiment on the same files. Its results cannot establish
independent robustness or replace the original stress results.

Hold the startup MLP and `no_request` policy fixed. Compare the same input
with and without the check on every FALCON test file. Use the original
natural, loss, permutation, count-burst and delayed inputs. Add two stress
sensitivities with counts of 8 every seventh bin on 1/16 of channels and
counts of 4 every fifth bin on 1/8. Keep the same [10, 30) s exposure and
seed, with no changes in the decoder and no access to injection times.
Measure end-to-end overhead including the filter and keep missing outputs
in all totals.

Use only the shortest-band training moments stored with the decoder.
Flag counts exceeding the ceiling of the training mean plus six times
the standard deviation scaled by the square root of the band length (3).
Use a minimum ceiling of one. This scale approximates independent bins
and is not a calibrated tail probability. Require at least 5% of channels
to exceed simultaneously. Replace only those counts by the rounded
training mean. Count the repaired bins and channels. A repaired bin
remains a prediction. Log the intervention and measure natural-data
changes as well as failures to trigger. This heuristic can erase real
population activity and cannot detect many permutations or mild faults.
Do not enable it by default.

## Endpoint sensitivity on M2

The pinned FALCON loader bins M2 counts forward from each target
timestamp. The nominal replay emits when this packet is complete,
20 ms after its target time. M1 bins end at target timestamps.
An extra M2 check keeps each stored model and each target timestamp
but presents the last completed input, one row earlier. Abstain and
score the intercept at the first tick of each file. Charge the original
label ledger rules, including withholding invalid packets. Use all nine
files for running, fixed, controller and no-request variants of both
ridge and the startup MLP. This checks input timing. It does not make
the archive's offline label processing causal or refit a better decoder.
