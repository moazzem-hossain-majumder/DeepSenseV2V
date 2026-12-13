# Draft inquiry to the DeepSense-V2V dataset maintainers

Unsent. No response or physical clock correction is assumed.

Subject — Scenario 36 sweep timestamps and GPS interpolation provenance

Dear DeepSense-V2V team,

We are studying five-probe beam selection on Scenarios 36–39. For every one of the 24,799 rows of the Scenario 36 CSV available to us, all four unit1 power filenames are exactly 655 milliseconds earlier than the row timestamp. For example, abs_index 2674 has row time 11-46-31.214536 and power filename time 11-46-30.559536. We do not see this offset in Scenarios 37–39.

1. Does the CSV time incorporate a known correction to the RF logger clock? Which timestamp and offset should represent physical sweep acquisition? Do the timestamps describe a sweep start, midpoint or end?
2. Is there a row-level interpolation indicator or mapping from each released GPS coordinate to its original bracketing fixes? We found decimal precision difficult to interpret for unchanged labels and rounded values.
3. Are raw fix times, receiver delivery times or synchronization records available to support a causal replay? Are there particular release revisions or known corrections we should cite?

We would be grateful for any documentation you can share. We intend to distinguish recorded row prediction from demonstrated real-time forecasting in our report.

Thank you.
