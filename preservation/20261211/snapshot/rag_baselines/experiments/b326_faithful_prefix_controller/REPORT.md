# Faithful visual-prefix controller: development result

All18 root-reader parity controls passed; all1104 feature records and cached answer labels are complete. No checkpoint passed the unchanged cross-model retention criteria. This policy is not promoted.

| Model | Root counts | Original SCOPE counts | Eligible controller |
|---|---|---|---|
| q3 | [43, 56, 66] | [47, 58, 83] | None |
| q35 | [49, 61, 65] | [47, 56, 81] | None |
| gemma4_e4b | [30, 47, 40] | [38, 66, 69] | None |

The root-only forecaster trades away completeness on Qwen. Gemma does not reach the fixed fusion strict floor. Conservative source replay was charged in the development work proxy, but no actual serving-cost win is claimed. No fresh confirmation was consumed.

The prior B324 controller remains the closest development result; next test changes its learning objective to direct full-feedback policy learning, keeping its candidates, source features, costs and retention floors.
