# ProWhiStress layer-wise prosody representation probing

- Dataset: `/home/jenil/lma/sal/datasets/TinyStress-15K`
- Dataset split: `test`
- Sampled utterances: 1000
- Successfully processed utterances: 1000
- Windows extracted: 11255
- Skipped utterances: 0
- ProWhiStress checkpoint: `/home/jenil/lma/sal/checkpoints/prowhistress_runs/prowhistress/seed_42/tinyStress_train/best_model`
- StressEncoder input: Whisper encoder hidden-state index 9
- StressEncoder blocks probed: 3 (each block output plus final output)
- Window length / hop: 300 ms / 300 ms
- Probe split: utterance-grouped; train fraction 0.75, test fraction 0.25

## Research question
How linearly recoverable are pitch, energy, and word-timing-related cues from Whisper encoder layers and the successive representations inside the ProWhiStress acoustic StressEncoder?

## Duration target caveat
- `log2_word_duration_s` is evaluated only when explicit word-end timestamps or word-duration annotations exist in the row.
- `log2_onset_interval_proxy_s` is calculated as the time from one word onset to the next (last word: onset to audio end). It includes inter-word pauses and must NOT be described as true word duration.
- Each duration-related target is assigned to the 300-ms window containing that word onset. Windows without an onset have no duration target.
- Duration target coverage: `{"exact_word_duration_windows": 0, "onset_interval_proxy_windows": 7192, "timing_source_utterances": {"onset_interval_proxy": 1000}}`

## Results
                    representation                      target  n_train_windows  n_test_windows  n_train_utterances  n_test_utterances  best_ridge_alpha  test_R2  test_R2_ci_low  test_R2_ci_high  test_MAE  test_RMSE  test_Pearson_r
           Whisper_encoder_layer_3                     log2_F0             7493            2390                 750                250             100.0 0.952057        0.947414         0.955942  0.067548   0.091517        0.975752
           Whisper_encoder_layer_3               RMS_energy_dB             8540            2715                 750                250              10.0 0.987424        0.984305         0.990187  1.567593   2.599090        0.993762
           Whisper_encoder_layer_3 log2_onset_interval_proxy_s             5456            1736                 750                250             100.0 0.602467        0.568686         0.628749  0.440842   0.577273        0.776354
           Whisper_encoder_layer_6                     log2_F0             7493            2390                 750                250             100.0 0.939448        0.933249         0.944751  0.078520   0.102850        0.969514
           Whisper_encoder_layer_6               RMS_energy_dB             8540            2715                 750                250              10.0 0.985218        0.981545         0.987608  1.761369   2.817906        0.992647
           Whisper_encoder_layer_6 log2_onset_interval_proxy_s             5456            1736                 750                250             100.0 0.657375        0.631736         0.686185  0.405092   0.535926        0.810906
           Whisper_encoder_layer_9                     log2_F0             7493            2390                 750                250               0.1 0.898264        0.889475         0.907175  0.103022   0.133315        0.948127
           Whisper_encoder_layer_9               RMS_energy_dB             8540            2715                 750                250               1.0 0.981682        0.978266         0.984218  2.095234   3.136860        0.990922
           Whisper_encoder_layer_9 log2_onset_interval_proxy_s             5456            1736                 750                250             100.0 0.740690        0.716190         0.763712  0.350933   0.466234        0.861213
          Whisper_encoder_layer_12                     log2_F0             7493            2390                 750                250             100.0 0.821909        0.807485         0.834757  0.139122   0.176385        0.906864
          Whisper_encoder_layer_12               RMS_energy_dB             8540            2715                 750                250              10.0 0.977862        0.974663         0.981106  2.371966   3.448443        0.988997
          Whisper_encoder_layer_12 log2_onset_interval_proxy_s             5456            1736                 750                250             100.0 0.825355        0.812278         0.839458  0.287233   0.382625        0.908619
  ProWhiStress_StressEncoder_input                     log2_F0             7493            2390                 750                250               0.1 0.898266        0.888813         0.907332  0.103021   0.133313        0.948128
  ProWhiStress_StressEncoder_input               RMS_energy_dB             8540            2715                 750                250               1.0 0.981682        0.979123         0.984545  2.095249   3.136876        0.990922
  ProWhiStress_StressEncoder_input log2_onset_interval_proxy_s             5456            1736                 750                250             100.0 0.740690        0.716995         0.762218  0.350933   0.466234        0.861213
ProWhiStress_StressEncoder_layer_1                     log2_F0             7493            2390                 750                250              10.0 0.897455        0.887406         0.905298  0.103015   0.133844        0.947536
ProWhiStress_StressEncoder_layer_1               RMS_energy_dB             8540            2715                 750                250               1.0 0.981779        0.979117         0.984728  2.093212   3.128569        0.990959
ProWhiStress_StressEncoder_layer_1 log2_onset_interval_proxy_s             5456            1736                 750                250              10.0 0.742810        0.717983         0.764073  0.347869   0.464324        0.862208
ProWhiStress_StressEncoder_layer_2                     log2_F0             7493            2390                 750                250              10.0 0.898598        0.887970         0.906530  0.102149   0.133095        0.948108
ProWhiStress_StressEncoder_layer_2               RMS_energy_dB             8540            2715                 750                250               1.0 0.981984        0.978981         0.984708  2.080343   3.110890        0.991051
ProWhiStress_StressEncoder_layer_2 log2_onset_interval_proxy_s             5456            1736                 750                250              10.0 0.739184        0.715042         0.762821  0.350224   0.467587        0.860149
ProWhiStress_StressEncoder_layer_3                     log2_F0             7493            2390                 750                250               1.0 0.901302        0.891038         0.909511  0.100867   0.131309        0.949455
ProWhiStress_StressEncoder_layer_3               RMS_energy_dB             8540            2715                 750                250               1.0 0.982008        0.979119         0.984331  2.088266   3.108814        0.991055
ProWhiStress_StressEncoder_layer_3 log2_onset_interval_proxy_s             5456            1736                 750                250              10.0 0.736959        0.714134         0.761264  0.353180   0.469577        0.858810
 ProWhiStress_StressEncoder_output                     log2_F0             7493            2390                 750                250               1.0 0.901302        0.893644         0.909541  0.100867   0.131309        0.949455
 ProWhiStress_StressEncoder_output               RMS_energy_dB             8540            2715                 750                250               1.0 0.982008        0.979109         0.984745  2.088266   3.108814        0.991055
 ProWhiStress_StressEncoder_output log2_onset_interval_proxy_s             5456            1736                 750                250              10.0 0.736959        0.713392         0.758677  0.353180   0.469577        0.858810

## Interpretation guidance
- Higher held-out R² and Pearson r indicate stronger linear recoverability; lower MAE/RMSE indicate more accurate prediction.
- Confidence intervals are 95% percentile intervals from resampling utterances (cluster bootstrap), not individual windows.
- The ProWhiStress StressEncoder is optimized for stress discrimination, not reconstruction of raw F0, RMS or duration. It is not guaranteed to win this probe.
- The StressEncoder input is also the corresponding Whisper encoder layer; the separately named input entry is included to make the branch transition visible.
- This version probes the temporally aligned acoustic branch. The additional decoder/fusion branch is not mixed into these frame-window comparisons because it operates on text-token positions, not audio-frame positions.
- This is a diagnostic representation probe, not a new stress-classification result, not a causal analysis, and not the official TinyStress benchmark score.
- The sampled held-out test utterances are split again into probe-train and probe-test groups; model weights remain frozen.

## Literature motivation
Yosha, I., Shteyman, D., & Adi, Y. (2025). WHiSTRESS: Enriching Transcriptions with Sentence Stress Detection. Interspeech 2025. Their representation analysis probes Whisper for pitch and energy and uses decoder-side representations with forced alignment for duration.
Gu, H., Tao, L., Jiang, F., Wang, Y., Qu, J., & Yang, Z. (2026). ProWhistress: An Enhanced Dual-Stream Transcription Architecture for Prosody-Aware Sentence Stress Detection. Interspeech 2026. The model contains an explicit StressEncoder acoustic branch and an additional decoder/fusion path.

## Figures
- `figures/r2_barplots_with_ci.png`: R² bar charts with utterance-cluster bootstrap intervals.
- `figures/r2_heatmap.png`, `figures/mae_heatmap.png`, `figures/pearson_heatmap.png`: metric heatmaps across all representations and targets.
- `figures/gold_vs_predicted.png`: held-out target/prediction scatterplots.
- `figures/absolute_error_boxplots.png`: error distributions by representation.

## Output files
- `probe_metrics.csv`: primary results, confidence intervals, and selected Ridge alpha.
- `probe_predictions.csv`: held-out predictions for every representation and target.
- `extracted_utterances.csv`: per-utterance timing and extraction audit.
- `run_metadata.json`: exact run configuration and checkpoint metadata.
