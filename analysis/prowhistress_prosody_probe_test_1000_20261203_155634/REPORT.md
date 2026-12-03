# ProWhiStress acoustic representation probing

- Dataset: `/home/jenil/lma/sal/datasets/TinyStress-15K`
- Dataset split: `test`
- Sampled utterances: 1000
- Successfully processed utterances: 1000
- Windows extracted: 11255
- Skipped utterances: 0
- ProWhiStress checkpoint: `/home/jenil/lma/sal/checkpoints/prowhistress_runs/prowhistress/seed_42/tinyStress_train/best_model`
- StressEncoder input hidden-state index: 9
- Window length / hop: 300 ms / 300 ms
- Probe split: utterance-grouped, train fraction 0.75, test fraction 0.25

## Research question
Are pitch and RMS-energy cues more linearly recoverable from the trained ProWhiStress StressEncoder output than from the Whisper encoder hidden states that feed it?

## Results
                   representation        target  n_train_windows  n_test_windows  n_train_utterances  n_test_utterances  best_ridge_alpha  test_R2  test_MAE  test_RMSE  test_Pearson_r
          Whisper_encoder_layer_3       log2_F0             7493            2390                 750                250             100.0 0.952057  0.067548   0.091517        0.975752
          Whisper_encoder_layer_3 RMS_energy_dB             8540            2715                 750                250              10.0 0.987424  1.567593   2.599090        0.993762
          Whisper_encoder_layer_6       log2_F0             7493            2390                 750                250             100.0 0.939448  0.078520   0.102850        0.969514
          Whisper_encoder_layer_6 RMS_energy_dB             8540            2715                 750                250              10.0 0.985218  1.761369   2.817906        0.992647
          Whisper_encoder_layer_9       log2_F0             7493            2390                 750                250               0.1 0.898264  0.103022   0.133315        0.948127
          Whisper_encoder_layer_9 RMS_energy_dB             8540            2715                 750                250               1.0 0.981682  2.095234   3.136860        0.990922
         Whisper_encoder_layer_12       log2_F0             7493            2390                 750                250             100.0 0.821909  0.139122   0.176385        0.906864
         Whisper_encoder_layer_12 RMS_energy_dB             8540            2715                 750                250              10.0 0.977862  2.371966   3.448443        0.988997
ProWhiStress_StressEncoder_output       log2_F0             7493            2390                 750                250               1.0 0.901296  0.100875   0.131313        0.949452
ProWhiStress_StressEncoder_output RMS_energy_dB             8540            2715                 750                250               1.0 0.982002  2.088450   3.109288        0.991053

## Interpretation
- Higher held-out R² indicates that the target is more linearly recoverable from that representation on this sampled corpus.
- Lower MAE/RMSE indicates more accurate prediction in the target units.
- The ProWhiStress StressEncoder is not guaranteed to win: it is trained for sentence-stress discrimination, not direct pitch or energy reconstruction.
- This is a post-hoc representation probe, not a new stress-classification result and not evidence of causal use of pitch/energy.
- Pitch target is log2(F0) in voiced frames; energy target is RMS-derived dB.
- Duration is not probed here. WHiSTRESS (Yosha et al., Interspeech 2025) analyzed duration using decoder representations and forced-aligned word durations; TinyStress word-start timestamps alone only provide an onset-interval proxy.
- The sampled held-out test utterances are split into probe-train and probe-test groups. The encoder/classifier weights remain frozen. Report this as a diagnostic probing split, not as the benchmark test score.

## Literature motivation
Yosha, I., Shteyman, D., & Adi, Y. (2025). WHiSTRESS: Enriching Transcriptions with Sentence Stress Detection. Interspeech 2025. Their model analysis probes Whisper representations for pitch, energy and duration; pitch/energy are studied from encoder representations and duration from decoder representations with forced alignment.
Gu, H., Tao, L., Jiang, F., Wang, Y., Qu, J., & Yang, Z. (2026). ProWhistress: An Enhanced Dual-Stream Transcription Architecture for Prosody-Aware Sentence Stress Detection. Interspeech 2026. ProWhiStress introduces an explicit acoustic StressEncoder branch operating on an intermediate Whisper encoder layer.

## Files
- `probe_metrics.csv`: primary results table.
- `probe_predictions.csv`: held-out predictions for each representation and target.
- `extracted_utterances.csv`: extraction audit.
- `figures/`: R² comparison plots.
- `run_metadata.json`: exact run configuration.
