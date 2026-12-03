# ProWhiStress acoustic representation probing

- Dataset: `/home/jenil/lma/sal/datasets/TinyStress-15K`
- Dataset split: `test`
- Sampled utterances: 50
- Successfully processed utterances: 50
- Windows extracted: 573
- Skipped utterances: 0
- ProWhiStress checkpoint: `/home/jenil/lma/sal/checkpoints/prowhistress_runs/prowhistress/seed_42/tinyStress_train/best_model`
- StressEncoder input hidden-state index: 9
- Window length / hop: 300 ms / 300 ms
- Probe split: utterance-grouped, train fraction 0.75, test fraction 0.25

## Research question
Are pitch and RMS-energy cues more linearly recoverable from the trained ProWhiStress StressEncoder output than from the Whisper encoder hidden states that feed it?

## Results
                   representation        target  n_train_windows  n_test_windows  n_train_utterances  n_test_utterances  best_ridge_alpha  test_R2  test_MAE  test_RMSE  test_Pearson_r
          Whisper_encoder_layer_3       log2_F0              363             140                  37                 13             100.0 0.919329  0.091117   0.120322        0.960968
          Whisper_encoder_layer_3 RMS_energy_dB              410             163                  37                 13             100.0 0.983530  2.431667   3.463153        0.992297
          Whisper_encoder_layer_6       log2_F0              363             140                  37                 13             100.0 0.866829  0.121865   0.154595        0.933276
          Whisper_encoder_layer_6 RMS_energy_dB              410             163                  37                 13             100.0 0.986001  2.402685   3.192845        0.993025
          Whisper_encoder_layer_9       log2_F0              363             140                  37                 13             100.0 0.749211  0.173174   0.212150        0.868550
          Whisper_encoder_layer_9 RMS_energy_dB              410             163                  37                 13             100.0 0.980676  2.970988   3.751267        0.990397
         Whisper_encoder_layer_12       log2_F0              363             140                  37                 13             100.0 0.552380  0.225302   0.283428        0.753841
         Whisper_encoder_layer_12 RMS_energy_dB              410             163                  37                 13             100.0 0.976409  3.211471   4.144742        0.988971
ProWhiStress_StressEncoder_output       log2_F0              363             140                  37                 13              10.0 0.792969  0.155404   0.192756        0.892020
ProWhiStress_StressEncoder_output RMS_energy_dB              410             163                  37                 13              10.0 0.980375  3.025570   3.780346        0.990281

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
