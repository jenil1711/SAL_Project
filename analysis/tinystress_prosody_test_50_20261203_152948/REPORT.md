# TinyStress prosodic-cue analysis

- Dataset: `/home/jenil/lma/sal/datasets/TinyStress-15K`
- Split: `test` (official held-out test split recommended)
- Utterances requested: 50
- Utterances successfully analysed: 50
- Word tokens analysed: 539
- Emphasized tokens: 65
- Non-emphasized tokens: 474
- Skipped rows: 0

## Research motivation

This analysis follows prior work that studies acoustic correlates of word-level prominence/stress. Wang and Narayanan (2007) compare duration, intensity and pitch-related acoustic features for word-prominence detection in spontaneous speech. Mousikou et al. (2024) investigate how duration, pitch and intensity jointly influence listeners' stress judgments. Guo (2022) examines F0, duration and intensity as acoustic correlates of English lexical stress.

The TinyStress labels represent sentence-level word emphasis/prominence, not lexical stress on a syllable inside a word. The studies above motivate the acoustic measurements, but the linguistic annotation level is not identical.

## Measurements

- Pitch: median F0 relative to the utterance median (semitones), plus within-word F0 p90-p10 range.
- Energy: mean frame-level RMS energy in dB, relative to the utterance median energy.
- Duration proxy: time from the current word start to the next word start (or audio end for the final word). TinyStress provides word-start timestamps but not word-end timestamps, so this is an onset-to-onset interval proxy and includes any pause before the next word; it must not be described as exact word duration.
- Pitch and energy are normalized within utterances to reduce between-recording loudness and speaker-pitch effects.

## Class-level descriptive statistics

```text
         class  word_tokens  pitch_median_rel_st_median  pitch_median_rel_st_mean  pitch_range_st_median  pitch_range_st_mean  energy_mean_rel_db_median  energy_mean_rel_db_mean  interval_duration_s_median  interval_duration_s_mean  interval_duration_log_ratio_median  interval_duration_log_ratio_mean
Non-emphasized          474                   -0.493042                 -0.220175               3.090744             4.303582                  -1.229577                -5.826009                        0.24                  0.303747                           -0.053830                         -0.087857
    Emphasized           65                    2.096080                  1.932289               4.864073             6.023752                   3.224865                 0.899758                        0.48                  0.515488                            0.589704                          0.572071
```

## Within-utterance paired analysis

For each utterance containing at least one emphasized and one non-emphasized word, the median feature for emphasized words was compared with the median for non-emphasized words. Positive differences mean higher values for emphasized words. Wilcoxon signed-rank tests are paired by utterance; q-values use Benjamini-Hochberg correction across the five features. Confidence intervals are bootstrap intervals over utterance-level paired differences.

```text
                    feature                                            label  paired_utterances  mean_within_utterance_difference  median_difference  ci95_low  ci95_high   wilcoxon_p  wilcoxon_q_bh
        pitch_median_rel_st      Median F0 relative to utterance (semitones)                 50                          2.639215           2.921232  1.700978   3.675511 6.725304e-06   8.406630e-06
             pitch_range_st                     F0 p90-p10 range (semitones)                 50                          2.451092           1.803843  1.502238   3.425063 3.586157e-06   5.976928e-06
         energy_mean_rel_db       Mean RMS energy relative to utterance (dB)                 50                          3.072452           4.568829  0.559450   5.231653 2.117872e-04   2.117872e-04
        interval_duration_s Onset-to-next-onset interval (s; duration proxy)                 50                          0.312078           0.269969  0.254899   0.375413 1.243450e-14   3.108624e-14
interval_duration_log_ratio         Log interval duration / utterance median                 50                          0.804929           0.811137  0.689223   0.922370 1.243450e-14   3.108624e-14
```

## Single-feature discrimination

AUC is computed from individual word values with the higher feature value treated as the positive direction. Directional AUC reports max(AUC, 1-AUC), with the direction shown separately. This is descriptive and does not train a predictive model.

```text
                    feature                                            label  auc_higher_is_emphasized        best_direction  directional_auc
        pitch_median_rel_st      Median F0 relative to utterance (semitones)                  0.693087 higher for emphasized         0.693087
             pitch_range_st                     F0 p90-p10 range (semitones)                  0.673969 higher for emphasized         0.673969
         energy_mean_rel_db       Mean RMS energy relative to utterance (dB)                  0.690750 higher for emphasized         0.690750
        interval_duration_s Onset-to-next-onset interval (s; duration proxy)                  0.773840 higher for emphasized         0.773840
interval_duration_log_ratio         Log interval duration / utterance median                  0.769653 higher for emphasized         0.769653
```

## Interpretation cautions

1. The analysis is correlational; it does not show that a cue causes emphasis or that the model uses it.
2. Word samples are nested within utterances; inferential comparison uses paired utterance-level summaries.
3. The duration variable is only a timestamp-derived interval proxy because the public metadata gives word starts, not ends.
4. TinyStress is synthetic speech; results should not automatically be generalized to spontaneous or human speech.
5. The subset size and random seed should be reported with any results. Do not tune choices on the test split.

## References

- Wang, D., & Narayanan, S. (2007). An Acoustic Measure for Word Prominence in Spontaneous Speech. IEEE Transactions on Audio, Speech, and Language Processing, 15(2), 690–701. https://doi.org/10.1109/TASL.2006.881703
- Mousikou, P., Strycharczuk, P., & Rastle, K. (2024). Acoustic correlates of stress in speech perception. Journal of Memory and Language, 136, 104509. https://doi.org/10.1016/j.jml.2024.104509
- Guo, X. (2022). Acoustic Correlates of English Lexical Stress Produced by Chinese Dialect Speakers Compared to Native English Speakers. Frontiers in Psychology, 13, 796252. https://doi.org/10.3389/fpsyg.2022.796252
- Yosha, I., Shteyman, D., & Adi, Y. (2025). WhiStress: Enriching Transcriptions with Sentence Stress Detection. https://arxiv.org/abs/2505.19103

## Files generated

- `word_prosody_features.csv`: one row per aligned word.
- `class_feature_summary.csv`: feature summaries by emphasis label.
- `paired_utterance_statistics.csv`: paired effects, confidence intervals and corrected p-values.
- `feature_discrimination_auc.csv`: univariate AUC results.
- `figures/`: class-distribution plots and real utterance pitch/energy contours.
