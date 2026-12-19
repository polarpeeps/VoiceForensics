# Voice Forensics: Speech Deepfake Detection

Detects whether a voice clip is real human speech or AI-generated (text-to-speech or voice conversion), using a self-supervised speech model (WavLM) with a trained classification head.

Trained on ASVspoof 2019 Logical Access and evaluated on **13 spoofing attacks the model never saw during training**.

## Results

Test set: ASVspoof 2019 LA evaluation split (attacks A07–A19, all unseen in training). Metric: Equal Error Rate (EER), lower is better.

| Model | Test EER |
|---|---|
| LFCC + CNN (baseline) | 17.98% |
| WavLM Base+ (frozen) + attentive pooling | 6.87% |
| **WavLM Base+, top 4 layers fine-tuned** | **5.93%** |

WavLM cut the error by **67%** compared with the hand-crafted baseline.

### Per-attack EER

| Attack | LFCC + CNN | WavLM frozen | WavLM fine-tuned |
|---|---|---|---|
| A07 | 0.40% | 6.25% | 4.66% |
| A08 | 0.03% | 1.70% | 1.12% |
| A09 | 0.00% | 0.17% | 0.10% |
| A10 | 26.63% | 24.14% | 22.89% |
| A11 | 0.61% | 2.31% | 2.18% |
| A12 | 50.26% | 3.86% | 2.37% |
| A13 | 45.78% | 0.07% | 0.01% |
| A14 | 5.53% | 4.07% | 2.72% |
| A15 | 11.01% | 9.82% | 7.25% |
| A16 | 1.08% | 1.03% | 0.91% |
| A17 | 13.82% | 0.78% | 0.61% |
| A18 | 19.62% | 3.52% | 2.73% |
| A19 | 1.48% | 0.90% | 0.73% |

The baseline memorised the six training attacks (0.49% EER on the dev set) but failed on new generators: A12 at 50% is chance level. WavLM's pre-trained representations brought A12 down to 2.4% and A13 to 0.01%.

## Approach

### Data and preprocessing
- **Dataset:** ASVspoof 2019 LA, 16 kHz English speech (VCTK speakers). Train: 25,380 clips (attacks A01–A06). Dev: 24,844 clips (same attacks). Test: 71,237 clips (attacks A07–A19).
- **Class imbalance:** about 1 real clip to 9 fake. Training uses a balanced sampler (50/50 batches), and evaluation uses EER rather than accuracy.
- **Silence shortcut removed:** in ASVspoof 2019, real clips carry noticeably longer leading silence than fakes, so a model can score well by timing the silence alone. Every clip has leading and trailing silence trimmed (40 dB threshold) before training and testing.
- **Fixed 4-second input:** random 4 s crops during training. Shorter clips are filled by repeating the audio, never by zero-padding, which would reintroduce silence.

### Models
1. **Baseline: LFCC + CNN.** 60 linear-frequency cepstral coefficients plus deltas and delta-deltas, followed by a 4-block CNN. LFCC keeps high-frequency detail, where vocoder artefacts appear.
2. **WavLM Base+ (Microsoft, pre-trained on 94k hours of speech).** Takes the raw waveform. On top of it:
   - a learned weighted sum over all 13 hidden layers (lower layers carry acoustic detail, higher layers phonetic content)
   - attentive statistics pooling (weighted mean and standard deviation over frames)
   - a 2-layer classifier head
3. **Training stages:**
   - Stage A: encoder frozen, head trained (4 epochs, lr 1e-3)
   - Stage B: top 4 encoder layers unfrozen (4 epochs, lr 2e-5 for the encoder, 2e-4 for the head)
   - fp16 mixed precision on a single T4 GPU

## Repository structure

```
VoiceProcessing.ipynb   # end-to-end notebook: data, baseline, WavLM training, evaluation
src/
  prep.py               # loading, silence trimming, 4 s cropping, balanced sampler
  metrics.py            # EER
  baseline.py           # LFCC + CNN
  wavlm_model.py        # WavLM + layer weighting + attentive pooling + head
  trainer.py            # training loop, scoring, per-attack report
```

## How to run

1. Open `VoiceProcessing.ipynb` in Google Colab with a T4 GPU runtime.
2. Copy `src/` to `MyDrive/voice-forensics/src/` on Google Drive.
3. Run the **Session setup** cell. It mounts Drive and loads ASVspoof 2019 LA from the Hugging Face mirror `Bisher/ASVspoof_2019_LA`, cached on Drive.
4. Run the phases in order. Checkpoints are saved to `MyDrive/voice-forensics/checkpoints/`.

Approximate run times on a T4: baseline about 2 min per epoch; full test-set scoring about 9 min.

## Next steps
- Score-level fusion of the LFCC and WavLM models (they fail on different attacks, e.g. A07)
- Data augmentation (noise, codecs, filtering) to improve unseen-attack generalisation, especially A10
- Telephone-channel robustness (8 kHz, compressed audio) for call screening
- Evaluation on clips from current voice-cloning systems
- Live demo on Hugging Face Spaces

## References
- Wang et al., *ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech*, Computer Speech & Language, 2020
- Chen et al., *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*, IEEE JSTSP, 2022
- Müller et al., *Speech is Silver, Silence is Golden: What do ASVspoof-trained Models Really Learn?*, ASVspoof Workshop, 2021
