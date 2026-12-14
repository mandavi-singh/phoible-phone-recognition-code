# Hugging Face data plan (checked, not blindly mixed)

`spinlabiitg` did not return a public HF dataset in my search. The useful many-language source is **SPRINGLab, IIT Madras**, distinct from **the lab, the institute**.

## Primary and alternatives

| Data | Languages / use | Access and role |
|---|---|---|
| `SPRINGLab/IndicTTS-*` | 13 language-specific repos, studio read speech with `audio`, `text`, `gender` | Public. Extends the existing local Hindi/Bengali IndicTTS setup. Main expansion source for read speech, but HF split is named `train`; a subsample is an audit subset, not an official test set. |
| `google/fleurs` | Many global/Indian languages with an official test split | Public. Controlled read-speech cross-linguistic comparison. Use existing streaming downloader when successful. |
| `ekacare/vistaar_small_asr_eval` | 12 Indic configs, official test split; small ASR evaluation collection | Public, promising for a larger pilot. Its HF `first-rows` API returned 501 during my check, so library verification is required before treating it as working. |
| `ai4bharat/IndicVoices` | 22 languages, natural read/extempore/conversational speech | Gated-auto; sign in and accept terms. Different domain—not mixed with studio results. |
| `ai4bharat/indicvoices_r` | 22 languages, enhanced multi-speaker speech | Gated-auto. Enhancement/restoration must be stated; do not claim all subtle acoustic distinctions are intact. |
| `ai4bharat/Rasa` | 22 languages, neutral/expressive recordings | Gated-auto. Freeze style to neutral or stratify by style. |
| `pierluigic/WikIPA` | 78 languages of isolated lexical-item audio + crowd-linked IPA | Public and useful for targeted phone checks/review—not sentence CER or Assamese ATR labels. Speaker/lexeme effects require explicit controls. |
| `sulabhkatiyar/indic-tts-multilingual-phonemes` | 12 languages, text/eSpeak IPA only | Optional preprocessing. The card itself says IPA is not native-speaker reviewed. Do not treat as acoustic ground truth or as the existing CLS G2P reference. |

## Download bounded local pilots

From the project root, after checking the relevant license:

```powershell
python scripts/00b_fetch_hf_pilot.py --languages assamese telugu --clips 2
```

This uses bounded public HF rows, downloads just two audio clips per language, and writes `data/hf_audit/manifest.csv` plus revision/row/hash provenance. The stratified downloader now defaults to direct Parquet streaming with `Audio(decode=False)` to avoid row-endpoint size/rate limits and optional audio-decoder dependencies; `--rows-api` retains the older endpoint path. Change `--offset` for another bounded audit subset, but keep the same IDs across every model. No hundreds of GB are downloaded by default.

For gated AI4Bharat data, sign in to Hugging Face through the browser then use `huggingface-cli login`; do not paste your token in this repository or share it in chat. Load the public dataset card and its specific config/split first.

## Required discipline before merging results

1. Freeze source+revision+split+row IDs and group by speaker where available.
2. Keep original source (`IndicTTS`, `FLEURS`, `IndicVoices`) as a domain variable; do not average away domain effects.
3. Do not reuse an exposed training split as both model training and final evaluation.
4. Audit G2P references per language. For many languages/segments, a manually reviewed stratified subset is essential.
5. Use the existing working Hindi/Bengali CLS-G2P/ZIPA pipeline as baseline; new data or preprocessing must not silently switch the reference mapping.
6. ATR needs reviewed human or faithfully labeled TTS vowel intervals—no public IndicTTS transcript alone supplies those annotations.
