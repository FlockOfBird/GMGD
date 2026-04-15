# ChemBERTa Latent Diffusion for BBBP-Guided SMILES Generation

This repository now implements the pipeline described in [pipeline.tex](/gpuhome/foroogh/diffusion/pipeline.tex)

## Simple Summary

This project tries to generate molecules that are likely to have the BBBP property.

- start with a molecule written as a SMILES string
- use ChemBERTa to turn that molecule into a numeric embedding
- train a decoder to reconstruct a SELFIES representation from that embedding
- train a diffusion model to generate new embeddings
- guide those embeddings toward the BBBP-positive direction
- decode the generated embeddings back into molecules in SELFIES format
- convert them back to SMILES and check them with RDKit
- score the final valid molecules with the BBBP classifier


### Train a Decoder to Predict SELFIES

The project does not try to decode raw SMILES directly from the embedding. Instead, it trains a Transformer decoder to reconstruct a SELFIES sequence from each ChemBERTa embedding.

Each training example looks like this:

`ChemBERTa embedding -> SELFIES tokens`

 During training, the decoder is given the earlier SELFIES tokens and learns to predict the next one. This is a standard next-token reconstruction setup.

The code also makes this decoder more robust by training it in two ways at the same time:

- it reconstructs SELFIES from the clean embedding
- it also reconstructs SELFIES from a slightly noised version of the same embedding

In code level, this "slightly noised version" means the original ChemBERTa embedding is perturbed with small Gaussian noise before it is passed to the decoder. So if the clean embedding is `z`, the decoder is also trained on `z + noise`, where the noise is random and scaled by the decoder setting `latent_noise_std`. The default value in the current config is small enough to keep the embedding close to the real molecule, but large enough to make training less brittle.

The training loss combines both terms. In code, the total decoder loss is:

`clean_loss + robust_loss_weight * robust_loss`

Training on noised embeddings makes the decoder more tolerant to small latent-space mistakes and improves the chance that a generated latent still decodes into a valid molecular string.

### Train Diffusion in Embedding Space

After the decoder is trained, the pipeline trains a diffusion model on the ChemBERTa embedding vectors. The goal of this stage is not to generate SELFIES directly. Instead, it learns how to generate new latent embeddings that look like real molecule embeddings, so those embeddings can later be passed into the decoder.

In this code, the clean training data for diffusion is the cached ChemBERTa embedding for each molecule. If a clean embedding is called `z0`, the forward diffusion process adds Gaussian noise to it at a randomly chosen timestep `t` and produces a noisy version `zt`.

So the training setup is:

- input data: clean ChemBERTa latent embeddings from real molecules
- model input: a noisy latent embedding `zt` and its timestep `t`
- model output: the Gaussian noise that was added to the clean embedding

The denoiser itself is a residual MLP, not a Transformer. It takes the noisy latent vector, builds a timestep embedding for `t`, combines both pieces of information, and predicts a noise vector with the same dimension as the latent embedding.

The training objective is standard DDPM noise prediction. For each batch:

1. sample a random timestep `t`
2. add Gaussian noise to the clean embedding using the diffusion schedule
3. ask the model to predict the exact noise that was added
4. compare predicted noise and true noise with mean squared error

The loss used in the code is:

`MSE(predicted_noise, true_noise)`

This means the model is trained to remove noise from latent embeddings. If it gets good at that for many noise levels, then at inference time we can start from random noise and run the reverse process step by step until we obtain a latent vector that looks like a real ChemBERTa molecule embedding.

The output of diffusion training is a denoiser that can map noisy latent vectors toward realistic molecule-like embeddings, which are then decoded into SELFIES by the separately trained decoder.

### Push Generation Toward BBBP-Positive Molecules

During sampling, the model does not just generate any molecule embedding. It also applies a guidance signal in latent space so that the sampled embeddings move toward regions that are more likely to correspond to BBBP-positive molecules.

This guidance does not come from the decoder. It comes from a separate latent property head trained on top of ChemBERTa embeddings. That model takes a latent embedding as input and predicts a BBBP score for it. In simple terms, it learns to answer:

`does this latent embedding look like it came from a BBBP-positive molecule?`

The latent property head is trained on real molecule embeddings from the dataset, using the BBBP labels. So after training, it provides a differentiable score in latent space.

At sampling time, the diffusion model still performs its normal reverse denoising step. But after the usual DDPM mean is computed, the code also:

1. feeds the current latent into the latent property head
2. computes the BBBP logit score
3. takes the gradient of that score with respect to the latent vector
4. adds a scaled version of that gradient to the reverse-step mean

So the update is conceptually:

`new_mean = diffusion_mean + guidance_scale * BBBP_gradient`

This means the sample is nudged in the direction that increases the BBBP score according to the latent property head.

The guidance strength is not constant across all diffusion steps. The code uses a schedule so the user can control how strong the guidance is overall and how it changes during reverse diffusion. This is useful because too little guidance may not change the generated molecules much, while too much guidance can push the latent into unrealistic regions and hurt decoding quality.

It is also important to note what this guidance does not do. It does not directly check molecular validity, and it does not directly inspect decoded SELFIES or SMILES strings during the latent denoising loop. It only pushes on the latent vector using the learned BBBP score. After the latent has been fully generated, the decoder produces multiple molecule candidates, RDKit checks validity, and by default the final candidates are reranked with validity first and BBBP score second. This last BBBP-based reranking can be disabled with `--disable-bbbp-reranking` for fairer guided versus unguided comparisons.

So in the implemented pipeline, BBBP preference is added in two layers unless BBBP reranking is disabled:

- latent guidance: push the diffusion trajectory toward BBBP-like embeddings
- final reranking: among decoded candidates, prefer chemically valid molecules with higher BBBP scores

### Check the Molecule With RDKit

After decoding, RDKit is used as the chemistry gatekeeper before a generated candidate is trusted or scored. The decoder can produce multiple SELFIES candidates for the same latent embedding. Each one is converted back to SMILES, and then RDKit checks whether that SMILES corresponds to a chemically acceptable molecule.

The implemented validation has three layers:

1. SMILES parse success. RDKit first tries to build a molecule object from the SMILES string. If this fails, the candidate is immediately treated as invalid.
2. Sanitization success. In practice, this means RDKit performs its standard internal chemistry checks and normalization steps, such as validating valence rules, assigning aromaticity, checking bond and atom states, and preparing the molecule in a chemically consistent form. So "sanitization succeeds" means RDKit was able to accept the molecule under those built-in chemistry rules without raising an error.
3. Chemistry consistency success. After sanitization, the code performs extra checks with `Chem.DetectChemistryProblems(...)` and a Kekulization attempt. This is used to catch remaining valence or aromaticity inconsistencies that may still indicate a problematic structure.

Only molecules that pass all three checks are marked as `rdkit_valid = True`.

RDKit validity is also used directly in candidate selection. The code does not simply score every decoded candidate by BBBP probability and choose the highest score. Instead, it reranks candidates in this order:

- prefer candidates that at least parse as SMILES
- then prefer candidates that pass sanitization
- then prefer candidates that pass the full chemistry consistency checks
- only after that, among valid candidates, prefer the one with the higher BBBP score

That last step is implemented by taking every RDKit-valid decoded SMILES, tokenizing it again with the ChemBERTa tokenizer, passing it through the ChemBERTa encoder, and then running the BBBP classifier head on the resulting embedding. The classifier outputs a probability between 0 and 1 with a sigmoid layer. That probability is stored as the candidate's BBBP score.

When the code chooses the best candidate for one sampled latent, it uses a ranking key with four parts:

`(parse_success, sanitization_success, chemistry_consistency_success, bbbp_score)`

Python's `max(...)` is then used on that tuple. So a candidate with a higher BBBP score only wins if it is tied or better on the RDKit validation checks. A chemically invalid candidate is not allowed to beat a chemically valid one just because its BBBP score would have been higher.

So RDKit is not just used for reporting validity after generation. It actively controls which candidate is selected for each sampled latent. This makes the pipeline prefer chemically valid molecules first, and only then use the BBBP classifier to break ties among candidates that already look chemically acceptable. If you pass `--disable-bbbp-reranking`, the BBBP score is removed from this selection step and only the RDKit validity ordering remains.

### Score the Final Molecule

If the generated molecule is valid, the BBBP classifier scores it. This tells us how likely the generated molecule is to have the property we want.

So the main idea is: learn a good continuous representation of molecules, generate new points in that representation space, and then decode them back into valid molecular strings.

The implemented design follows:

- a frozen pretrained ChemBERTa-family encoder that maps SMILES to continuous embeddings
- a trainable embedding-to-SELFIES Transformer decoder
- an unconditional latent diffusion model trained on ChemBERTa embeddings
- a BBBP classifier head for final property scoring
- a separate latent property head for differentiable guidance during sampling

## Pipeline

The end-to-end flow is:

`SMILES -> ChemBERTa encoder -> pooled embedding z0 -> latent diffusion -> guided denoised embedding z_hat -> Transformer decoder -> SELFIES -> SMILES -> RDKit validation`

The representation path used by the implemented decoder pipeline is:

`SMILES -> ChemBERTa embeddings -> SELFIES decoder target -> SELFIES-to-SMILES -> RDKit validation`

Final BBBP evaluation is done by scoring generated SMILES with:

`generated SMILES -> ChemBERTa encoder -> BBBP classifier head`

## Implemented Modules

- `molecule_diffusion/encoder.py`: loads a pretrained ChemBERTa-family encoder through `transformers.AutoModel`, applies mean or CLS pooling, and prepares cached embeddings.
- `molecule_diffusion/tokenizer.py`: loads the ChemBERTa tokenizer for encoder inputs and builds the SELFIES vocabulary for decoder targets.
- `molecule_diffusion/data.py`: loads labeled or unlabeled molecular CSV data, cleans SMILES with RDKit, applies optional canonicalization, and supports scaffold splitting for generative data plus scaffold or stratified splitting for labeled BBBP data.
- `molecule_diffusion/decoder.py`: trainable Transformer decoder that reconstructs SELFIES from ChemBERTa embeddings and supports latent corruption during training.
- `molecule_diffusion/diffusion.py`: DDPM schedule and residual MLP denoiser operating on fixed-dimensional ChemBERTa embeddings.
- `molecule_diffusion/classifier.py`: BBBP classifier head trained on ChemBERTa embeddings for final property evaluation.
- `molecule_diffusion/property_head.py`: latent-space BBBP head used for differentiable guidance during diffusion sampling.
- `molecule_diffusion/guidance.py`: latent guidance gradient and guidance-strength schedule.
- `molecule_diffusion/sampling.py`: guided reverse diffusion, multi-candidate SELFIES decoding, RDKit validation, and validity-first reranking.
- `molecule_diffusion/evaluation.py`: validity, uniqueness, novelty, scaffold diversity, and BBBP success metrics.
- `molecule_diffusion/trainer.py`: staged training loops and checkpoint IO.
- `molecule_diffusion/main.py`: CLI entrypoint for staged training, sampling, and evaluation.

## Data Processing

The pipeline now uses two datasets for two different purposes:

- property dataset: [data/bbbp_properties.csv](/gpuhome/foroogh/diffusion/data/bbbp_properties.csv)
- generative dataset: [data/250k_zinc_clean.csv](/gpuhome/foroogh/diffusion/data/250k_zinc_clean.csv)

The BBBP file is used for the property classifier and latent guidance head. The cleaned ZINC file is used for the decoder and diffusion model so those stages learn from a much larger molecule collection.

For the BBBP property dataset, the loader keeps these columns:

- `SMILES`
- `Class`

For the cleaned ZINC generative dataset, the loader uses:

- `smiles`

The cleaned file was produced by the preprocessing script and already contains canonicalized RDKit-valid molecules plus a `SELFIES` column. The training pipeline still reads the `smiles` column as the source input for ChemBERTa embeddings.

The implemented preprocessing then:

- drops rows with missing required columns
- converts `Class` to `float` when labels are present
- strips SMILES strings
- optionally canonicalizes SMILES with RDKit
- drops invalid SMILES with RDKit
- removes empty strings
- removes duplicate molecules by `SMILES`

RDKit is required by the codebase. The BBBP property path supports scaffold or stratified splitting. The default cleaned ZINC generative path uses scaffold splitting.

After SMILES cleaning, the embedding-preparation stage converts molecules to SELFIES and drops any rows that cannot be represented in SELFIES.

## Embedding Stage

The new implementation uses a pretrained encoder instead of a learned SMILES encoder. The encoder is loaded from Hugging Face with `AutoModel`, and the tokenizer is loaded with the matching `AutoTokenizer`.

The code is written for ChemBERTa-family checkpoints. The default CLI value is:

- `DeepChem/ChemBERTa-100M-MLM`

If you already have a specific ChemBERTa-2 checkpoint you want to use, pass it through `--encoder-name`.

For each tokenized SMILES sequence, the encoder returns hidden states and pools them into a single fixed-dimensional embedding using either:

- mean pooling, or
- CLS pooling

The default is mean pooling. In the recommended first version, the encoder is frozen during the rest of the pipeline.

## Trained Models

This implementation has four trained models, plus one frozen reusable encoder.

The reusable encoder is the pretrained ChemBERTa model. Its input is tokenized SMILES and its output is a pooled embedding `z0`. It is not trained by default in this implementation.

The decoder is the `EmbeddingToSelfiesDecoder`. Its input is a ChemBERTa embedding. Its output is an autoregressive SELFIES token distribution over a training-set SELFIES vocabulary. Its objective is teacher-forced cross-entropy reconstruction of SELFIES targets. In the current pipeline, this model is trained on ChemBERTa embeddings coming from the ZINC generative dataset. During training, the same target SELFIES sequence is also reconstructed from a noisy latent `z0 + noise`, which implements the latent-corruption robustness requirement from the new plan.

The diffusion model is the `LatentDenoiser`. Its inputs are noisy embeddings `zt` and timesteps `t`. Its output is predicted Gaussian noise. Its objective is mean squared error between the predicted noise and the true injected noise. In the current pipeline, this model is also trained on the ZINC generative embeddings rather than the BBBP dataset.

The BBBP classifier is the `BBBPClassifier`. Its input is a ChemBERTa embedding derived from a SMILES string. Its output is a BBBP logit and probability. Its objective is binary cross-entropy on the BBBP labels. This model is used for final property evaluation of decoded samples.

The latent guidance model is the `LatentPropertyHead`. Its input is a latent embedding. Its output is a BBBP logit and probability in latent space. Its objective is either:

- binary cross-entropy on BBBP labels, or
- mean squared error distillation from the BBBP classifier probabilities

The default implementation supports both, with supervised label training as the simpler path.

## Guidance Implementation

The pipeline is using a latent-space property head for differentiable guidance.

During sampling, the diffusion model performs the normal DDPM reverse update to compute the mean of the next latent step. If a latent property head is available, the code computes the gradient of the positive BBBP score with respect to the current latent:

- the current latent `zt` is marked differentiable
- the latent property head produces a positive-class logit
- the gradient of that logit with respect to `zt` is computed
- the reverse update is shifted by a scaled version of that gradient

The implemented guided update is:

`reverse_mean + lambda_t * grad_z score(z_t)`

where `lambda_t` follows the schedule:

`lambda_t = lambda_max * (1 - t / T)^gamma`

This keeps the guidance weak at early noisy steps and stronger later in denoising, matching the intended behavior from the specification.

## Training Order

The CLI is organized around the staged training plan from the document.

### Stage A: Prepare Embeddings

This stage:

- tokenizes all split SMILES with the ChemBERTa tokenizer
- encodes them with the frozen ChemBERTa encoder
- converts cleaned SMILES to SELFIES
- builds the SELFIES decoder vocabulary from the generative training split
- stores BBBP property data in `embedding_cache.pt`
- stores ZINC generative data in `generative_embedding_cache.pt`

Command:

```bash
python -m molecule_diffusion prepare-embeddings \
  --dataset-path data/bbbp_properties.csv \
  --generative-dataset-path data/250k_zinc_clean.csv
```

### Stage B: Train the Decoder

This stage trains the Transformer decoder as a reconstruction model first, before diffusion is trained. The training pairs are `(embedding, SELFIES)`, and the decoder is optimized with teacher forcing plus latent corruption. In the current setup these embeddings come from the cleaned ZINC generative dataset, not from BBBP. The decoder is the fragile part of the pipeline, so this stage should be validated carefully before diffusion is trusted.

Command:

```bash
python -m molecule_diffusion train-decoder \
  --dataset-path data/bbbp_properties.csv \
  --generative-dataset-path data/250k_zinc_clean.csv \
  --epochs 10
```

### Stage C: Train the Latent Diffusion Model

This stage trains the residual MLP denoiser on the cached ChemBERTa embeddings from the cleaned ZINC generative dataset. The code now requires a trained decoder checkpoint before diffusion training is allowed to start.

Command:

```bash
python -m molecule_diffusion train-diffusion \
  --dataset-path data/bbbp_properties.csv \
  --generative-dataset-path data/250k_zinc_clean.csv \
  --epochs 10
```

### Stage D: Train the BBBP Classifier

This stage trains the BBBP classifier head on ChemBERTa embeddings for final SMILES scoring.

Command:

```bash
python -m molecule_diffusion train-classifier --dataset-path data/bbbp_properties.csv --epochs 10
```

### Stage E: Train the Latent Property Head

This stage trains the latent guidance head on embeddings. It can use labels directly or distill from the classifier.

Command:

```bash
python -m molecule_diffusion train-latent-head --dataset-path data/bbbp_properties.csv --epochs 10
```

If you want to distill from the classifier scores instead of training directly on labels:

```bash
python -m molecule_diffusion train-latent-head --dataset-path data/bbbp_properties.csv --epochs 10 --distill-latent-head
```

### Full Pipeline

To run all stages in order:

```bash
python -m molecule_diffusion train-all \
  --dataset-path data/bbbp_properties.csv \
  --generative-dataset-path data/250k_zinc_clean.csv \
  --epochs 10
```

## Sampling

```bash
source .venv/bin/activate
python -m molecule_diffusion sample --num-samples 64 --guidance-max 1.0 --guidance-gamma 1.0
```

Key sampling controls:

- `--guidance-max`: maximum guidance strength
- `--guidance-gamma`: controls how fast guidance ramps up over denoising steps
- `--num-candidates-per-latent`: number of decoded candidates generated and reranked for each latent
- `--disable-bbbp-reranking`: disable BBBP-score-based candidate reranking so guidance can be evaluated without that extra selection bias
- `--temperature`: decoder generation temperature

## Evaluation

The evaluation path scores generated SMILES with the BBBP classifier and writes an `evaluation` section into `metrics.json`.

The fields are:

- `num_samples`: total number of generated samples that were evaluated
- `validity`: fraction of all generated samples that pass the full RDKit validation pipeline
- `uniqueness`: number of unique valid molecules divided by the total number of valid molecules
- `novelty`: fraction of unique valid generated molecules that do not appear in the training SMILES set used for the generative model
- `mean_property_score`: mean BBBP classifier probability over the valid generated molecules
- `success_rate`: fraction of valid generated molecules whose BBBP classifier probability is above `--classifier-threshold` (default `0.5`)
- `strict_success_rate`: fraction of valid generated molecules whose BBBP classifier probability is above `--strict-threshold` (default `0.8`)
- `scaffold_diversity`: number of unique Murcko scaffolds among valid generated molecules divided by the number of valid scaffolds
- `top_scaffolds`: the 5 most frequent Murcko scaffolds among valid generated molecules, stored as `(scaffold, count)` pairs

Important implementation detail:

- `validity`, `uniqueness`, `novelty`, `mean_property_score`, `success_rate`, `strict_success_rate`, `scaffold_diversity`, and `top_scaffolds` are all computed from RDKit-valid generated molecules
- `mean_property_score`, `success_rate`, and `strict_success_rate` are based on the BBBP classifier probabilities, not on the latent guidance head

Command:

```bash
source .venv/bin/activate
python -m molecule_diffusion evaluate --samples-path artifacts/samples.csv
```

This command recomputes and overwrites the `evaluation` section in `metrics.json` from an existing sample file.

## Artifacts

By default the pipeline writes the following files under `artifacts/`:

- `artifacts/run_config.json`
- `artifacts/embedding_cache.pt`
- `artifacts/generative_embedding_cache.pt`
- `artifacts/checkpoints/decoder.pt`
- `artifacts/checkpoints/diffusion.pt`
- `artifacts/checkpoints/classifier.pt`
- `artifacts/checkpoints/latent_head.pt`
- `artifacts/samples.csv`
- `artifacts/metrics.json`

## Main Defaults

Default choices:

- frozen encoder
- mean-pooled ChemBERTa embeddings
- Transformer decoder with latent memory tokens and SELFIES targets
- latent corruption during decoder training
- unconditional latent diffusion
- latent-space property head for differentiable guidance

# DDPM (Denoising Diffusion Probabilistic Models)

DDPM (Denoising Diffusion Probabilistic Models) is a foundational formulation of diffusion models. It consists of two processes:

- **Forward process**: gradually adds noise to data  
- **Reverse process**: learns to remove noise step-by-step  

---

### 🔁 Forward Process (Diffusion)

Starting from clean data \( x_0 \), noise is added over \( T \) steps:

\[
q(x_t \mid x_{t-1}) = \mathcal{N}\left(x_t; \sqrt{\alpha_t} x_{t-1}, (1 - \alpha_t) I \right)
\]

This results in a sequence:
\[
x_0 \rightarrow x_1 \rightarrow \cdots \rightarrow x_T
\]

A key property allows direct sampling from \( x_0 \):

\[
x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
\]

where:
- \( \bar{\alpha}_t = \prod_{i=1}^t \alpha_i \)

As \( t \to T \), \( x_T \) approaches pure Gaussian noise.

---

### 🔄 Reverse Process (Denoising)

The reverse process is learned using a neural network:

\[
p_\theta(x_{t-1} \mid x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))
\]

In practice:
- The variance is fixed or simplified  
- The model predicts the **noise** instead of the mean  

The mean is parameterized as:

\[
\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}} \left(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right)
\]

---

### 🎯 Training Objective

The model is trained to predict the noise added to data:

\[
\mathcal{L} = \mathbb{E}_{x_0, t, \epsilon} \left[ \| \epsilon - \epsilon_\theta(x_t, t) \|^2 \right]
\]

This is a simple mean squared error (MSE) loss.

---

### ⚙️ Sampling (Generation)

To generate new samples:

1. Start from Gaussian noise:
   \[
   x_T \sim \mathcal{N}(0, I)
   \]

2. Iteratively denoise:
   \[
   x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left(x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar{\alpha}_t}} \epsilon_\theta(x_t, t)\right) + \sigma_t z
   \]

   where:
   - \( z \sim \mathcal{N}(0, I) \) (except at final step)

3. After all steps, obtain \( x_0 \), a generated sample.

---

### 🧪 Application in Molecular Generation

- Naturally suited for **continuous data** (e.g., 3D coordinates)
- Widely used in:
  - molecular conformation generation  
  - 3D molecule generation  

For discrete molecular structures (atoms/bonds), extensions like **D3PM** are used.

---

### 🧠 Key Takeaways

- DDPM learns to **reverse a noise process**
- Training reduces to **noise prediction**
- Generation starts from **pure noise**
- Works best in **continuous spaces**
